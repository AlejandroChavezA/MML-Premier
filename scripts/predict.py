#!/usr/bin/env python3
"""Entrada de producción: genera predicciones con los modelos ya entrenados.

    python scripts/predict.py                                   # Premier, siguiente jornada
    python scripts/predict.py --league liga_mx                  # fase/temporada automáticas
    python scripts/predict.py --league premier_league --matchday 14 --send
    python scripts/predict.py --check                           # solo valida modelos/datos/librerías

Nunca entrena ni descarga datasets (para actualizar datos: scripts/update_data.py).
Escribe outputs/<liga>/<temporada>[_<fase>]_J<n>_<timestamp>.{json,csv} y
outputs/<liga>/latest.json; registra en logs/predict.log y logs/runs.jsonl.
La última línea de stdout es un resumen JSON (para el orquestador).

Códigos de salida:
    0  OK
    2  artefactos inválidos (falta un modelo, hash distinto, versión de librería)
    3  faltan datos (o, con --strict-data, datos desactualizados)
    4  error generando predicciones
    5  predicciones generadas pero falló el envío al panel (--send)
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.artifacts import (ArtifactError, DataError, PROD_ARTIFACTS,  # noqa: E402
                                 validate_artifacts, validate_data)
from inference.runlog import captured_prints, logger, record_run, setup_logging  # noqa: E402

EXIT_OK, EXIT_ARTIFACTS, EXIT_DATA, EXIT_PREDICT, EXIT_SEND = 0, 2, 3, 4, 5


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Predicciones de producción (sin entrenamiento)")
    ap.add_argument("--league", default="premier_league", choices=sorted(PROD_ARTIFACTS))
    ap.add_argument("--season", type=int, help="Temporada (default: automática)")
    ap.add_argument("--phase", choices=["AP", "CL"], help="Fase para ligas split (default: automática)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--matchday", type=int, help="Jornada concreta")
    g.add_argument("--next", action="store_true", help="Siguiente jornada no terminada (default)")
    g.add_argument("--last-finished", action="store_true", help="Última jornada terminada")
    ap.add_argument("--model", help="Solo Premier: fija el modelo (default: selección automática actual)")
    ap.add_argument("--send", action="store_true", help="Enviar al panel safesports (como run.py --send)")
    ap.add_argument("--format", default="json,csv", help="json,csv | json | csv")
    ap.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    ap.add_argument("--check", action="store_true", help="Solo validar artefactos, datos y carga de modelos")
    ap.add_argument("--strict-data", action="store_true", help="Datos desactualizados -> exit 3")
    ap.add_argument("--allow-version-mismatch", action="store_true",
                    help="No fallar si scikit-learn/xgboost no coinciden con MANIFEST (desaconsejado)")
    ap.add_argument("-v", "--verbose", action="store_true", help="Mostrar en consola la salida del código legacy")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(verbose=args.verbose)
    t0 = time.perf_counter()
    timings = {}
    # Campos mínimos del contrato de despliegue §5.1 (deploy/CONTRATO_DESPLIEGUE.md)
    summary = {"project": "mml-premier", "command": "check" if args.check else "predict",
               "league": args.league, "status": "error", "error": None,
               "n_predictions": 0, "sent": False, "data_warnings": []}

    def finish(code: int, **extra) -> int:
        summary.update(extra)
        summary["exit_code"] = code
        summary["timings_s"] = {k: round(v, 2) for k, v in timings.items()}
        summary["duration_s"] = round(time.perf_counter() - t0, 2)
        record_run(summary)
        logger.info("Fin: exit=%s duración=%.1fs", code, summary["duration_s"])
        print(json.dumps(summary, ensure_ascii=False, default=str))
        return code

    # 1-2. Validar modelos y datos (antes de importar/cargar nada pesado)
    try:
        t = time.perf_counter()
        check = validate_artifacts([args.league], allow_version_mismatch=args.allow_version_mismatch)
        validate_data(args.league)
        timings["validate"] = time.perf_counter() - t
    except ArtifactError as e:
        logger.error("Artefactos inválidos: %s", e)
        return finish(EXIT_ARTIFACTS, error=str(e))
    except DataError as e:
        logger.error("%s", e)
        return finish(EXIT_DATA, error=str(e))
    release = check["manifest"].get("version")
    summary["model_release"] = release
    for w in check["warnings"]:
        logger.warning("%s", w)
    logger.info("Modelos validados: release %s (%s)", release, args.league)

    # 3. Cargar modelos (sin entrenar)
    try:
        t = time.perf_counter()
        with captured_prints():
            from inference.service import InferenceService
            svc = InferenceService(allow_training=False)
            if args.league == "premier_league":
                menu = svc.premier_menu()
                logger.info("Modelos Premier cargados: %s | modelo por defecto: %s",
                            sorted(menu.predictor.models), menu.current_model)
            else:
                from core.league_config import load_league_config
                from core.predict_week import load_ensemble_models
                load_ensemble_models(load_league_config(args.league))
        timings["load_models"] = time.perf_counter() - t
    except Exception as e:
        logger.exception("No se pudieron cargar los modelos")
        return finish(EXIT_ARTIFACTS, error=f"carga de modelos: {e}")

    if args.check:
        logger.info("--check OK")
        return finish(EXIT_OK, status="ok", check_only=True)

    # 4-6. Partidos pendientes -> features -> predicciones
    mode = "last_finished" if args.last_finished else "next"
    try:
        t = time.perf_counter()
        with captured_prints():
            run = svc.predict(args.league, season=args.season, matchday=args.matchday,
                              phase=args.phase, mode=mode, model=args.model)
        timings["predict"] = time.perf_counter() - t
    except Exception as e:
        logger.exception("Error generando predicciones")
        return finish(EXIT_PREDICT, error=str(e))

    summary.update(season=run["season"], phase=run["phase"], matchday=run["matchday"],
                   model=run["model"], n_predictions=len(run["raw"]),
                   data_warnings=run["data_warnings"])
    for w in run["data_warnings"]:
        logger.warning("%s", w)
    logger.info("Jornada %s temporada %s%s: %d predicciones (modelo %s)", run["matchday"], run["season"],
                f" {run['phase']}" if run["phase"] else "", len(run["raw"]), run["model"])

    # 7. Guardar resultados
    from inference.output import build_document, write_outputs
    formats = tuple(f.strip() for f in args.format.split(",") if f.strip())
    doc = build_document(run, release)
    summary["outputs"] = write_outputs(doc, formats=formats, out_dir=args.output_dir)
    for p in doc["predictions"]:
        logger.info("  %s vs %s -> %s (%.1f%%)", p["home_team"], p["away_team"],
                    p["predicted_result"], 100 * float(p["confidence"] or 0))

    # Con --strict-data y datos viejos se corta ANTES de escribir historial o enviar:
    # partidos ya jugados que siguen sin resultado se registrarían como "predicciones".
    if args.strict_data and run["data_warnings"]:
        return finish(EXIT_DATA, error="datos desactualizados (--strict-data)")

    with captured_prints():
        svc.record_history(run)  # mismo comportamiento que run.py (solo multi-liga)

    # Envío opcional al panel
    if args.send:
        try:
            t = time.perf_counter()
            with captured_prints():
                ok = svc.send(run)
            timings["send"] = time.perf_counter() - t
        except Exception as e:
            logger.exception("Error enviando al panel")
            return finish(EXIT_SEND, error=f"envío: {e}")
        summary["sent"] = ok
        if not ok:
            logger.error("El panel no aceptó las predicciones (ver logs/predict.log)")
            return finish(EXIT_SEND, error="envío rechazado por el panel")

    return finish(EXIT_OK, status="ok")


if __name__ == "__main__":
    sys.exit(main())
