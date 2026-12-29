#!/usr/bin/env python3
"""[PRODUCCIÓN] Actualiza los datos de la temporada actual. Paso separado de predict.py.

    python scripts/update_data.py            # respeta el caché de 6 h (.update_cache.json)
    python scripts/update_data.py --force    # actualiza siempre (lo mismo que hace `python main.py`)

Premier: usa exactamente main.update_data_if_needed() -- football-data.org
(update_premier_data.py, ~2 llamadas a la API para la temporada actual) +
src/data_cleaning.py, con su misma validación anti-regresión (no acepta una
actualización que reduzca los partidos terminados). Necesita FOOTBALL_DATA_API_KEY.

Liga MX: todavía no se actualiza automáticamente (los scripts src/build_ligamx_*
requieren pasos manuales, ver CLAUDE.md). Actualizar en desarrollo y publicar
data/ligamx/cleaned/ con git.

Códigos de salida (contrato de despliegue §4): 0 OK, 3 la actualización falló (quedan
los datos anteriores), 1 error inesperado. La última línea de stdout es un resumen JSON.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.runlog import captured_prints, logger, record_run, setup_logging  # noqa: E402

EXIT_OK, EXIT_UNEXPECTED, EXIT_DATA = 0, 1, 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", default="premier_league", choices=["premier_league"])
    ap.add_argument("--force", action="store_true", help="Ignorar el caché de 6 horas")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging(verbose=args.verbose)
    t0 = time.perf_counter()
    summary = {"project": "mml-premier", "command": "update", "league": args.league,
               "status": "error", "error": None}

    def finish(code: int, error=None) -> int:
        summary.update(status="ok" if code == EXIT_OK else "error", exit_code=code, error=error,
                       duration_s=round(time.perf_counter() - t0, 2))
        record_run(summary)
        print(json.dumps(summary, ensure_ascii=False, default=str))
        return code

    try:
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from env_utils import load_env_files
        load_env_files()  # el subproceso update_premier_data.py hereda FOOTBALL_DATA_API_KEY
        if not os.environ.get("FOOTBALL_DATA_API_KEY"):
            logger.error("Falta FOOTBALL_DATA_API_KEY (.env.local o variable de entorno)")
            return finish(EXIT_DATA, "falta FOOTBALL_DATA_API_KEY")

        import main as legacy_main
        with captured_prints():
            ok = legacy_main.update_data_if_needed(force=args.force)
    except Exception as e:  # noqa: BLE001 -- se registra y se reporta con exit 1
        logger.exception("Error inesperado actualizando datos")
        return finish(EXIT_UNEXPECTED, f"inesperado: {e}")

    if ok:
        logger.info("Datos de %s actualizados (%.1fs)", args.league, time.perf_counter() - t0)
        return finish(EXIT_OK)
    logger.error("La actualización falló; se conservan los datos anteriores (ver logs/predict.log)")
    return finish(EXIT_DATA, "la actualización falló; se conservan los datos anteriores")


if __name__ == "__main__":
    sys.exit(main())
