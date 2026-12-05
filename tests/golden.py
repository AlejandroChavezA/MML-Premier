#!/usr/bin/env python3
"""Prueba "golden" de inferencia: congela las predicciones actuales y verifica
que no cambien (tras refactors, en otra máquina, o en la Raspberry Pi).

No entrena, no descarga, no escribe historial ni envía al panel.

    python tests/golden.py capture tests/golden/baseline.json          # en la Mac, una vez
    python tests/golden.py compare tests/golden/baseline.json          # camino legacy (run.py/menú)
    python tests/golden.py compare tests/golden/baseline.json --via service   # capa inference/

La comparación es exacta para strings/enteros y con tolerancia `--atol` para
floats (default 1e-6: XGBoost puede diferir ~1e-7 entre x86/ARM). Las
predicciones dependen de los datos en data/: el archivo golden guarda el hash
de cada CSV usado y `compare` avisa si los datos no son los mismos.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

# Casos fijos: una jornada terminada y una pendiente por liga (temporada 2026).
PREMIER_CASES = [(2026, 10), (2026, 11)]
LIGAMX_CASES = [(2026, 12, "AP"), (2026, 13, "AP")]

DATA_GLOBS = ["data/cleaned/*.csv", "data/ligamx/cleaned/*.csv",
              "data/promoted_baseline.json", "data/championship_seeds.json"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_fingerprint() -> dict:
    out = {}
    for pattern in DATA_GLOBS:
        for p in sorted(PROJECT_ROOT.glob(pattern)):
            out[str(p.relative_to(PROJECT_ROOT))] = _sha(p)
    return out


def jsonable(obj):
    """numpy/pandas -> tipos JSON nativos, recursivo."""
    import numpy as np
    import pandas as pd
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if hasattr(obj, "isoformat") and not isinstance(obj, str):
        return obj.isoformat()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    return obj


# Campos de la predicción legacy que se comparan (raw_features incluido: valida
# que las features se construyan igual).
_PREMIER_KEYS = ["home_team", "away_team", "match_date", "predicted_result", "prediction_code",
                 "confidence", "probabilities", "model_used", "raw_features",
                 "competitiveness", "actual_result"]


def collect_legacy() -> dict:
    """Mismo camino que `run.py jornada` / menú: PredictionMenu + menu_actions + core.predict_week."""
    import menu_actions
    from menu_interface import PredictionMenu
    from core.predict_week import predict_week

    menu = PredictionMenu()
    if not menu.initialize():
        raise RuntimeError("PredictionMenu.initialize() falló")

    result = {"default_model": menu.current_model, "premier": {}, "liga_mx": {}}
    for season, md in PREMIER_CASES:
        for model in sorted(menu.predictor.models):
            preds = menu_actions.predict_jornada(menu.predictor, md, season, model)
            key = f"{season}_J{md}_{model}"
            result["premier"][key] = [{k: p.get(k) for k in _PREMIER_KEYS} for p in preds]
            if model == menu.current_model:
                menu.current_matchday = md
                ou = [menu._get_over_under_prediction(p) for p in preds]
                result["premier"][key + "_over_under"] = [
                    {"prediction": o.get("prediction"), "confidence": o.get("confidence"),
                     "markets": o.get("markets")} for o in ou]
                result["premier"][key + "_panel"] = menu.transform_to_panel_format(preds)

    for season, md, phase in LIGAMX_CASES:
        preds = predict_week("liga_mx", md, season, phase)
        result["liga_mx"][f"{season}_{phase}_J{md}"] = preds
    return jsonable(result)


def collect_service() -> dict:
    """Mismo contenido, pero obtenido vía la capa de producción inference/."""
    from inference.service import InferenceService

    svc = InferenceService(allow_training=False)
    menu = svc.premier_menu()
    default_model = menu.current_model  # predict_premier(model=...) lo cambia
    result = {"default_model": default_model, "premier": {}, "liga_mx": {}}
    for season, md in PREMIER_CASES:
        for model in sorted(menu.predictor.models):
            run = svc.predict_premier(season=season, matchday=md, model=model)
            key = f"{season}_J{md}_{model}"
            result["premier"][key] = [{k: p.get(k) for k in _PREMIER_KEYS} for p in run["raw"]]
            if model == default_model:
                result["premier"][key + "_over_under"] = [
                    {"prediction": o.get("prediction"), "confidence": o.get("confidence"),
                     "markets": o.get("markets")} for o in run["over_under"]]
                result["premier"][key + "_panel"] = run["panel"]
    for season, md, phase in LIGAMX_CASES:
        run = svc.predict_multileague("liga_mx", season=season, matchday=md, phase=phase)
        result["liga_mx"][f"{season}_{phase}_J{md}"] = run["raw"]
    return jsonable(result)


def diff(a, b, atol: float, path: str = "", out=None, ignore=()):
    out = [] if out is None else out
    if any(path.endswith(i) or f"/{i}/" in path + "/" for i in ignore):
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: falta en {'actual' if k not in b else 'baseline'}")
            else:
                diff(a[k], b[k], atol, f"{path}/{k}", out, ignore)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: largo {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, atol, f"{path}[{i}]", out, ignore)
    elif isinstance(a, float) or isinstance(b, float):
        try:
            if not (math.isclose(float(a), float(b), rel_tol=0, abs_tol=atol)
                    or (math.isnan(float(a)) and math.isnan(float(b)))):
                out.append(f"{path}: {a} != {b}")
        except (TypeError, ValueError):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("out")
    c.add_argument("--via", choices=["legacy", "service"], default="legacy")
    k = sub.add_parser("compare")
    k.add_argument("baseline")
    k.add_argument("--via", choices=["legacy", "service"], default="legacy")
    k.add_argument("--atol", type=float, default=1e-6)
    k.add_argument("--ignore", nargs="*", default=[],
                   help="sufijos de ruta a ignorar (ej. _over_under ouProb betSide betRecommendation)")
    args = ap.parse_args()

    collect = collect_service if args.via == "service" else collect_legacy
    current = {"data": data_fingerprint(), "predictions": collect()}

    if args.cmd == "capture":
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(current, indent=1, ensure_ascii=False, sort_keys=True))
        n = sum(len(v) for v in current["predictions"]["premier"].values()) + \
            sum(len(v) for v in current["predictions"]["liga_mx"].values())
        print(f"GOLDEN capturado: {args.out} ({n} filas)")
        return 0

    baseline = json.loads(Path(args.baseline).read_text())
    data_diffs = diff(baseline["data"], current["data"], 0.0)
    if data_diffs:
        print("AVISO: los datos no son los mismos que en el baseline -- "
              "las diferencias de predicción pueden deberse a eso:")
        for d in data_diffs[:10]:
            print("   ", d)
    pred_diffs = diff(baseline["predictions"], jsonable(json.loads(json.dumps(current["predictions"]))),
                      args.atol, ignore=tuple(args.ignore))
    if pred_diffs:
        print(f"FALLA: {len(pred_diffs)} diferencias (via={args.via}, atol={args.atol})")
        for d in pred_diffs[:40]:
            print("   ", d)
        return 1
    print(f"OK: predicciones idénticas al baseline (via={args.via}, atol={args.atol})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
