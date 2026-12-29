"""Resultados de producción en outputs/ (JSON estable + CSV plano).

Contrato JSON (schema_version 1), pensado para un orquestador externo:

{
  "schema_version": 1, "project": "mml-premier", "sport": "soccer",
  "generated_at": "<ISO 8601 con zona>", "league": "premier_league", "season": 2026, "phase": null,
  "matchday": 14, "model": "gradient_boosting_v2", "model_release": "<MANIFEST version>",
  "data_warnings": [...],
  "predictions": [
    {"home_team", "away_team", "match_date" (ISO 8601 con zona; sin zona en origen = UTC), "status",
     "predicted_result": "LOCAL|EMPATE|VISITANTE", "confidence": 0-1,
     "probabilities": {"LOCAL", "EMPATE", "VISITANTE"},
     "over_under": {...} | {}, "predicted_score": {"home", "away"},
     "panel": {...payload soccer-v1 validado con schemas.MatchPrediction...}}
  ]
}
"""
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from inference.artifacts import PROJECT_ROOT

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SCHEMA_VERSION = 1
PROJECT = "mml-premier"   # contrato de despliegue §5 (deploy/CONTRATO_DESPLIEGUE.md)
SPORT = "soccer"


def _iso_with_zone(value):
    """match_date en ISO 8601 con zona (contrato §5.2). Las fechas del pipeline llegan sin
    zona pero son UTC (football-data.org `utcDate`; Liga MX solo trae el día), así que
    naive -> UTC, igual que src/menu_interface.py:_panel_game_date para el panel."""
    if value in (None, ""):
        return value
    import pandas as pd
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return value
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
    return ts.isoformat()


def _jsonable(obj):
    import numpy as np
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "isoformat") and not isinstance(obj, str):
        return obj.isoformat()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def build_document(run: Dict, model_release: str) -> Dict:
    predictions: List[Dict] = []
    for i, raw in enumerate(run["raw"]):
        panel = run["panel"][i] if i < len(run["panel"]) else {}
        ou = run["over_under"][i] if i < len(run["over_under"]) else {}
        if isinstance(ou, dict) and "markets" in ou:  # Premier: envoltorio del menú
            ou = ou.get("markets") or {}
        statuses = run.get("statuses") or []
        predictions.append({
            "home_team": raw.get("home_team"),
            "away_team": raw.get("away_team"),
            "match_date": _iso_with_zone(raw.get("match_date")),
            "status": raw.get("status") or (statuses[i] if i < len(statuses) else None),
            "predicted_result": raw.get("predicted_result"),
            "confidence": raw.get("confidence"),
            "probabilities": raw.get("probabilities"),
            "over_under": ou or {},
            "predicted_score": (panel.get("soccerData") or {}).get("predictedScore"),
            "panel": panel,
        })
    return _jsonable({
        "schema_version": SCHEMA_VERSION,
        "project": PROJECT, "sport": SPORT,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "league": run["league"], "season": run["season"], "phase": run["phase"],
        "matchday": run["matchday"], "model": run["model"], "model_release": model_release,
        "data_warnings": run.get("data_warnings", []),
        "predictions": predictions,
    })


CSV_FIELDS = ["league", "season", "phase", "matchday", "match_date", "home_team", "away_team",
              "predicted_result", "confidence", "prob_local", "prob_empate", "prob_visitante",
              "predicted_score", "over_2_5", "over_2_5_prob", "model", "model_release"]


def _csv_rows(doc: Dict) -> List[Dict]:
    rows = []
    for p in doc["predictions"]:
        probs = p.get("probabilities") or {}
        ou25 = (p.get("over_under") or {}).get("over_2.5") or {}
        score = p.get("predicted_score") or {}
        rows.append({
            "league": doc["league"], "season": doc["season"], "phase": doc["phase"] or "",
            "matchday": doc["matchday"], "match_date": p.get("match_date"),
            "home_team": p.get("home_team"), "away_team": p.get("away_team"),
            "predicted_result": p.get("predicted_result"), "confidence": p.get("confidence"),
            "prob_local": probs.get("LOCAL"), "prob_empate": probs.get("EMPATE"),
            "prob_visitante": probs.get("VISITANTE"),
            "predicted_score": f"{score.get('home')}-{score.get('away')}" if score else "",
            "over_2_5": ou25.get("prediction", "OVER" if (ou25.get("over_prob") or 0) >= 0.5 else "UNDER")
            if ou25 else "",
            "over_2_5_prob": ou25.get("over_prob", ""),
            "model": doc["model"], "model_release": doc["model_release"],
        })
    return rows


def write_outputs(doc: Dict, formats=("json", "csv"), out_dir: Path = OUTPUTS_DIR) -> Dict[str, str]:
    league_dir = Path(out_dir).resolve() / doc["league"]  # en Docker: /outputs/..., no el symlink /app/outputs
    league_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    phase = f"_{doc['phase']}" if doc["phase"] else ""
    base = f"{doc['season']}{phase}_J{doc['matchday']}_{stamp}"
    written = {}
    if "json" in formats:
        text = json.dumps(doc, indent=2, ensure_ascii=False)
        path = league_dir / f"{base}.json"
        path.write_text(text, encoding="utf-8")
        _atomic_write(league_dir / "latest.json", text)
        written["json"] = str(path)
        written["latest"] = str(league_dir / "latest.json")
    if "csv" in formats:
        path = league_dir / f"{base}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(_csv_rows(doc))
        written["csv"] = str(path)
    return written


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)  # el orquestador nunca lee un latest.json a medio escribir
