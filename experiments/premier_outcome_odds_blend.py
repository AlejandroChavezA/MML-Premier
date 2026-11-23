#!/usr/bin/env python3
"""¿Las odds solas no le ganan a legacy (51.3% hoy) -- pero ayudan SUMADAS a legacy?
Blend simple legacy + odds-directas (sin entrenar nada para odds, ya vimos que entrenar
un XGB sobre ellas rinde peor que usarlas directo) en unos pocos pesos.
"""
import sys
from pathlib import Path

from experiments.premier_outcome import _CLASSES, _actual_label, evaluate_holdout, load_dataset, log_result, score_predictions

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def run():
    data = load_dataset(extra_features=["odds"])
    fe = data["fe"]

    from menu_interface import PredictionMenu  # noqa: E402
    menu = PredictionMenu()
    if not menu.initialize():
        raise RuntimeError("No se pudo inicializar el legacy PredictionMenu")

    rows = []
    for _, m in data["holdout_matches"].iterrows():
        feats = fe.create_match_features(m["home_team"], m["away_team"], m["date"])
        odds_proba = {"LOCAL": feats["odds_home_prob"], "EMPATE": feats["odds_draw_prob"],
                      "VISITANTE": feats["odds_away_prob"]}
        r = menu.predictor.predict_match(m["home_team"], m["away_team"], m["date"], menu.current_model)
        legacy_proba = None if r.get("error") else r["probabilities"]
        rows.append({"actual": _actual_label(m["home_score"], m["away_score"]),
                     "odds": odds_proba, "legacy": legacy_proba})

    usable = [r for r in rows if r["legacy"] is not None]
    print(f"{len(usable)}/{len(rows)} con legacy disponible")

    best = None
    for w_odds in WEIGHTS:
        w_legacy = 1 - w_odds
        actual_labels, proba_rows = [], []
        for r in usable:
            blended = {c: w_legacy * r["legacy"][c] + w_odds * r["odds"][c] for c in _CLASSES}
            actual_labels.append(r["actual"])
            proba_rows.append(blended)
        metrics = score_predictions(actual_labels, proba_rows)
        name = f"legacy{w_legacy:.1f}_odds{w_odds:.1f}"
        log_result("odds_blend", name, {"w_legacy": w_legacy, "w_odds": w_odds}, metrics)
        if metrics["accuracy"] is not None and (best is None or metrics["accuracy"] > best[1]["accuracy"]):
            best = (name, metrics)

    print("\n== Mejor combinación legacy+odds ==")
    print(best[0], best[1])
    return best


if __name__ == "__main__":
    run()
