#!/usr/bin/env python3
"""Ronda 2 sobre odds: ¿el problema era la regularización pesada de OutcomeXGB (pensada
para 32 features correlacionadas débilmente, no para 3 columnas ya-casi-calibradas que
suman 1)? Prueba presets más livianos/más capacidad, y un modelo lineal simple
(LogisticRegression) como piso -- con solo 3 features muy informativas, un modelo simple
sin regularizar de más podría ganarle a un GB pensado para un problema distinto.
"""
from sklearn.linear_model import LogisticRegression

from core.models.outcome_xgb import OutcomeXGB
from experiments.premier_outcome import CANDIDATES_DIR, evaluate_holdout, load_dataset, log_result, _CLASSES
from experiments.premier_outcome_ablation import _xgb_proba_fn
from experiments.premier_outcome_hparams import XGB_PRESETS

ODDS_COLS = ["odds_home_prob", "odds_draw_prob", "odds_away_prob"]


def _xgb_variant(name, cols, data, preset):
    model = OutcomeXGB(models_dir=str(CANDIDATES_DIR / "odds_r2_tmp"))
    model.train(
        data["features_df"][cols][data["train_mask"]],
        data["outcome_targets"][data["train_mask"]],
        dates=data["dates"][data["train_mask"]],
        xgb_params=XGB_PRESETS[preset],
    )
    metrics = evaluate_holdout(_xgb_proba_fn(model, data["fe"]), data["holdout_matches"])
    log_result("odds_round2", name, {"preset": preset, "n_features": len(cols)}, metrics)
    return metrics


def _logreg_odds_only(data):
    X_train = data["features_df"][ODDS_COLS][data["train_mask"]]
    y_train = data["outcome_targets"][data["train_mask"]]
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    fe = data["fe"]
    classes = list(clf.classes_)  # orden interno de sklearn (0,1,2) -> VISITANTE/EMPATE/LOCAL

    def proba_fn(m):
        feats = fe.create_match_features(m["home_team"], m["away_team"], m["date"])
        x = [[feats[c] for c in ODDS_COLS]]
        probs = clf.predict_proba(x)[0]
        label_map = {0: "VISITANTE", 1: "EMPATE", 2: "LOCAL"}
        return {label_map[c]: p for c, p in zip(classes, probs)}

    metrics = evaluate_holdout(proba_fn, data["holdout_matches"])
    log_result("odds_round2", "logreg_odds_only", {}, metrics)
    return metrics


def run():
    print("Cargando dataset con odds...")
    data = load_dataset(extra_features=["odds"])

    print("\n== LogisticRegression, solo odds (piso simple) ==")
    _logreg_odds_only(data)

    print("\n== OutcomeXGB, solo odds, distintos presets ==")
    for preset in XGB_PRESETS:
        _xgb_variant(f"xgb_odds_only_{preset}", ODDS_COLS, data, preset)

    print("\n== OutcomeXGB, 32+odds, distintos presets ==")
    all_cols = list(data["features_df"].columns)
    for preset in XGB_PRESETS:
        _xgb_variant(f"xgb_32_odds_{preset}", all_cols, data, preset)


if __name__ == "__main__":
    run()
