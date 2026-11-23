#!/usr/bin/env python3
"""Primer chequeo real de la señal de odds (football-data.co.uk) contra el mismo holdout
honesto (49.2% = producción). Tres variantes con hiperparámetros default (sin tunear
todavía -- eso es un paso aparte si esto muestra señal): solo las 32 features de siempre,
solo las 3 de odds, y las 35 juntas.
"""
from core.models.outcome_xgb import OutcomeXGB
from experiments.premier_outcome import CANDIDATES_DIR, evaluate_holdout, load_dataset, log_result
from experiments.premier_outcome_ablation import _xgb_proba_fn
from experiments.premier_outcome_hparams import XGB_PRESETS

ODDS_COLS = ["odds_home_prob", "odds_draw_prob", "odds_away_prob"]


def _train_and_eval(name, cols, data, preset="default"):
    model = OutcomeXGB(models_dir=str(CANDIDATES_DIR / "odds_check_tmp"))
    model.train(
        data["features_df"][cols][data["train_mask"]],
        data["outcome_targets"][data["train_mask"]],
        dates=data["dates"][data["train_mask"]],
        xgb_params=XGB_PRESETS[preset],
    )
    metrics = evaluate_holdout(_xgb_proba_fn(model, data["fe"]), data["holdout_matches"])
    log_result("odds_check", name, {"n_features": len(cols), "preset": preset}, metrics)
    return metrics


def run():
    print("Cargando dataset CON odds...")
    data = load_dataset(extra_features=["odds"])
    all_cols = list(data["features_df"].columns)
    base_cols = [c for c in all_cols if c not in ODDS_COLS]

    print("\n== Solo las 32 de siempre (sin odds) ==")
    _train_and_eval("baseline_32_sin_odds", base_cols, data)

    print("\n== Solo las 3 de odds ==")
    _train_and_eval("solo_odds_3features", ODDS_COLS, data)

    print("\n== 32 + 3 odds juntas ==")
    _train_and_eval("32_mas_odds_35total", all_cols, data)


if __name__ == "__main__":
    run()
