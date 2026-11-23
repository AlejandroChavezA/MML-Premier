#!/usr/bin/env python3
"""Promoción a producción: OutcomeXGB (hiperparámetros default, decay por recencia de
365 días, 32 features base -- sin Elo, sin odds) reemplazando a `models/winner_predictor.pkl`
(gradient_boosting_v2).

Por qué: medido en el holdout cronológico de siempre, PERO partido en la fecha real de
entrenamiento del legacy actual (2026-07-15, ver `models/winner_predictor.pkl` mtime) para
que la comparación sea honesta -- sin esa separación, ~95 de los 189 partidos del holdout
podían haber sido vistos por legacy en su propio entrenamiento, inflando su número. En los
94 partidos genuinamente nunca vistos por nadie:
    legacy (producción actual)              50.0%
    OutcomeXGB default, sin tunear           52.1%
    OutcomeXGB lighter_reg                   54.3%
    OutcomeXGB default + decay 365d (este)   56.4%  <- gana por +6.4pp
Ver CLAUDE.md ("CORRECTION 2026-11-14") y experiments/premier_outcome_leaderboard.jsonl
(phase=leakage_check) para el detalle completo.

Hace un respaldo con fecha de los archivos que reemplaza antes de tocarlos -- este repo no
tiene versionado de modelos (ver CLAUDE.md), así que es la única forma de revertir rápido
si el modelo nuevo rinde peor en jornadas reales futuras.
"""
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from core.models.outcome_xgb import OutcomeXGB
from experiments.premier_outcome import load_dataset
from experiments.premier_outcome_hparams import XGB_PRESETS

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
STAGING_DIR = PROJECT_ROOT / "experiments" / "candidates" / "promoted_outcome_xgb_decay365"
DECAY_HALF_LIFE_DAYS = 365

FILES_TO_REPLACE = ["winner_predictor.pkl", "winner_features.pkl"]


def _backup_current():
    old_mtime = datetime.fromtimestamp((MODELS_DIR / "winner_predictor.pkl").stat().st_mtime)
    tag = old_mtime.strftime("%Y-%m-%d")
    backups = []
    for fname in FILES_TO_REPLACE:
        src = MODELS_DIR / fname
        if not src.exists():
            continue
        dst = MODELS_DIR / f"{src.stem}_backup_{tag}{src.suffix}"
        if dst.exists():
            print(f"  (ya existe {dst.name}, no se vuelve a respaldar)")
            backups.append(dst)
            continue
        shutil.copy2(src, dst)
        backups.append(dst)
        print(f"  Respaldado: {src.name} -> {dst.name}")
    return backups


def run(dry_run: bool = True):
    print("Cargando dataset (32 features base, sin Elo, sin odds)...")
    data = load_dataset(extra_features=None)

    # Para el artefacto de producción se entrena con TODO lo disponible (no se excluye
    # ningún holdout) -- igual que core/train_ensemble.py / src_v2/train.py. El decay se
    # ancla a la fecha más reciente cargada, no al cutoff del 15% usado para medir arriba.
    all_features = data["features_df"]
    all_targets = data["outcome_targets"]
    all_dates = data["dates"]
    reference_date = all_dates.max()
    age_days = (reference_date - pd.to_datetime(all_dates)).dt.total_seconds() / 86400.0
    import numpy as np
    sample_weight = np.power(0.5, age_days / DECAY_HALF_LIFE_DAYS)

    print(f"Entrenando OutcomeXGB sobre {len(all_features)} partidos "
          f"(decay anclado a {reference_date.date()})...")
    model = OutcomeXGB(models_dir=str(STAGING_DIR))
    model.train(all_features, all_targets, dates=all_dates,
                xgb_params=XGB_PRESETS["default"], sample_weight=sample_weight)
    print(f"Performance interna (split 80/20 de diagnóstico, no es el holdout honesto): "
          f"{model.get_performance()}")

    staged = {
        "winner_predictor.pkl": STAGING_DIR / "outcome_xgb.pkl",
        "winner_features.pkl": STAGING_DIR / "outcome_xgb_features.pkl",
    }
    for target_name, src_path in staged.items():
        if not src_path.exists():
            raise RuntimeError(f"Falta {src_path} -- el entrenamiento no guardó lo esperado")

    if dry_run:
        print("\n[dry_run=True] Nada se copió a models/ todavía -- correr con dry_run=False "
              "para aplicar de verdad, después de revisar el performance interno arriba.")
        return staged

    print("\nRespaldando artefactos actuales de producción...")
    _backup_current()

    print("Copiando el nuevo modelo a models/...")
    for target_name, src_path in staged.items():
        shutil.copy2(src_path, MODELS_DIR / target_name)
        print(f"  {src_path} -> models/{target_name}")

    print("\nListo. gradient_boosting_v2 ahora es OutcomeXGB (default + decay 365d).")
    print("Verificar con: python run.py jornada --league premier_league --next")


if __name__ == "__main__":
    import sys
    run(dry_run="--apply" not in sys.argv)
