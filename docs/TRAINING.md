# Entrenamiento y publicación de modelos (desarrollo)

**No forma parte del flujo de producción.** Producción (`scripts/predict.py`) solo carga
la versión de modelos publicada e instalada; ver `deploy/README_DEPLOY.md`.

## Entorno de desarrollo

```bash
python -m venv premier-league-env && source premier-league-env/bin/activate
pip install -r requirements.txt          # incluye jupyter, playwright, matplotlib, etc.
```

Para que una versión publicada funcione en producción, las versiones de **scikit-learn y
xgboost** con las que entrenas deben ser las de `requirements-prod.txt` (pickle no es
portable entre versiones). Si cambias alguna, actualiza `requirements-prod.txt` en el mismo commit.

## Qué entrena qué

| Artefacto de producción | Script |
|---|---|
| `models/winner_predictor.pkl`, `winner_features.pkl`, `goals_predictor.pkl`, `goals_features.pkl` | `python src_v2/train.py` |
| `models/{random_forest,gradient_boosting,logistic_regression,scaler,feature_columns,performance}.pkl` | `python main.py --train` |
| `models/liga_mx/{outcome_xgb,goals_glm,dixon_coles}*` | `python -m core.train_ensemble --data-dir data/ligamx/cleaned --models-dir models/liga_mx` |

Evaluación (holdout cronológico): `python -m core.evaluate_ensemble --league <slug>`,
`python -m core.evaluate_winner_ensemble --league <slug>`, harness en `experiments/`.
Lee `CLAUDE.md` antes de comparar contra el modelo legacy (sesgo de leakage documentado).

Ojo: `python main.py` y `PredictionMenu.initialize()` siguen entrenando automáticamente si
faltan modelos (comportamiento de desarrollo). Producción usa `allow_training=False`.

## Publicar una versión nueva

1. Entrenar y evaluar. Opcional: respaldar `models/` antes (no hay versionado automático).
2. Verificar qué cambia respecto a lo publicado:
   ```bash
   python tests/golden.py compare tests/golden/baseline.json      # muestra diferencias de predicción
   ```
3. Publicar:
   ```bash
   python scripts/release_models.py --version <v> --notes "qué cambió + métricas del holdout"
   python tests/golden.py capture tests/golden/baseline.json      # nueva referencia
   bash scripts/upload_models_release.sh <v>                      # paquete cifrado -> GitHub Release
   git add models/MANIFEST.json tests/golden/baseline.json data/ && git commit && git push
   gh workflow run docker.yml -f version=<etiqueta>               # imagen privada arm64+amd64
   ```
4. En la Pi: cambiar a la etiqueta nueva y correr `check` (ver `deploy/README_DEPLOY.md`).

`release_models.py` empaqueta solo los artefactos de `inference/artifacts.py:PROD_ARTIFACTS`
y falla si alguno fue guardado con una versión de sklearn distinta a la del entorno actual.
(Los huérfanos `models/over_under_*.pkl`, guardados con sklearn 1.8.0, no se usan ni se empaquetan.)
