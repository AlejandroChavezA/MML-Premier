# MML-Premier — Despliegue y operación (Raspberry Pi)

Guía **solo de producción**: generar predicciones con modelos ya entrenados.
Entrenar/evaluar modelos se hace en desarrollo (Mac) — ver `docs/TRAINING.md`.

## Qué hace

Predice partidos de fútbol por jornada y los guarda en JSON/CSV (opcionalmente
los envía a safesports-panel):

| Liga | Modelo | Salida |
|---|---|---|
| Premier League | `gradient_boosting_v2` (GradientBoostingClassifier, elegido automáticamente; `random_forest`, `gradient_boosting`, `logistic_regression` disponibles con `--model`) + RandomForestRegressor de goles para Over/Under | 1X2 + probabilidades + O/U + marcador |
| Liga MX | Ensamble `core/`: XGBoost calibrado (1X2) + Dixon-Coles (marcador, O/U) + GLM Poisson | 1X2 + probabilidades + O/U + marcador |

**Producción nunca entrena**: si falta un modelo, `predict.py` se detiene (exit 2).
Los modelos llegan como una *versión publicada* (`release/models-<version>.tar.gz`)
y se verifican por sha256 contra `models/MANIFEST.json`.

## Archivos que necesita producción

- **Código** (git): `inference/`, `scripts/`, `src/`, `src_v2/`, `core/`, `config/`, `schemas.py`, `main.py` (solo para `update_data.py`), `update_premier_data.py`.
- **Modelos** (paquete de release, no van en git): ver `models/MANIFEST.json` — 11 archivos de Premier en `models/*.pkl` y 5 de Liga MX en `models/liga_mx/`.
- **Datos** (git): `data/cleaned/` (Premier), `data/ligamx/cleaned/` (Liga MX), `data/promoted_baseline.json`, `data/championship_seeds.json`.
- **Estado**: `data/prediction_history.json` (historial; también define el modelo Premier por defecto cuando hay ≥30 predicciones prospectivas de un modelo).

No se necesita en la Pi: `experiments/`, `notebooks/`, `models/models/`, `models/premier_league*/`, `data/ligamx/raw*`, entornos virtuales de desarrollo.

## Instalación (una vez)

Requisitos: Raspberry Pi OS **64 bits** (`dpkg --print-architecture` → `arm64`), Python ≥ 3.12 (probado con 3.13), glibc ≥ 2.28.

```bash
sudo apt install -y python3-venv libgomp1 git
git clone <url-del-repo> ~/MML-Premier && cd ~/MML-Premier
bash deploy/install_pi.sh                       # crea .venv con requirements-prod.txt (solo wheels)

# Modelos: copiar el paquete publicado desde la Mac
#   (en la Mac)  scp release/models-<version>.tar.gz* pi@<pi>:~/MML-Premier/release/
.venv/bin/python scripts/install_models.py release/models-<version>.tar.gz

# Verificación de comportamiento: ANTES de actualizar datos (mismos datos que el commit)
.venv/bin/python tests/golden.py compare tests/golden/baseline.json --via service
```

`tests/golden.py` compara contra predicciones congeladas en la Mac. Si dice `AVISO: los
datos no son los mismos`, los datos ya cambiaron y la comparación no aplica (no es un error del modelo).

## Credenciales (`.env.local`, nunca en git)

```bash
cp .env.example .env.local && chmod 600 .env.local
```

| Variable | Para qué | ¿Obligatoria? |
|---|---|---|
| `FOOTBALL_DATA_API_KEY` | `update_data.py` (football-data.org) | Sí, para actualizar datos Premier |
| `SAFESPORTS_PANEL_URL` | URL del panel (default: deploy de Vercel) | Solo con `--send` |
| `SAFESPORTS_USER_API_KEY` **o** `IMPORT_API_SECRET` **o** `SAFESPORTS_PANEL_EMAIL`+`SAFESPORTS_PANEL_PASSWORD` | Autenticación del panel | Solo con `--send` |

Las variables del entorno (p. ej. inyectadas por systemd/orquestador) tienen prioridad sobre `.env.local`.

## Ejecutar predicciones

```bash
.venv/bin/python scripts/update_data.py                 # 1) datos Premier al día (caché 6 h; --force para forzar)
.venv/bin/python scripts/predict.py                     # 2) Premier, siguiente jornada
.venv/bin/python scripts/predict.py --league liga_mx    #    Liga MX (fase/temporada automáticas)
```

Opciones de `predict.py`: `--matchday N` | `--next` (default) | `--last-finished`, `--season`,
`--phase AP|CL`, `--model <nombre>` (solo Premier), `--send`, `--format json,csv`,
`--strict-data`, `--check`, `-v`.

**Códigos de salida**: `0` OK · `2` modelos inválidos/faltantes o versión de librería distinta · `3` faltan datos (o datos viejos con `--strict-data`) · `4` error al predecir · `5` falló el envío al panel.

La **última línea de stdout** es un resumen JSON (`status`, `matchday`, `model`, `model_release`,
`outputs`, `data_warnings`, `timings_s`) para el orquestador. Los mensajes van a stderr y a `logs/`.

Automatizar: `deploy/systemd/mml-predict.{service,timer}` (ejemplo diario 07:00).

## Dónde quedan los resultados

```
outputs/<liga>/<temporada>[_<fase>]_J<n>_<timestamp>.json   # contrato schema_version 1 (ver inference/output.py)
outputs/<liga>/<temporada>[_<fase>]_J<n>_<timestamp>.csv
outputs/<liga>/latest.json                                   # siempre la última (escritura atómica)
logs/predict.log      # log detallado (rotativo, 5 × 5 MB), incluye la salida del código legacy
logs/runs.jsonl       # una línea por ejecución: estado, duración, jornada, release
```

Cada predicción del JSON trae `predicted_result`, `confidence`, `probabilities`, `over_under`,
`predicted_score` y `panel` (payload soccer-v1 validado con `schemas.MatchPrediction`).

## Actualizar datos

- **Premier**: `scripts/update_data.py` (el mismo mecanismo que `python main.py`: football-data.org +
  limpieza, rechaza actualizaciones que reduzcan los partidos terminados).
- **Liga MX**: no hay actualización automática. Se regenera en desarrollo con `src/build_ligamx_*`
  y se publica `data/ligamx/cleaned/` por git.

`predict.py` avisa en `data_warnings` cuando hay partidos con fecha pasada sin resultado
(datos desactualizados). Con `--strict-data` termina con exit 3 **sin** escribir historial ni enviar.

## Actualizar código o modelos

- **Código**: `git pull`. En la Pi, `update_data.py` y el historial modifican archivos versionados
  (`data/cleaned/*.csv`, `data/prediction_history.json`); si `git pull` choca, conserva el historial
  de la Pi y toma los CSV del repo (`update_data.py --force` los regenera igual).
- **Modelos** (procedimiento controlado):
  1. En la Mac: entrenar/evaluar (`docs/TRAINING.md`), luego `python scripts/release_models.py --notes "..."`.
  2. Commitear `models/MANIFEST.json` (y `requirements-prod.txt` si cambió alguna versión).
  3. Copiar `release/models-<version>.tar.gz` y `.sha256` a la Pi; `git pull`.
  4. En la Pi: `scripts/install_models.py release/models-<version>.tar.gz` (respalda, verifica, corre `--check`; si falla, restaura solo).
  5. Volver atrás: `scripts/install_models.py --rollback`.

Si entrenas en la Mac sin publicar, la Pi no se entera: sigue con la versión instalada.

## Diagnóstico

| Síntoma | Causa / solución |
|---|---|
| exit 2, `falta el archivo` | Modelos no instalados → `install_models.py <paquete>` |
| exit 2, `sha256 distinto` | Archivo de modelo modificado/reentrenado sin publicar → reinstalar el paquete |
| exit 2, `scikit-learn: instalado X` | Versión de librería ≠ la de serialización → `pip install -r requirements-prod.txt` |
| exit 3, `Faltan datos` | `git pull` / revisar `data/cleaned/` |
| `data_warnings: ... desactualizados` | `update_data.py --force`; revisar `FOOTBALL_DATA_API_KEY` y `logs/predict.log` |
| exit 4, `No hay jornadas pendientes` | Temporada terminada o datos sin calendario nuevo |
| exit 5 | Credenciales/URL del panel; el detalle del POST está en `logs/predict.log` |
| `pip` intenta compilar | No es ARM64/py3.12+, o glibc vieja → `deploy/install_pi.sh` lo diagnostica |

Logs detallados: `.venv/bin/python scripts/predict.py -v` o `tail -f logs/predict.log`.

## Recursos (medidos en Mac M-series; en la Pi se espera ~2–4× más lento, sin medir aún)

Carga de modelos ~2 s, predicción de una jornada <1 s, memoria pico ~190–230 MB,
entorno `.venv` ~300 MB. Holgado para 8 GB de RAM; no usa swap.
