# MML-Premier — Despliegue y operación (Raspberry Pi compartida, Docker)

Guía **solo de producción**: generar predicciones con modelos ya entrenados.
Entrenar/evaluar modelos se hace en desarrollo (Mac) — ver `docs/TRAINING.md`.
Las reglas comunes a todos los proyectos de la Pi están en `deploy/CONTRATO_DESPLIEGUE.md`.

## Qué hace

Predice partidos de fútbol por jornada y los guarda en JSON/CSV (opcionalmente
los envía a safesports-panel):

| Liga | Modelo | Salida |
|---|---|---|
| Premier League | `gradient_boosting_v2` (GradientBoostingClassifier, elegido automáticamente; `random_forest`, `gradient_boosting`, `logistic_regression` disponibles con `--model`) + RandomForestRegressor de goles para Over/Under | 1X2 + probabilidades + O/U + marcador |
| Liga MX | Ensamble `core/`: XGBoost calibrado (1X2) + Dixon-Coles (marcador, O/U) + GLM Poisson | 1X2 + probabilidades + O/U + marcador |

**Producción nunca entrena**: si falta un modelo o su hash no coincide con `models/MANIFEST.json`,
sale con exit 2. Liga MX **no** está lista para uso real: sus datos no se actualizan en la Pi.

## La imagen

`ghcr.io/alejandrochaveza/mml-premier:<versión>` (linux/arm64 y linux/amd64), **privada**. Trae
Python 3.13, `requirements-prod.txt`, el código, los modelos de una versión publicada y los datos
semilla. No trae secretos (`.dockerignore` es una lista de permitidos).

| Comando | Qué hace |
|---|---|
| `check` | Valida modelos, librerías y datos, y carga los modelos. No predice. |
| `update [--force]` | Actualiza datos Premier desde football-data.org (necesita `FOOTBALL_DATA_API_KEY`). Caché de 6 h. |
| `predict [--send] [--strict-data] [--league liga_mx] [--matchday N] ...` | Predice lo siguiente pendiente. Mismas opciones que `scripts/predict.py`. |
| `selftest` | Compara contra `tests/golden/baseline.json`. Solo tiene sentido **sin** volúmenes (datos semilla). |

**Códigos de salida**: `0` OK · `1` error inesperado · `2` modelos inválidos/faltantes o versión de librería distinta · `3` datos (faltan, `update` falló, o viejos con `--strict-data`) · `4` error al predecir · `5` falló el envío al panel.
La **última línea de stdout** es un resumen JSON (`project`, `command`, `status`, `exit_code`, `error`, `model_release`, `n_predictions`, `sent`, `data_warnings`, …).

## Publicar una versión (en la Mac)

1. Modelos: `python scripts/release_models.py --version <v> --notes "..."` y subir el paquete
   **cifrado** como GitHub Release (una vez por versión de modelos; el repo es público, los modelos no):
   ```bash
   bash scripts/upload_models_release.sh <v>
   ```
   La clave (`MODELS_ARCHIVE_KEY`) vive en `.env.local` y en los secretos de Actions; el script la
   genera la primera vez. Si se pierde la de `.env.local`, se genera otra (los releases viejos
   quedan ilegibles, pero se pueden volver a subir desde `release/`).
2. Commit + push de `models/MANIFEST.json`, `tests/golden/baseline.json` y los datos.
3. Imagen: `gh workflow run docker.yml -f version=<etiqueta>` (ej. `2026.12.29`). El workflow verifica el
   paquete contra el MANIFEST, construye arm64+amd64, corre `check` y `selftest` en ambas y solo
   entonces pone la etiqueta. Ver el resultado: `gh run watch`.

## En la Pi (primera vez)

Requisito: Raspberry Pi OS **64 bits** con Docker (`docker --version`). Si no hay Docker, instalarlo
es un cambio del sistema compartido: avisar al resto antes (contrato §0).

La imagen es privada: la Pi necesita un token de GitHub **solo de lectura de paquetes**
(*classic*, scope `read:packages`, en github.com → Settings → Developer settings → Personal access
tokens). Como la cuenta de la Pi es compartida, los demás pueden verlo: que no tenga más permisos.

```bash
echo "<token>" | docker login ghcr.io -u alejandrochaveza --password-stdin   # una vez
IMG=ghcr.io/alejandrochaveza/mml-premier:<etiqueta>
docker pull $IMG
docker run --rm $IMG selftest            # debe decir "OK: predicciones idénticas" (ARM64 real)

sudo mkdir -p /srv/mml/premier/{outputs,logs,state} /etc/mml
sudo chown -R 1000:1000 /srv/mml/premier          # la imagen corre como uid 1000
sudo install -m 600 -o 1000 /dev/null /etc/mml/premier.env
nano /etc/mml/premier.env                         # variables de abajo
```

`/etc/mml/premier.env`:

| Variable | Para qué | ¿Obligatoria? |
|---|---|---|
| `FOOTBALL_DATA_API_KEY` | `update` (football-data.org) | Sí, para actualizar datos |
| `SAFESPORTS_PANEL_URL` | URL del panel de producción | Solo con `--send` |
| `SAFESPORTS_USER_API_KEY` **o** `SAFESPORTS_PANEL_EMAIL`+`SAFESPORTS_PANEL_PASSWORD` | Usuario **propio** de Premier en el panel. **No** usar `IMPORT_API_SECRET` en la Pi (contrato §7). | Solo con `--send` |
| `TZ` | p. ej. `America/Mexico_City` (horas de `generated_at` y logs) | No |

## Ejecutar

```bash
RUN="docker run --rm --env-file /etc/mml/premier.env \
  -v /srv/mml/premier/outputs:/outputs -v /srv/mml/premier/logs:/logs -v /srv/mml/premier/state:/state $IMG"

$RUN check
$RUN update
$RUN predict --strict-data           # sin enviar: revisar /srv/mml/premier/outputs/premier_league/latest.json
$RUN predict --strict-data --send    # enviar al panel (solo la Pi envía, contrato §8)
```

La primera ejecución copia los datos de la imagen a `/srv/mml/premier/state/data`; desde entonces se
usan (y actualizan) los de `state/`, incluido `prediction_history.json`. Una imagen nueva **no**
reemplaza esos datos.

## Dónde quedan los resultados (en la Pi)

```
/srv/mml/premier/outputs/<liga>/latest.json                 # schema_version 1 (ver inference/output.py)
/srv/mml/premier/outputs/<liga>/<temporada>[_<fase>]_J<n>_<timestamp>.{json,csv}
/srv/mml/premier/logs/predict.log    # log detallado (rotativo, 5 × 5 MB)
/srv/mml/premier/logs/runs.jsonl     # una línea por ejecución
/srv/mml/premier/state/data/         # datos actualizados + historial
```

## Actualizar o volver atrás

Cambiar `IMG` a la etiqueta nueva (o a la anterior para volver atrás) y correr `check`. Las
imágenes viejas siguen en el registro; las etiquetas no se reescriben nunca. (Con `mml-infra`
esto será `mml deploy` / `mml rollback`, contrato §9 — todavía no existe.)

## Diagnóstico

| Síntoma | Causa / solución |
|---|---|
| exit 1, `volúmenes no escribibles` | `sudo chown -R 1000:1000 /srv/mml/premier` |
| exit 2 | Imagen mal construida (no debería pasar: CI la prueba) → usar otra etiqueta |
| exit 3 en `update` | Falta/expiró `FOOTBALL_DATA_API_KEY`, o la API falló; se conservan los datos anteriores |
| `data_warnings: ... desactualizados` | Correr `update`; con `--strict-data`, `predict` sale con 3 sin enviar |
| exit 4, `No hay jornadas pendientes` | Temporada terminada o datos sin calendario nuevo |
| exit 5 | Credenciales/URL del panel; detalle en `logs/predict.log` |
| `selftest` dice `AVISO: los datos no son los mismos` | Se corrió con `-v .../state:/state`; correrlo sin volúmenes |

Logs: `tail -f /srv/mml/premier/logs/predict.log`, o `$RUN predict -v`.

## Recursos

En la Mac: carga de modelos ~1.5 s, predicción de una jornada <1 s, memoria pico ~210 MB.
En la Pi se espera 2–4× más lento (sin medir aún). Imagen: ~400 MB descomprimida.

---

`deploy/install_pi.sh` y `deploy/systemd/` son de la instalación nativa anterior: **no usarlos en la
Pi compartida** (el contrato prohíbe instalar fuera de Docker). Se conservan como referencia.
