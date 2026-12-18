# Contrato de despliegue — predictores en la Raspberry Pi compartida

**Versión:** v1 (borrador, 2026-12-15) · **Implementación de referencia:** MML-Premier

Este documento define lo que **cada predictor** (Premier, NBA, MLB, …) tiene que cumplir para
correr en la Raspberry Pi compartida y enviar al mismo safesports-panel. Solo regula la
**frontera** del proyecto: cómo se empaqueta, cómo se ejecuta, qué escribe y cómo envía.
Por dentro cada quien usa el lenguaje, los modelos y la estructura que quiera.

> Este archivo vive por ahora en MML-Premier. Cuando exista el repo de infraestructura de la Pi
> (`mml-infra`, ver §9), se mueve allá y cada proyecto lo enlaza.
>
> **Resumen:** cada proyecto entrega una imagen Docker arm64 con `check` / `update` / `predict`,
> códigos de salida comunes y su salida en `/outputs`. En la Pi todos usan el comando `mml`
> (§9) y nada se instala fuera de Docker.
>
> **Por fases (decidido 2026-12-17):**
> 1. **Ahora, cada repo por separado:** cada proyecto cumple §2–§8 por su cuenta y se prueba en la
>    Pi con `docker run` directo (sin `mml-infra`). Lo único que no se pospone es lo que comparte el
>    panel desde el primer envío (§7–§8): un usuario del panel por proyecto, nada de
>    `IMPORT_API_SECRET`, códigos de equipo estables y `gameDate` con zona horaria.
> 2. **Después, la integración:** `mml-infra`, el comando `mml`, horarios y candado (§9) y el
>    Anexo B se definen cuando haya dos o tres proyectos listos, sin tocar sus repos.

Palabras clave: **DEBE** = obligatorio para entrar a la Pi. **DEBERÍA** = recomendado; si no se
cumple, avisar al resto al dar de alta el proyecto y explicar por qué.

---

## 0. Supuestos: una Pi, una cuenta

- **Una sola Raspberry Pi** para todos los proyectos y **un solo safesports-panel**.
- Todos entran con **la misma cuenta personal de Raspberry Pi Connect** (terminal en el
  navegador). Consecuencias, aceptadas a propósito:
  - En la Pi todos son el **mismo usuario de Linux**: no hay aislamiento entre personas. Los
    secretos de un proyecto los puede leer cualquiera con acceso.
  - Pi Connect personal **no registra quién hizo qué**: ese registro lo lleva `mml` (§9).
  - La terminal de Connect **no transfiere archivos**: todo lo que necesita la Pi se descarga
    (imágenes desde el registro). Nada se copia a mano.
- **Regla de convivencia:** en la Pi no se instala nada fuera de Docker (ni `pip install`, ni
  `apt install`, ni entornos virtuales por proyecto). El trabajo de rutina se hace con `mml`.
  Cambiar el sistema (paquetes, Docker, `mml`) se avisa al resto antes.

## 1. Por qué Docker

Cada proyecto tiene su propia estructura y fija versiones distintas de sus librerías (Premier
necesita scikit-learn 1.9.0 y xgboost 3.4.0 **exactos**, porque los modelos son pickles). En una
sola Pi con un solo Python y un solo usuario eso choca. Con una imagen por proyecto, cada uno trae
sus dependencias, por fuera todos se manejan igual y la Pi solo necesita Docker.

## 2. Imagen

- **DEBE** publicarse en un registro de contenedores: `ghcr.io/<dueño>/<proyecto>:<versión>`.
- **DEBE** construirse para `linux/arm64` (la Pi). **DEBERÍA** construirse también para
  `linux/amd64`, para probarla en laptops x86 y en CI.
- Se construye **fuera de la Pi**: en la laptop del dueño
  (`docker buildx build --platform linux/arm64 --push …`; en Mac M es nativo, en x86 se emula
  con QEMU y tarda más) o en GitHub Actions. La Pi solo descarga.
- **DEBE** traer los modelos ya entrenados **dentro** de la imagen. En la Pi no se entrena nunca:
  si falta un modelo, el proyecto falla con exit 2 (§4), no entrena uno nuevo.
- **DEBE** tener etiquetas inmutables (`2026.12.15`, `1.4.0`…). La Pi **no** usa `latest`: cada
  despliegue fija una versión concreta (§8).
- **DEBE** dejar dentro de la imagen las versiones de las librerías con las que se serializaron los
  modelos. Si el proyecto puede detectar que no coinciden, sale con exit 2.
- **DEBERÍA** pesar menos de ~1 GB y correr como usuario no-root.
- **No DEBE** contener secretos (ni `.env`, ni API keys en el código o en capas de la imagen).

## 3. Comandos

La imagen **DEBE** aceptar estos tres subcomandos como primer argumento:

| Comando | Qué hace | Red | Escribe |
|---|---|---|---|
| `check` | Valida modelos, librerías, datos y configuración, y carga los modelos. **No** predice ni envía. | No hace falta | `/logs` |
| `update` | Actualiza los datos (APIs, scraping…). Si el proyecto no actualiza datos en la Pi, sale con 0 y lo dice en el log. | Sí | `/state`, `/logs` |
| `predict` | Genera las predicciones de lo que toca (siguiente jornada, partidos de hoy…). Con `--send` además las envía al panel. | Solo con `--send` | `/outputs`, `/state`, `/logs` |

```bash
docker run --rm <imagen> check
docker run --rm <imagen> update
docker run --rm <imagen> predict --send
```

- `predict` sin argumentos extra **DEBE** hacer "lo normal": predecir lo siguiente pendiente. Cada
  proyecto puede añadir opciones propias (`--league`, `--matchday`, `--date`…).
- **DEBE** haber una opción para no predecir con datos viejos (Premier: `--strict-data`). Si los
  datos están desactualizados, se sale con 3 **antes** de escribir historial o enviar.
- Cada ejecución termina sola (es un job, no un servidor): el contenedor arranca, hace su trabajo y
  sale.

## 4. Códigos de salida

Iguales para todos, para que la Pi sepa qué pasó sin entender el proyecto:

| Código | Significado |
|---|---|
| `0` | OK |
| `1` | Error no clasificado (bug, excepción inesperada) |
| `2` | Artefactos inválidos: falta un modelo, hash distinto, versión de librería distinta |
| `3` | Datos: faltan, o `update` falló, o están viejos con la opción estricta |
| `4` | Error generando las predicciones |
| `5` | Predicciones generadas y guardadas, pero el envío al panel falló |

## 5. Salida

### 5.1 stdout / stderr

- La **última línea de stdout DEBE** ser un JSON en una sola línea con el resumen de la
  ejecución. Todo lo demás (mensajes, progreso, prints de librerías) va a **stderr** o a `/logs`.
- Campos mínimos del resumen:

```json
{"project": "mml-premier", "command": "predict", "status": "ok", "exit_code": 0,
 "duration_s": 4.1, "model_release": "2026.12.04-baseline", "n_predictions": 10,
 "sent": true, "data_warnings": [], "error": null}
```

`status` es `"ok"` o `"error"`. `error` es un texto corto cuando `exit_code != 0`. Se pueden
añadir más campos (Premier añade `league`, `season`, `matchday`, `model`, `timings_s`, `outputs`).

### 5.2 Archivos de predicciones (`/outputs`)

- **DEBE** escribirse `/outputs/<liga>/latest.json` de forma atómica (escribir a un temporal y
  renombrar). **DEBERÍA** conservarse también una copia con fecha
  (`/outputs/<liga>/<temporada>_J<n>_<timestamp>.json` o equivalente).
- Formato mínimo (`schema_version: 1`):

```json
{
  "schema_version": 1,
  "project": "mml-premier",
  "sport": "soccer",
  "league": "premier_league",
  "generated_at": "2026-12-15T07:00:12-06:00",
  "model_release": "2026.12.04-baseline",
  "data_warnings": [],
  "predictions": [
    {
      "home_team": "Arsenal FC",
      "away_team": "Chelsea FC",
      "match_date": "2026-12-20T15:00:00+00:00",
      "predicted_result": "LOCAL",
      "confidence": 0.62,
      "probabilities": {"LOCAL": 0.62, "EMPATE": 0.21, "VISITANTE": 0.17},
      "panel": { "...": "el payload exacto que se envía (o se enviaría) al panel" }
    }
  ]
}
```

- `sport` usa los valores del panel: `soccer`, `nba`, `mlb`, `nfl`, `nhl`.
- `predicted_result` y las claves de `probabilities` son libres por deporte (fútbol tiene empate,
  NBA no). `confidence` va de 0 a 1.
- Las fechas van en ISO 8601 **con zona horaria**.
- Se pueden añadir campos por predicción (`over_under`, `predicted_score`, …).

### 5.3 Logs (`/logs`)

- **DEBE** añadirse una línea a `/logs/runs.jsonl` por ejecución (el mismo resumen de §5.1 con
  `timestamp`).
- **DEBERÍA** haber un log detallado con rotación (Premier: `predict.log`, 5 × 5 MB).

## 6. Rutas dentro del contenedor

El contenedor se borra después de cada ejecución (`--rm`). Todo lo que deba sobrevivir va en
volúmenes montados en rutas fijas:

| Ruta en el contenedor | En la Pi (host) | Contenido |
|---|---|---|
| `/outputs` | `/srv/mml/<proyecto>/outputs` | Predicciones (§5.2) |
| `/logs` | `/srv/mml/<proyecto>/logs` | Logs (§5.3) |
| `/state` | `/srv/mml/<proyecto>/state` | Datos actualizados, historial, cachés |

- Si el proyecto espera otras rutas internas (p. ej. `data/` dentro del repo), las enlaza en su
  Dockerfile o entrypoint (symlink). La Pi solo conoce estas tres.
- **DEBE** funcionar con `/state` vacío la primera vez: la imagen copia ahí los datos que trae
  incluidos (*seed*) y a partir de entonces usa los de `/state`.
- Ningún proyecto lee ni escribe en las carpetas de otro.

## 7. Configuración y secretos

- Todo por variables de entorno. En la Pi viven en `/etc/mml/<proyecto>.env` (`chmod 600`,
  fuera de git) y se pasan con `env_file`.
- Nombres comunes para el panel (los mismos que ya usa MML-Premier):

| Variable | Uso |
|---|---|
| `SAFESPORTS_PANEL_URL` | URL del panel de producción |
| `SAFESPORTS_USER_API_KEY` | API key `sk_…` del usuario del proyecto |
| `SAFESPORTS_PANEL_EMAIL` / `SAFESPORTS_PANEL_PASSWORD` | Alternativa: el proyecto canjea email+password por una API key |

- **DEBERÍA** usarse **un usuario del panel por proyecto**, no uno compartido: el panel guarda
  `createdBy`, así se sabe quién envió qué y se puede revocar un proyecto sin tumbar a los demás.
  Como en la Pi todos pueden leer todos los `.env` (§0), esto es lo que limita el daño si una
  credencial se filtra.
  Ojo: las API keys del panel caducan (`apiKeyExpiresAt`); con email+password el proyecto puede
  renovarla solo.
- **No** usar `IMPORT_API_SECRET` en la Pi: es el secreto de administrador del panel (entra como
  admin, sin usuario propio) y daría ese acceso a todos los proyectos.
- Las variables propias de cada proyecto (API keys de datos, etc.) son libres.
- `TZ` se fija en el `docker-compose.yml` de la Pi, igual para todos.

## 8. Envío al panel

- **Solo la Pi envía** al panel de producción. Laptops y CI corren `predict` **sin** `--send`, o
  contra un panel local.
- El panel ya deduplica: un envío con el mismo (`sport`, `homeTeam`, `awayTeam`, día de
  `gameDate`) **actualiza** la predicción existente en vez de duplicarla. Por eso reenviar es
  seguro, pero hay dos condiciones:
  - Los códigos de equipo **DEBEN** ser estables. Si un proyecto cambia el código de un equipo
    (`MCI` → `MANC`), el panel lo trata como un partido nuevo y queda duplicado.
  - `gameDate` **DEBE** ir en UTC o con zona horaria explícita. Si no, el "mismo día" puede no
    coincidir.
- Antes de enviar, el payload **DEBE** validarse contra el contrato del panel:
  - Fútbol: `GET /api/predictions/import` devuelve el contrato `soccer-v1`. Premier lo valida con
    `schemas.MatchPrediction` antes de enviar.
  - NBA / MLB / NFL: los campos de `nbaData` / `mlbData` / `nflData` los valida
    `lib/validations.ts` del panel. Si un POST falla, la respuesta trae el error por partido.
- Si el envío falla: los archivos de `/outputs` ya quedaron escritos, se sale con 5 y la Pi avisa.

## 9. Lado de la Pi: `mml-infra` y el comando `mml`

Un repo pequeño, separado de los predictores, clonado en la Pi en `/srv/mml/infra`:

```
mml-infra/
  docker-compose.yml      # un servicio por proyecto, con versión fija de imagen
  schedules/              # cuándo corre cada proyecto (timers de systemd)
  bin/mml                 # el comando de todos los días
  CONTRATO_DESPLIEGUE.md  # este documento
```

Ejemplo de servicio:

```yaml
services:
  premier:
    image: ghcr.io/alejandrochaveza/mml-premier:2026.12.15
    env_file: /etc/mml/premier.env
    environment: { TZ: America/Mexico_City }
    volumes:
      - /srv/mml/premier/outputs:/outputs
      - /srv/mml/premier/logs:/logs
      - /srv/mml/premier/state:/state
    mem_limit: 1g
    profiles: [jobs]        # no arranca con `up`; solo con `run`
```

### 9.1 `mml`: lo único que se usa en la terminal de la Pi

```
mml status                                  # versión desplegada, última ejecución y exit code de cada proyecto
mml run <proyecto> <check|update|predict> [args]
mml logs <proyecto> [-f]
mml deploy <proyecto> <versión> --por <nombre>
mml rollback <proyecto> --por <nombre>
mml history                                 # quién desplegó qué y cuándo
```

- **Candado global:** `mml run` (y los horarios, que también usan `mml run`) toma un candado
  (`flock`), así que **nunca corren dos trabajos a la vez** aunque alguien lance uno a mano.
  Así la RAM de la Pi alcanza sin calcular límites entre proyectos.
- **`mml deploy`:** cambia la etiqueta en `docker-compose.yml`, hace `pull`, corre `check` con la
  imagen nueva y, si `check` no sale con 0, **vuelve sola** a la versión anterior. Si sale bien,
  hace commit en el git local de `/srv/mml/infra` con `--por` como autor.
- **`--por` es obligatorio** en `deploy` y `rollback`: como la cuenta de Pi Connect es compartida,
  ese git local es el único registro de quién cambió qué.

### 9.2 Horarios

Cada proyecto declara su horario en `schedules/` (timer de systemd del usuario de la Pi), que
ejecuta `mml run <proyecto> update` y luego `mml run <proyecto> predict --send --strict-data`
(o lo que el proyecto necesite). Los horarios **DEBERÍAN** escalonarse; si coinciden, el candado
los pone en fila.

- Un `update` que falla (3) no impide predecir con los datos anteriores. Lo decide el horario de
  cada proyecto: Premier sigue y deja que `--strict-data` frene si los datos quedaron viejos.
- Si un exit code no es 0, la Pi avisa (canal por decidir, Anexo B).

## 10. Publicar una versión

1. El dueño construye y publica la imagen arm64 desde su laptop o con GitHub Actions (§2).
2. Opcional pero recomendado: la prueba en su máquina con `docker run --rm <imagen> check`
   (en una Mac M corre la variante arm64 nativa).
3. Entra a la Pi por Pi Connect y corre `mml deploy <proyecto> <versión> --por <nombre>`.
4. Si algo sale mal después: `mml rollback <proyecto> --por <nombre>`.

Nadie más tiene que intervenir, y un deploy solo toca el servicio de su proyecto.

## 11. Checklist para dar de alta un proyecto

- [ ] Imagen en `ghcr.io/...` para `linux/arm64`, con etiqueta fija.
- [ ] `check`, `update` y `predict` funcionan; `check` sale con 0 en arm64.
- [ ] Códigos de salida de §4.
- [ ] Última línea de stdout = resumen JSON (§5.1); `/logs/runs.jsonl`.
- [ ] `/outputs/<liga>/latest.json` con `schema_version`, `project`, `sport` (§5.2).
- [ ] Arranca con `/state` vacío.
- [ ] Sin secretos en la imagen; variables de §7 en `/etc/mml/<proyecto>.env`.
- [ ] Usuario propio en el panel; códigos de equipo estables; `gameDate` con zona horaria.
- [ ] Servicio en `docker-compose.yml` y horario en `schedules/` de `mml-infra`.

---

## Anexo A — Estado de MML-Premier frente a este contrato

Premier ya tiene casi todo en `inference/` + `scripts/predict.py` + `scripts/update_data.py`.
Falta:

| Punto | Hoy | Qué falta |
|---|---|---|
| §2 Imagen | No hay Dockerfile; despliegue nativo con `deploy/install_pi.sh` | Dockerfile multi-arch (Python 3.13 + `requirements-prod.txt` + paquete de modelos) y workflow de GitHub Actions |
| §3 Comandos | Scripts separados (`scripts/predict.py --check`, `scripts/update_data.py`) | Entrypoint que traduzca `check` / `update` / `predict` a esos scripts |
| §4 `update` | Sale con `1` si falla | Cambiar a `3` |
| §5.1 Resumen | Tiene `league`, `status`, `exit_code`, `duration_s`, `model_release`, … | Añadir `project` y `command`; `update_data.py` no imprime resumen en stdout (solo `runs.jsonl`) |
| §5.2 Salida | `outputs/<liga>/latest.json`, `schema_version: 1` | Añadir `project` y `sport` |
| §6 Rutas | Usa `outputs/`, `logs/`, `data/` dentro del repo | Symlinks a `/outputs`, `/logs`, `/state`; *seed* de `data/` y `prediction_history.json` hacia `/state` |
| §7 Config | Lee `.env.local` y variables de entorno (las de entorno tienen prioridad) | Nada: ya cumple |
| §7/§8 Envío | Valida con `schemas.MatchPrediction`; con email+password pide una API key nueva en cada envío. También acepta `IMPORT_API_SECRET` | Ya cumple; en la Pi configurar usuario propio, no `IMPORT_API_SECRET` |

## Anexo B — Pendiente de decidir

- **Registro público o privado.** El repo de MML-Premier es público, así que su imagen en GHCR
  también lo sería (con los modelos dentro). Si algún proyecto no puede ser público, la Pi necesita
  un token de lectura de GHCR (`docker login ghcr.io`). Con la cuenta compartida (§0) ese token lo
  pueden ver todos: que sea **solo de lectura**.
- **Quién cambia el sistema de la Pi** (Docker, `mml`, paquetes del sistema). Con una cuenta
  compartida cualquiera puede hacerlo; conviene que sea una persona, o al menos avisar antes (§0).
- **Cómo se avisa de un fallo** (exit ≠ 0): mensaje, correo, notificación del panel…
- **Si la cuenta compartida se queda corta** (alguien sale del grupo, hace falta saber quién entró):
  la salida es Connect for Organisations (US$0.50 por dispositivo al mes, usuarios ilimitados, con
  roles y auditoría). El resto del contrato no cambia.
- **Proyectos que no son Python:** el contrato no depende del lenguaje, pero hay que confirmar que
  cada uno puede generar una imagen arm64.
