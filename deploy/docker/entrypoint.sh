#!/usr/bin/env bash
# Entrypoint de la imagen de MML-Premier (contrato de despliegue §3, deploy/CONTRATO_DESPLIEGUE.md).
#
#   docker run --rm <imagen> check                      # valida modelos/librerías/datos y carga modelos
#   docker run --rm <imagen> update [--force]           # actualiza datos Premier (football-data.org)
#   docker run --rm <imagen> predict [--send] [...]     # predice lo siguiente pendiente
#   docker run --rm <imagen> selftest                   # compara contra tests/golden/baseline.json
#
# Rutas (§6): /outputs, /logs y /state son volúmenes. /app/data -> /state/data,
# /app/outputs -> /outputs, /app/logs -> /logs (symlinks creados en el Dockerfile).
# La primera vez (/state vacío) se copian los datos incluidos en la imagen (seed).
set -euo pipefail

# Rutas fijas del contrato; las variables MML_* solo existen para probar el entrypoint sin Docker.
APP="${MML_APP:-/app}"
STATE="${MML_STATE:-/state}"
OUTPUTS="${MML_OUTPUTS:-/outputs}"
LOGS="${MML_LOGS:-/logs}"
cd "$APP"

summary_error() {  # última línea de stdout = resumen JSON, también cuando falla el propio entrypoint
  python - "$1" "$2" "$3" <<'EOF'
import json, sys
print(json.dumps({"project": "mml-premier", "command": sys.argv[1], "status": "error",
                  "exit_code": int(sys.argv[2]), "error": sys.argv[3]}, ensure_ascii=False))
EOF
}

cmd="${1:-}"
[ $# -gt 0 ] && shift

if [ ! -w "$STATE" ] || [ ! -w "$OUTPUTS" ] || [ ! -w "$LOGS" ]; then
  echo "ERROR: /state, /outputs y /logs deben ser escribibles por el uid $(id -u)" >&2
  summary_error "${cmd:-none}" 1 "volúmenes no escribibles por uid $(id -u)"
  exit 1
fi

# Seed: solo si /state todavía no tiene datos. Después siempre manda lo que hay en /state.
if [ ! -d "$STATE/data" ]; then
  echo "Inicializando $STATE/data con los datos incluidos en la imagen" >&2
  cp -a "$APP/seed/data" "$STATE/data.tmp" && mv "$STATE/data.tmp" "$STATE/data"
fi

case "$cmd" in
  check)    exec python scripts/predict.py --check "$@" ;;
  update)   exec python scripts/update_data.py "$@" ;;
  predict)  exec python scripts/predict.py "$@" ;;
  selftest) exec python tests/golden.py compare tests/golden/baseline.json --via service "$@" ;;
  *)
    echo "Uso: <imagen> check | update [--force] | predict [--send] [--league ...] | selftest" >&2
    summary_error "${cmd:-none}" 1 "comando desconocido: ${cmd:-<vacío>}"
    exit 1 ;;
esac
