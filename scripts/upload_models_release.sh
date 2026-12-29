#!/usr/bin/env bash
# [DESARROLLO] Sube una versión de modelos, CIFRADA, como GitHub Release "models-<versión>".
#
#   bash scripts/upload_models_release.sh 2026.12.29-retrain-j17
#
# El repo es público pero los modelos no: se sube release/models-<v>.tar.gz cifrado con
# AES-256 (OpenSSL, PBKDF2). La clave está en .env.local (MODELS_ARCHIVE_KEY, nunca en git)
# y como secreto de GitHub Actions con el mismo nombre; el workflow docker.yml la usa para
# descifrar y verifica el sha256 del paquete original. La primera vez el script genera la
# clave y la carga en Actions.
set -euo pipefail
cd "$(dirname "$0")/.."

V="${1:?uso: $0 <versión de models/MANIFEST.json>}"
TGZ="release/models-$V.tar.gz"
[ -f "$TGZ" ] && [ -f "$TGZ.sha256" ] || { echo "ERROR: falta $TGZ(.sha256); corre scripts/release_models.py" >&2; exit 1; }
[ "$(python3 -c 'import json; print(json.load(open("models/MANIFEST.json"))["version"])')" = "$V" ] \
  || { echo "ERROR: models/MANIFEST.json no es la versión $V" >&2; exit 1; }
(cd release && shasum -a 256 -c "models-$V.tar.gz.sha256" >/dev/null) || { echo "ERROR: sha256 no coincide" >&2; exit 1; }
git check-ignore -q .env.local || { echo "ERROR: .env.local no está en .gitignore" >&2; exit 1; }

OPENSSL=/opt/homebrew/opt/openssl@3/bin/openssl
[ -x "$OPENSSL" ] || OPENSSL=openssl

KEY="$(grep -E '^MODELS_ARCHIVE_KEY=' .env.local 2>/dev/null | cut -d= -f2- || true)"
if [ -z "$KEY" ]; then
  echo "Generando MODELS_ARCHIVE_KEY (se guarda en .env.local y en los secretos de Actions)" >&2
  KEY="$("$OPENSSL" rand -base64 48 | tr -d '\n')"
  printf '\n# Clave para cifrar los paquetes de modelos (scripts/upload_models_release.sh)\nMODELS_ARCHIVE_KEY=%s\n' "$KEY" >> .env.local
  printf '%s' "$KEY" | gh secret set MODELS_ARCHIVE_KEY
fi

ENC="$TGZ.enc"
MODELS_ARCHIVE_KEY="$KEY" "$OPENSSL" enc -aes-256-cbc -pbkdf2 -iter 600000 -salt \
  -in "$TGZ" -out "$ENC" -pass env:MODELS_ARCHIVE_KEY
# Prueba de ida y vuelta antes de subir
MODELS_ARCHIVE_KEY="$KEY" "$OPENSSL" enc -d -aes-256-cbc -pbkdf2 -iter 600000 \
  -in "$ENC" -pass env:MODELS_ARCHIVE_KEY | cmp - "$TGZ"

gh release create "models-$V" "$ENC" "$TGZ.sha256" \
  --title "Modelos $V (cifrados)" \
  --notes "Paquete de modelos cifrado (AES-256). Solo lo usa .github/workflows/docker.yml. $(python3 -c 'import json; print(json.load(open("models/MANIFEST.json")).get("notes",""))')"
echo "OK: release models-$V subido (cifrado)"
