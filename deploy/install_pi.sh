#!/usr/bin/env bash
# OBSOLETO para la Pi compartida: el contrato (deploy/CONTRATO_DESPLIEGUE.md) prohíbe instalar fuera
# de Docker. Usar la imagen (deploy/README_DEPLOY.md). Se conserva como referencia de la instalación nativa.
# Instalación del entorno de PRODUCCIÓN en Raspberry Pi (ARM64, Python 3.13).
# No usa sudo: si falta algo del sistema, lo dice y se detiene.
#
#   cd ~/MML-Premier && bash deploy/install_pi.sh
#
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
fail() { echo "ERROR: $*" >&2; exit 1; }

echo "== Verificando plataforma"
[ "$(uname -m)" = "aarch64" ] || fail "se esperaba aarch64, hay $(uname -m)"
if command -v dpkg >/dev/null; then
  arch="$(dpkg --print-architecture)"
  [ "$arch" = "arm64" ] || fail "userland '$arch': no hay wheels para 32 bits; instala Raspberry Pi OS de 64 bits"
fi
"$PYTHON" -c 'import sys; assert sys.version_info >= (3, 12), sys.version' \
  || fail "se necesita Python >= 3.12 (xgboost 3.4.0)"
"$PYTHON" -c 'import venv' 2>/dev/null || fail "falta python3-venv: sudo apt install python3-venv"
glibc="$(ldd --version | head -1 | grep -oE '[0-9]+\.[0-9]+$')"
"$PYTHON" -c "import sys; sys.exit(0 if tuple(map(int,'$glibc'.split('.'))) >= (2,28) else 1)" \
  || fail "glibc $glibc < 2.28 (los wheels son manylinux_2_28)"
ldconfig -p 2>/dev/null | grep -q libgomp.so.1 || fail "falta libgomp1 (XGBoost): sudo apt install libgomp1"
echo "   aarch64/arm64, $("$PYTHON" --version), glibc $glibc, libgomp OK"

echo "== Creando .venv e instalando requirements-prod.txt (solo wheels binarios)"
[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet --only-binary=:all: -r requirements-prod.txt

echo "== Directorios de trabajo"
mkdir -p outputs logs release

if [ ! -f .env.local ]; then
  echo "AVISO: no existe .env.local -- copia .env.example y completa credenciales (ver deploy/README_DEPLOY.md)"
fi

echo "== Validación"
if .venv/bin/python scripts/predict.py --check; then
  echo "OK: listo para predecir"
else
  echo "Faltan modelos: instala una versión con"
  echo "   .venv/bin/python scripts/install_models.py release/models-<version>.tar.gz"
fi
