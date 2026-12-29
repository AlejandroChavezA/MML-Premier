# Imagen de producción de MML-Premier (contrato de despliegue: deploy/CONTRATO_DESPLIEGUE.md).
#
# Requiere en el contexto los modelos de una versión publicada, extraídos en models/
# (scripts/release_models.py -> release/models-<versión>.tar.gz). La build falla si los
# hashes no coinciden con models/MANIFEST.json. Lo hace solo .github/workflows/docker.yml.
#
#   docker buildx build --platform linux/arm64 -t ghcr.io/alejandrochaveza/mml-premier:<versión> .
#
# No contiene secretos: .dockerignore es una lista de permitidos (nada de .env*).
FROM python:3.13-slim-bookworm

# libgomp1: OpenMP de XGBoost. tzdata: para que TZ (fijada en la Pi) funcione.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 tzdata \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements-prod.txt .
RUN pip install --only-binary=:all: -r requirements-prod.txt

# Código (solo lo que usa producción; ver deploy/README_DEPLOY.md)
COPY schemas.py main.py update_premier_data.py ./
COPY inference/ inference/
COPY scripts/ scripts/
COPY src/ src/
COPY src_v2/ src_v2/
COPY core/ core/
COPY config/ config/
COPY tests/golden.py tests/golden.py
COPY tests/golden/baseline.json tests/golden/baseline.json
COPY deploy/docker/entrypoint.sh /usr/local/bin/mml-entrypoint

# Modelos de la versión publicada + verificación de hashes contra el MANIFEST
COPY models/ models/
RUN python -c "import sys; sys.path.insert(0, '.'); from inference.artifacts import validate_artifacts; \
validate_artifacts(['premier_league', 'liga_mx']); print('modelos OK')"

# Bytecode precompilado: con PYTHONDONTWRITEBYTECODE no se escribe en ejecución, pero sí se lee
RUN python -m compileall -q inference scripts src src_v2 core schemas.py main.py update_premier_data.py

# Datos semilla: se copian a /state/data la primera vez (entrypoint)
COPY data/ seed/data/

# Rutas del contrato (§6). Todo lo que se escribe en ejecución cae en un volumen.
RUN useradd --uid 1000 --create-home mml \
 && mkdir -p /outputs /logs /state \
 && chown mml:mml /outputs /logs /state \
 && ln -s /state/data data \
 && ln -s /outputs outputs \
 && ln -s /logs logs \
 && ln -s /state/.update_cache.json .update_cache.json \
 && chmod 755 /usr/local/bin/mml-entrypoint

USER mml
VOLUME ["/outputs", "/logs", "/state"]

ARG GIT_COMMIT=unknown
ARG MODELS_RELEASE=unknown
LABEL org.opencontainers.image.source="https://github.com/AlejandroChavezA/MML-Premier" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.description="MML-Premier: predicciones Premier League / Liga MX" \
      mml.models_release="${MODELS_RELEASE}"

ENTRYPOINT ["mml-entrypoint"]
CMD ["predict"]
