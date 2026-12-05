"""Inventario de artefactos de producción y validación de models/MANIFEST.json.

Única fuente de verdad de "qué necesita producción": scripts/release_models.py
empaqueta exactamente PROD_ARTIFACTS, y scripts/predict.py valida contra el
manifiesto antes de cargar nada.
"""
import hashlib
import json
from importlib import metadata
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "models" / "MANIFEST.json"

# Artefactos que carga la inferencia, por liga. Rutas relativas a PROJECT_ROOT.
PROD_ARTIFACTS: Dict[str, Dict[str, str]] = {
    "premier_league": {
        # src/prediction_models.py:MatchPredictor.load_models()
        "models/winner_predictor.pkl": "gradient_boosting_v2 (modelo por defecto) - GradientBoostingClassifier",
        "models/winner_features.pkl": "columnas (32) de gradient_boosting_v2",
        "models/random_forest.pkl": "random_forest - RandomForestClassifier",
        "models/gradient_boosting.pkl": "gradient_boosting - GradientBoostingClassifier",
        "models/logistic_regression.pkl": "logistic_regression - LogisticRegression",
        "models/scaler.pkl": "StandardScaler de logistic_regression",
        "models/feature_columns.pkl": "columnas (65) de los modelos legacy",
        "models/performance.pkl": "métricas offline (fallback de selección de modelo)",
        # src/goals_predictor.py:GoalsPredictor.load_model()
        "models/goals_predictor.pkl": "Over/Under - RandomForestRegressor de goles",
        "models/goals_columns.pkl": "columnas legacy del modelo de goles",
        "models/goals_features.pkl": "columnas (32) con las que se entrenó goals_predictor.pkl",
    },
    "liga_mx": {
        # core/predict_week.py:load_ensemble_models()
        "models/liga_mx/outcome_xgb.pkl": "1X2 - XGBClassifier calibrado (isotónico)",
        "models/liga_mx/outcome_xgb_features.pkl": "columnas (35) de outcome_xgb",
        "models/liga_mx/goals_glm.pkl": "Over/Under - PoissonRegressor",
        "models/liga_mx/goals_glm_features.pkl": "columnas de goals_glm",
        "models/liga_mx/dixon_coles.json": "marcador - parámetros Dixon-Coles",
    },
}

# Datos indispensables para inferir (globs relativos a PROJECT_ROOT; cada uno
# debe matchear al menos un archivo).
REQUIRED_DATA: Dict[str, List[str]] = {
    "premier_league": [
        "data/cleaned/matches_*_cleaned.csv",
        "data/cleaned/standings_*_cleaned.csv",
        "data/cleaned/teams_cleaned.csv",
        "data/promoted_baseline.json",
        "data/championship_seeds.json",
    ],
    "liga_mx": [
        "data/ligamx/cleaned/matches_*_cleaned.csv",
        "data/ligamx/cleaned/standings_*_cleaned.csv",
    ],
}

# Librerías con las que se serializaron los modelos: deben coincidir EXACTO
# (pickle de sklearn/xgboost no garantiza compatibilidad entre versiones).
STRICT_LIBS = ["scikit-learn", "xgboost"]
# Deben coincidir en versión mayor; una diferencia menor solo se avisa.
SOFT_LIBS = ["numpy", "pandas", "scipy"]


class ArtifactError(Exception):
    """Falta un artefacto, su hash no coincide o la librería no es compatible."""


class DataError(Exception):
    """Faltan datos indispensables para la inferencia."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def installed_version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "no instalado"


def load_manifest(path: Path = MANIFEST_PATH) -> Dict:
    if not path.exists():
        raise ArtifactError(
            f"No existe {path.relative_to(PROJECT_ROOT)}. Instala una versión de modelos con "
            f"scripts/install_models.py (o genérala en desarrollo con scripts/release_models.py).")
    return json.loads(path.read_text())


def validate_artifacts(leagues: List[str], check_hashes: bool = True,
                       allow_version_mismatch: bool = False) -> Dict:
    """Valida artefactos y librerías para `leagues`. Devuelve {'manifest', 'warnings'}.

    Lanza ArtifactError en cualquier problema que pueda cambiar las predicciones.
    """
    manifest = load_manifest()
    entries = manifest.get("artifacts", {})
    warnings: List[str] = []
    errors: List[str] = []

    for league in leagues:
        for rel in PROD_ARTIFACTS[league]:
            path = PROJECT_ROOT / rel
            if rel not in entries:
                errors.append(f"{rel}: no está en MANIFEST.json")
            elif not path.exists():
                errors.append(f"{rel}: falta el archivo")
            elif check_hashes and sha256(path) != entries[rel]["sha256"]:
                errors.append(f"{rel}: sha256 distinto al de MANIFEST.json "
                              f"(versión {manifest.get('version')}) -- ¿modelo reentrenado sin publicar?")

    for lib, expected in manifest.get("libraries", {}).items():
        have = installed_version(lib)
        if lib in STRICT_LIBS and have != expected:
            msg = f"{lib}: instalado {have}, los modelos se guardaron con {expected}"
            (warnings if allow_version_mismatch else errors).append(msg)
        elif lib in SOFT_LIBS and have != expected:
            if have.split(".")[0] != expected.split(".")[0]:
                errors.append(f"{lib}: instalado {have}, esperado {expected} (versión mayor distinta)")
            else:
                warnings.append(f"{lib}: instalado {have}, esperado {expected}")

    if errors:
        raise ArtifactError("; ".join(errors))
    return {"manifest": manifest, "warnings": warnings}


def validate_data(league: str) -> None:
    missing = [g for g in REQUIRED_DATA[league] if not list(PROJECT_ROOT.glob(g))]
    if missing:
        raise DataError(f"Faltan datos para {league}: {', '.join(missing)}")
