"""Carga de .env / .env.local sin dependencias externas.

Misma semántica que menu_interface.load_env_files(): no pisa variables que ya
estén en el entorno (os.environ.setdefault), así que un orquestador/systemd
puede inyectar credenciales por entorno y tienen prioridad sobre los archivos.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env_files(project_root: Path = PROJECT_ROOT) -> None:
    for env_file in (project_root / ".env", project_root / ".env.local"):
        if not env_file.exists():
            continue
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def football_data_token() -> str:
    """Token de football-data.org (antes hardcodeado en el código).

    Se lee de FOOTBALL_DATA_API_KEY (.env.local o entorno). Falla ruidoso si
    falta, en vez de mandar requests sin autenticar que devuelven 403/datos vacíos.
    """
    load_env_files()
    token = os.environ.get("FOOTBALL_DATA_API_KEY", "").strip()
    if not token:
        raise RuntimeError(
            "Falta FOOTBALL_DATA_API_KEY (token de football-data.org). "
            "Agrégalo a .env.local o al entorno -- ver .env.example.")
    return token
