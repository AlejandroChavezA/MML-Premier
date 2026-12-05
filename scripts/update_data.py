#!/usr/bin/env python3
"""[PRODUCCIÓN] Actualiza los datos de la temporada actual. Paso separado de predict.py.

    python scripts/update_data.py            # respeta el caché de 6 h (.update_cache.json)
    python scripts/update_data.py --force    # actualiza siempre (lo mismo que hace `python main.py`)

Premier: usa exactamente main.update_data_if_needed() -- football-data.org
(update_premier_data.py, ~2 llamadas a la API para la temporada actual) +
src/data_cleaning.py, con su misma validación anti-regresión (no acepta una
actualización que reduzca los partidos terminados). Necesita FOOTBALL_DATA_API_KEY.

Liga MX: todavía no se actualiza automáticamente (los scripts src/build_ligamx_*
requieren pasos manuales, ver CLAUDE.md). Actualizar en desarrollo y publicar
data/ligamx/cleaned/ con git.

Códigos de salida: 0 OK, 1 la actualización falló (quedan los datos anteriores).
"""
import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.runlog import captured_prints, logger, record_run, setup_logging  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--league", default="premier_league", choices=["premier_league"])
    ap.add_argument("--force", action="store_true", help="Ignorar el caché de 6 horas")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    setup_logging(verbose=args.verbose)
    t0 = time.perf_counter()
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from env_utils import load_env_files
    load_env_files()  # el subproceso update_premier_data.py hereda FOOTBALL_DATA_API_KEY

    import main as legacy_main
    with captured_prints():
        ok = legacy_main.update_data_if_needed(force=args.force)
    duration = round(time.perf_counter() - t0, 2)
    record_run({"command": "update_data", "league": args.league, "status": "ok" if ok else "error",
                "duration_s": duration})
    if ok:
        logger.info("Datos de %s actualizados (%.1fs)", args.league, duration)
        return 0
    logger.error("La actualización falló; se conservan los datos anteriores (ver logs/predict.log)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
