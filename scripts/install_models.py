#!/usr/bin/env python3
"""[PRODUCCIÓN] Instala una versión publicada de modelos (scripts/release_models.py).

    python scripts/install_models.py release/models-2026.12.04-abc123.tar.gz
    python scripts/install_models.py --rollback          # vuelve a la versión anterior

1. Verifica el sha256 del paquete (archivo .sha256 al lado).
2. Respalda los artefactos actuales en models_backup/<version-actual>_<timestamp>/.
3. Extrae SOLO las rutas declaradas en el MANIFEST del paquete (nada fuera de models/).
4. Valida hashes y corre `scripts/predict.py --check` para cada liga; si falla, restaura el respaldo.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.artifacts import MANIFEST_PATH, PROD_ARTIFACTS, sha256  # noqa: E402

BACKUP_DIR = PROJECT_ROOT / "models_backup"


def _current_files() -> list:
    rels = {r for files in PROD_ARTIFACTS.values() for r in files}
    if MANIFEST_PATH.exists():
        rels |= set(json.loads(MANIFEST_PATH.read_text()).get("artifacts", {}))
    rels.add("models/MANIFEST.json")
    return sorted(r for r in rels if (PROJECT_ROOT / r).exists())


def backup() -> Path:
    version = "sin-manifest"
    if MANIFEST_PATH.exists():
        version = json.loads(MANIFEST_PATH.read_text()).get("version", version)
    dest = BACKUP_DIR / f"{version}_{datetime.now():%Y%m%dT%H%M%S}"
    for rel in _current_files():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / rel, target)
    return dest


def restore(src: Path) -> None:
    for f in src.rglob("*"):
        if f.is_file():
            target = PROJECT_ROOT / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)


def check_all() -> bool:
    ok = True
    for league in PROD_ARTIFACTS:
        r = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "predict.py"),
                            "--league", league, "--check"], cwd=PROJECT_ROOT)
        ok &= r.returncode == 0
    return ok


def install(tar_path: Path) -> int:
    sha_file = Path(f"{tar_path}.sha256")
    if not sha_file.exists():
        print(f"Falta {sha_file.name}: no se instala un paquete sin verificar")
        return 1
    expected = sha_file.read_text().split()[0]
    if sha256(tar_path) != expected:
        print("sha256 del paquete NO coincide -- archivo corrupto o alterado")
        return 1

    with tarfile.open(tar_path, "r:gz") as tar:
        manifest = json.load(tar.extractfile("models/MANIFEST.json"))
        allowed = set(manifest["artifacts"]) | {"models/MANIFEST.json"}
        members = []
        for m in tar.getmembers():
            if m.name not in allowed or not m.isfile() or not m.name.startswith("models/"):
                print(f"Paquete inválido: entrada no permitida {m.name!r}")
                return 1
            members.append(m)

        backup_path = backup()
        print(f"Respaldo de la versión actual: {backup_path.relative_to(PROJECT_ROOT)}")
        tar.extractall(PROJECT_ROOT, members=members, filter="data")

    bad = [rel for rel, e in manifest["artifacts"].items() if sha256(PROJECT_ROOT / rel) != e["sha256"]]
    if bad or not check_all():
        print(f"Validación falló ({', '.join(bad) or 'predict.py --check'}); restaurando respaldo...")
        restore(backup_path)
        return 1
    print(f"OK: instalada la versión {manifest['version']}")
    return 0


def rollback() -> int:
    backups = sorted(p for p in BACKUP_DIR.glob("*") if p.is_dir()) if BACKUP_DIR.exists() else []
    if not backups:
        print("No hay respaldos en models_backup/")
        return 1
    last = backups[-1]
    current = backup()
    restore(last)
    print(f"Restaurado {last.name} (la versión que estaba quedó en {current.name})")
    return 0 if check_all() else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("package", nargs="?", type=Path)
    ap.add_argument("--rollback", action="store_true")
    args = ap.parse_args()
    if args.rollback:
        return rollback()
    if not args.package:
        ap.error("indica el paquete .tar.gz o --rollback")
    return install(args.package)


if __name__ == "__main__":
    sys.exit(main())
