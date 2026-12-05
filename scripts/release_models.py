#!/usr/bin/env python3
"""[DESARROLLO] Publica una versión de los modelos para producción.

Toma exactamente los artefactos de inference/artifacts.py:PROD_ARTIFACTS tal
como están hoy en models/ (no entrena nada), y genera:

    models/MANIFEST.json                     -> versionarlo en git (liga código <-> modelos)
    release/models-<version>.tar.gz          -> copiarlo a la Raspberry Pi
    release/models-<version>.tar.gz.sha256

    python scripts/release_models.py                    # versión = fecha + commit
    python scripts/release_models.py --version 2026.12.04-gbv2 --notes "modelos 2026-07-15"

Correrlo con el MISMO entorno con el que se entrenaron los modelos: registra
las versiones instaladas de scikit-learn/xgboost/numpy/... y verifica que
coincidan con la versión de sklearn embebida en cada pickle.
"""
import argparse
import json
import pickletools
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.artifacts import (MANIFEST_PATH, PROD_ARTIFACTS, SOFT_LIBS, STRICT_LIBS,  # noqa: E402
                                 installed_version, sha256)


def embedded_sklearn_versions(path: Path) -> set:
    """Lee `_sklearn_version` del pickle sin deserializarlo (no ejecuta código)."""
    if path.suffix != ".pkl":
        return set()
    versions, prev = set(), None
    for _op, arg, _pos in pickletools.genops(path.read_bytes()):
        if isinstance(arg, str):
            if prev == "_sklearn_version":
                versions.add(arg)
            prev = arg
    return versions


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "desconocido"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", help="Identificador de la versión (default: AAAA.MM.DD-<commit>)")
    ap.add_argument("--notes", default="", help="Notas libres (qué cambió, métricas, etc.)")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "release")
    ap.add_argument("--force", action="store_true", help="Publicar aunque las versiones no cuadren")
    args = ap.parse_args()

    commit = git_commit()
    version = args.version or f"{datetime.now():%Y.%m.%d}-{commit}"
    libs = {lib: installed_version(lib) for lib in STRICT_LIBS + SOFT_LIBS}

    problems, artifacts = [], {}
    for league, files in PROD_ARTIFACTS.items():
        for rel, desc in files.items():
            path = PROJECT_ROOT / rel
            if not path.exists():
                problems.append(f"falta {rel}")
                continue
            emb = embedded_sklearn_versions(path)
            if emb and emb != {libs["scikit-learn"]}:
                problems.append(f"{rel}: guardado con sklearn {sorted(emb)}, entorno actual {libs['scikit-learn']}")
            artifacts[rel] = {
                "league": league, "description": desc, "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                **({"sklearn_version": sorted(emb)[0]} if emb else {}),
            }

    if problems:
        print("PROBLEMAS:\n  " + "\n  ".join(problems))
        if not args.force or any(p.startswith("falta") for p in problems):
            print("Abortado (usa --force solo si entiendes las diferencias de versión).")
            return 1

    manifest = {
        "version": version,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "python": sys.version.split()[0],
        "libraries": libs,
        "notes": args.notes,
        "artifacts": artifacts,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tar_path = args.out_dir / f"models-{version}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(MANIFEST_PATH, arcname="models/MANIFEST.json")
        for rel in sorted(artifacts):
            tar.add(PROJECT_ROOT / rel, arcname=rel)
    digest = sha256(tar_path)
    Path(f"{tar_path}.sha256").write_text(f"{digest}  {tar_path.name}\n")

    print(f"Versión {version}: {len(artifacts)} artefactos")
    print(f"  {MANIFEST_PATH.relative_to(PROJECT_ROOT)}  (commitear)")
    print(f"  {tar_path.relative_to(PROJECT_ROOT)}  sha256={digest[:16]}…")
    print("Siguiente paso: copiar el .tar.gz y .sha256 a la Pi y correr scripts/install_models.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
