"""Prepare the pinned LookAtMyQuant MLX runtime for the Inkling 2 Mini comparator.

Verifies `campaign/sources.lock.json` and the fetched archive, syncs `.work/venv-lamq` from the
comparator's `uv.lock`, and checks that `lamq` imports the pinned source revision.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

SOURCE_REVISION = "2021877957890c2e7059b8a524a8b3b3d74d0821"
SOURCE_SHA256 = "ae0e586e00d547e7ed91e199e171a5c9addc68b8edb6f73dd9bd32db38070988"
MODEL_REVISION = "5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45"
MODEL_KEY = "inkling-2-mini-lookatmyquant"
MODEL_ENTRIES = 90
MODEL_DIR = Path.home() / "models" / f"Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB@{MODEL_REVISION[:12]}"

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parents[1]
COMMON = Path(subprocess.check_output(
    ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=CAMPAIGN, text=True).strip()).parent
WORK = COMMON / ".work"
VENV = WORK / "venv-lamq"
SOURCE = WORK / "src" / f"lookatmyquant@{SOURCE_REVISION[:12]}"
ARCHIVE = SOURCE / f"lookatmyquant-{SOURCE_REVISION}.tar.gz"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_lock() -> tuple[dict, list[dict]]:
    entries = json.loads((CAMPAIGN / "sources.lock.json").read_text())["inputs"]
    sources = [e for e in entries if e.get("model") == "lookatmyquant"]
    if len(sources) != 1 or sources[0]["version"] != SOURCE_REVISION or sources[0]["sha256"] != SOURCE_SHA256:
        raise SystemExit("lookatmyquant source revision or hash does not match the pinned runtime")
    models = [e for e in entries if e.get("model") == MODEL_KEY]
    if len(models) != MODEL_ENTRIES or any(e["version"] != MODEL_REVISION for e in models):
        raise SystemExit(f"{MODEL_KEY} lock does not match the pinned revision")
    return sources[0], models


def verify_archive(entry: dict) -> None:
    if not ARCHIVE.is_file() or ARCHIVE.stat().st_size != entry["size"] or digest(ARCHIVE) != SOURCE_SHA256:
        raise SystemExit(f"{ARCHIVE} failed size or SHA-256 verification")


def sync() -> None:
    subprocess.run(["uv", "venv", str(VENV), "--python", "3.13", "--allow-existing"], check=True)
    environment = dict(os.environ, UV_PROJECT_ENVIRONMENT=str(VENV), UV_PYTHON_DOWNLOADS="never")
    subprocess.run(["uv", "sync", "--locked", "--require-build-hashes", "--project", str(HERE)],
                   env=environment, check=True, cwd=HERE)


def verify_install() -> None:
    out = subprocess.check_output([str(VENV / "bin" / "python"), "-c", (
        "import json, mlx.core, runtime_mlx, runtime_mlx.inkling.split;"
        "print(json.dumps({'mlx': mlx.core.__version__ if hasattr(mlx.core, '__version__') else 'unknown',"
        "'runtime': str(runtime_mlx.__file__)}))")], text=True)
    print(out.strip())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-lock", action="store_true")
    parser.add_argument("--verify-install", action="store_true")
    args = parser.parse_args()
    source, models = validate_lock()
    if args.validate_lock:
        print(json.dumps({"source_revision": SOURCE_REVISION, "model_entries": len(models)}))
        return 0
    if args.verify_install:
        verify_install()
        return 0
    verify_archive(source)
    if not MODEL_DIR.is_dir():
        raise SystemExit(f"{MODEL_DIR} is missing; run `make -C campaign fetch NAMES={MODEL_KEY}`")
    sync()
    verify_install()
    print(json.dumps({"archive": str(ARCHIVE), "source_revision": source["version"],
                      "model_dir": str(MODEL_DIR), "model_files": len(models)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
