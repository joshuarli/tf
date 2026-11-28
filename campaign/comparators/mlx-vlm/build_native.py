"""Build the current TF raw-token comparator using the Inkling build target."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]
SOURCE = REPO / "zig/src/families/inkling2_loop/compare_run.zig"
SOURCE_PATHS = ["zig", "build.zig", "build.zig.zon", "campaign/comparators/mlx-vlm"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity():
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "--", *SOURCE_PATHS], cwd=REPO, text=True,
    ).splitlines()
    if untracked:
        raise RuntimeError("Untracked files in native source paths must be added to git before building: " + ", ".join(untracked))
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
    diff = subprocess.check_output(["git", "diff", "HEAD", "--", *SOURCE_PATHS], cwd=REPO)
    return {
        "source_revision": revision,
        "source_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "native_runner_sha256": sha256(SOURCE),
    }


def write_receipt(path, receipt):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "build/bin/native-compare")
    args = parser.parse_args()
    # Resolve a caller-supplied relative output before subprocesses switch to REPO.
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    identity = source_identity()
    zig_version = subprocess.check_output(["zig", "version"], cwd=REPO, text=True).strip()
    if output.parent.name != "bin" or output.name != "native-compare":
        parser.error("--output must end in bin/native-compare")
    command = ["zig", "build", "tf-inkling2-compare", "-Dcpu=apple_m1", "--prefix", str(output.parents[1])]
    subprocess.run(command, cwd=REPO, check=True)
    if source_identity() != identity:
        raise RuntimeError("TF source changed during the build; rerun to produce a trustworthy receipt")
    receipt = {
        "schema_version": 1,
        "type": "tf_inkling_native_build",
        "binary_path": str(output),
        "binary_sha256": sha256(output),
        **identity,
        "source_diff_paths": SOURCE_PATHS,
        "zig_version": zig_version,
        "build_command": command,
    }
    path = Path(str(output) + ".json")
    write_receipt(path, receipt)
    print(f"Built {output}; source and binary receipt: {path}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            print(exc.stdout, file=sys.stderr, end="")
        if exc.stderr:
            print(exc.stderr, file=sys.stderr, end="")
        raise SystemExit(exc.returncode) from exc
