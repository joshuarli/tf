"""Check the built CLI and its discovery output without loading model weights."""

import argparse
import json
import re
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    binary = str(args.binary.resolve())

    capabilities = subprocess.run(
        [binary, "capabilities", "--json"], capture_output=True, text=True, check=True
    )
    if capabilities.stderr:
        raise SystemExit(capabilities.stderr)
    document = json.loads(capabilities.stdout)
    assert re.fullmatch(r"apple-m\d+", document["chip"]), document["chip"]
    assert document["backends"] == ["metal"], document["backends"]
    assert list(document["families"]) == ["inkling2_loop"], document["families"]
    assert [library["name"] for library in document["optional_libraries"]] == ["TensorFold grammar"]
    flags = document["serve"]["flags"]
    assert flags["--backend"]["values"] == ["auto", "mlx"]
    assert not {"--vision-pdf", "--voices", "--record", "--silence-floor-dbfs"} & flags.keys()
    assert document["profiles"]["registered_switches"] == []

    help_text = subprocess.check_output([binary, "--help"], text=True)
    assert not any(name in help_text for name in ("| web ", "| launch ", "{auto,mlx,cuda}"))
    for command in (["web"], ["launch"], ["serve", "dummy", "--backend", "cuda"], ["serve", "dummy", "--voices", "dummy"]):
        result = subprocess.run([binary, *command], capture_output=True, text=True)
        assert result.returncode == 2, (command, result)

    fixture = Path(__file__).resolve().parent
    missing_drafter = fixture / "missing-drafter"
    for backend in ([], ["--backend", "mlx"]):
        command = [binary, "serve", str(fixture), "--drafter", str(missing_drafter), *backend]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 1 and f"{missing_drafter} is neither a directory" in result.stderr, result
    print("Inkling-only runtime capabilities and CLI refusals verified")


if __name__ == "__main__":
    main()
