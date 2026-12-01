"""LookAtMyQuant (lamq) MLX serving the 3.9+5.6 GB Inkling 2 Mini hot/cold split.

The runtime is pinned to `lookatmyquant` 20218779 from `campaign/sources.lock.json` and installed into
`.work/venv-lamq` by `comparators/lookatmyquant/setup.py`. The split keeps 3.9 GB resident and reads cold
experts from `layer_XX_cold.bin` through a 256 MB LRU, so decode speed depends on the local NVMe, not only
on the GPU. `LAMQ_SPLIT_CACHE_MB` and `LAMQ_SPLIT_ROUTER_MODE` record those settings in the trial.

Serving uses lamq's own chat template with `--reasoning-effort high`, which the checkpoint's template maps
to the same 0.9 header TensorFold writes by default. Prompt-prefix caching is off to match a cold request.
"""

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import harness

WORK = harness.WORK
HEAVY = harness.HEAVY
VENV = WORK / "venv-lamq"
LAMQ = VENV / "bin" / "lamq"
SOURCE_REVISION = "2021877957890c2e7059b8a524a8b3b3d74d0821"
CACHE_MB = os.environ.get("LAMQ_SPLIT_CACHE_MB", "256")
ROUTER_MODE = os.environ.get("LAMQ_SPLIT_ROUTER_MODE", "auto")


def argv(model_dir: Path, port: int, cache_gib: int, max_output: int) -> list[str]:
    if not LAMQ.is_file():
        raise SystemExit(f"{LAMQ} is missing; run `make -C campaign lamq-setup`")
    return ["python3", str(HEAVY), "--", str(LAMQ), "serve", str(model_dir),
            "--host", "127.0.0.1", "--port", str(port),
            "--context", "32768", "--max-tokens", str(max_output),
            "--temp", "0", "--reasoning-effort", "high", "--no-prefix-cache",
            "--max-batch", "1"]


def env(model_dir: Path, cache_gib: int) -> dict:
    return {"TMPDIR": str(WORK / "tmp"), "HF_HUB_OFFLINE": "1",
            "LAMQ_SPLIT_CACHE_MB": CACHE_MB, "LAMQ_SPLIT_ROUTER_MODE": ROUTER_MODE}


def wait_ready(base: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.25)
    raise TimeoutError("lamq did not report ready before the startup timeout")


def model_id(base: str) -> str:
    with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as response:
        return json.loads(response.read())["data"][0]["id"]


def metadata(model_dir: Path) -> dict:
    split = model_dir / "split.json"
    if not split.is_file():
        raise SystemExit(f"{split} is missing; this comparator serves inkling2-split models only")
    manifest = json.loads(split.read_text())
    weights = []
    for name in ("split.json", "steering.safetensors", "embed_int8.bin", "head_packed.safetensors",
                 "l18_memory_flash.bin", "l18_memory_ram.safetensors", "routers_effort0.safetensors"):
        path = model_dir / name
        if path.is_file():
            weights.append({"name": name, "size": path.stat().st_size, "sha256": _sha256(path)})
    cold = sorted(model_dir.glob("layer_*_cold.bin"))
    packed = sorted(model_dir.glob("layer_*_packed.safetensors"))
    weights.append({"name": "layer_*_cold.bin", "count": len(cold),
                    "size": sum(p.stat().st_size for p in cold)})
    weights.append({"name": "layer_*_packed.safetensors", "count": len(packed),
                    "size": sum(p.stat().st_size for p in packed)})
    return {"model_key": model_dir.name, "model_dir": str(model_dir),
            "binary": {"role": "comparator", "path": str(LAMQ),
                       "version": f"lookatmyquant 20218779 (MLX, {_installed('lookatmyquant')}, mlx {_installed('mlx')})"},
            "hashes": {"revision": model_dir.name.rsplit("@", 1)[-1], "weights": weights,
                       "format": manifest.get("format", manifest.get("schema")),
                       "split_cache_mb": CACHE_MB, "router_mode": ROUTER_MODE,
                       "reasoning_effort": "high (0.9)"},
            "omitted": {"prompt_cache_gib": "lamq serves without a prompt-prefix cache in this comparator",
                        "kv_format": "lamq's MLX KV cache, not TensorFold's f16 path"},
            "footprint": None}


def _installed(dist: str) -> str:
    for meta in (VENV / "lib").glob("python3.13/site-packages/*.dist-info"):
        if meta.name.lower().startswith(dist.replace("-", "_").lower() + "-"):
            return meta.name.removesuffix(".dist-info").rsplit("-", 1)[-1]
    return "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def footprint(base: str, process) -> dict:
    return None


def stop(process) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), 15)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=30)
    except Exception:  # noqa: BLE001 - heavy.py escalates its own group
        pass
