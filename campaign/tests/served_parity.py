"""Compare pre-cleanup and candidate token IDs on pinned Inkling prompts over HTTP."""

import argparse
import sys
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "kernels" / "inkling-sv1-serve-runs"))

from run import KEY, ask, drafted, dev_prompts, harness, same


def capture(binary: Path, label: str) -> dict:
    model = harness.model_dir(KEY)
    drafter = harness.drafter_env(KEY)
    if not drafter:
        raise SystemExit("Fetch the pinned drafter with make -C campaign fetch NAMES=inkling-2-mini-dflash2")
    results = {}
    with harness.Server(binary, model, [], 0, harness.TMP / f"served-parity-{label}.log", drafter) as server:
        model_id, = server.models()
        for prompt in dev_prompts((1024,))[1024]:
            prompt_name = prompt["name"]
            content = (harness.REPO / prompt["path"]).read_text(encoding="utf-8")
            messages = [{"role": "user", "content": content}]
            plain = ask(server.base, model_id, messages, draft=False, max_tokens=32)
            speculative = ask(server.base, model_id, messages, draft=True, max_tokens=32)
            if plain["prompt_tokens"] != prompt["expected_prompt_tokens"]:
                raise SystemExit(f"{label} {prompt_name} rendered a different prompt length")
            if plain["completion_tokens"] != 32 or speculative["completion_tokens"] != 32:
                raise SystemExit(f"{label} {prompt_name} generated fewer than 32 tokens")
            if drafted(speculative) == 0 or not same(plain, speculative):
                raise SystemExit(f"{label} {prompt_name} failed speculative output parity")
            results[prompt_name] = plain
        health = harness.get_json(f"{server.base}/health")
        if health is None or health.get("backend") != "metal" or not health.get("device"):
            raise SystemExit(f"{label} /health did not identify its Metal device")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline, candidate = args.baseline.resolve(), args.candidate.resolve()
    if baseline == candidate:
        parser.error("baseline and candidate must be different binaries")
    for binary in (baseline, candidate):
        if not binary.is_file():
            parser.error(f"missing binary {binary}")
    before = capture(baseline, "baseline")
    after = capture(candidate, "candidate")
    if not before or before.keys() != after.keys():
        raise SystemExit("baseline and candidate prompt sets differ or are empty")
    for name, plain in before.items():
        if not same(plain, after[name]):
            raise SystemExit(f"{name} changed after the cleanup")
    print(f"{len(before)} pinned prompts matched token IDs, messages and finish reasons across both builds")


if __name__ == "__main__":
    main()
