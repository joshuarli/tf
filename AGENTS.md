# AGENTS.md

Inkling-only TensorFold: a Zig/Metal inference host for Inkling 2 Mini on Apple
Silicon, plus the campaign that qualifies its kernels.

Build and check: `zig build native`, `zig build test`, `zig build lint`.
Campaign setup and qualification: `campaign/README.md`.

Invariants:

- Zig must match `.zig-version` exactly; the build fails on a mismatch.
- Inference targets macOS Metal only; other targets fail at build time.
- Full model loads and timed runs go through `campaign/heavy.py` (GPU lock and 28 GB cap).
- Downloaded inputs are pinned in `campaign/sources.lock.json`; scratch stays in `.work/`.
- Start resumed work from `docs/roadmap.md#status`.

Topics:

- End-user install and run: `README.md`
- Serving, checkpoint pins and qualification commands: `campaign/README.md`
- Model graph, quantization and family checks: `docs/recipes/inkling-2-mini.md`
- Plan, decisions and pause state: `docs/roadmap.md`
