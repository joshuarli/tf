# LookAtMyQuant 3.9+5.6 GB split

This comparator lives on branch `exp/lamq-inkling-8gb` only; `main` stays at the pre-experiment tree.
It is an 8 GB M1 Air experiment: how small a usable Inkling 2 Mini can run here.

[`shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB)
at revision [`5e4fec653bd6`](https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB/tree/5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45)
is a 9.46 GB derivative of `thinkingmachines/Inkling-2-Mini`: trellis/NVFP4 weights plus a `inkling2-split-v2`
hot/cold expert split. 1,059 experts (3.9 GB with attention and head) stay resident, 2,013 experts (5.37 GB) are
page-aligned records in `layer_XX_cold.bin` and are read through a byte LRU, the token embedding is an mmap
int8 table, and layer 18 carries a 229 MB Product-Key Memory plus oblique-tree memory tap.

It is **not** a TensorFold checkpoint. TensorFold's native `inkling2_loop` graph reads the original ModelOpt
NVFP4/MXFP8 checkpoint and the oQ4e build; nothing in `zig/` decodes trellis codes or a split store. This
directory serves the derivative through the publisher's own MLX runtime, pinned here as an external comparator.

## Prepare and run

```sh
make -C campaign lamq-setup     # fetch 90 model files + the runtime archive, verify hashes, sync .work/venv-lamq
make -C campaign lamq-smoke     # one 1,024-token prompt through comparators/run.py
make -C campaign lamq-bench LAMQ_CELLS=1024,4096 LAMQ_PAIRS=3
```

The model lands in `~/models/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB@5e4fec653bd6` (9,464,361,624 bytes). Every
file and the runtime archive are pinned with SHA-256 in `campaign/sources.lock.json`; `campaign/comparators/lookatmyquant/uv.lock`
pins the Python environment. `LAMQ_SPLIT_CACHE_MB` (default 256) and `LAMQ_SPLIT_ROUTER_MODE` (`auto`, `he`,
`effort0`) are recorded in each trial. Serving uses the checkpoint's own chat template with `--reasoning-effort high`,
which is the same `Thinking effort level: 0.9` header TensorFold writes by default.

`comparators/run.py` drives the OpenAI-compatible server under `campaign/heavy.py`'s GPU lock and 28 GB watchdog.
Its stdout is the same trial schema as the bench, so the results land in `campaign/runs/<date>/` and are not
comparable to the scorecard unless the host passes the usual gates.

## The pinned runtime serves serial only

`lamq serve` creates a batched scheduler by default. On this revision that path calls `moe.router_w_f16` in
`runtime_mlx/inkling/batch.py:1471`, and `SplitPackedMoE` never defines it, so a split model crashes during the
warmup prefill (`AttributeError: 'SplitPackedMoE' object has no attribute 'router_w_f16'`). The comparator passes
`--max-batch 1`, which keeps the supported serial path. `lamq generate` never used the batched path and works as
shipped. The defect belongs to the pinned upstream revision and is not patched locally.

## Status on 2026-11-30

The host used for this first run does **not** match `campaign/host.json`. That record describes an Apple M5 Max
(40 GPU cores, 51.5 GB, 40.2 GB Metal working set); this machine is `MacBookAir10,1`, an Apple M1 with 7 GPU
cores, 8.59 GB of RAM and a 4 GB maximum Metal buffer (`python3.15 campaign/host.py --output .work/host.json`
reproduces it). Treat every number below as an unqualified diagnostic, not a campaign measurement.

What was verified:

| Check | Result |
| --- | --- |
| `campaign/fetch.py` | all 90 model files and the runtime archive verify against the lock |
| `make lamq-setup` | venv syncs locked, `runtime_mlx.inkling.split` imports, MLX 0.32.5 on the M1 GPU |
| `lamq info` | `inkling2-packed`, 24 layers, 128 experts, 3 loop passes, 8.85 GB packed text |
| serial `generate` | clean under `heavy.py`: 256 tokens in 90.1 s (2.84 tok/s), host pressure worst 2 |
| HTTP `/v1/chat/completions` | load 5.0 s, warmup 12.5 s, 21-token prompt TTFT 3.3 s, 16 tokens at 2.3 tok/s, peak 4.28 GB |
| split telemetry | 158 MB cold reads per output token; 44% kept-expert, 24% LRU-hit, 31% disk misses |

The host is the binding constraint, not the model. Roughly half of the load attempts ended in `heavy.py`'s
level-4 memory-pressure stop while Metal wired the 3.9 GB resident set; runs quoted above reached heavy's `done`
receipt. `gpu-gate-ready` also reports the host as contended (Helium, ghostty and WindowServer hold 50%+ of GPU
time), so no quiet-host pair is possible here. The publisher's own M5 Max table reports 75 tok/s serial for this
build, and 8.5-11 tok/s on an 11.46 GB iPhone Air; neither was reproduced.

The cold-miss share is also far above the published 3.17%: the trained high-effort routers are active (the router
weights equal `steering.safetensors`, not `routers_effort0.safetensors`), but a 256-token run still missed to disk
on 31% of MoE calls, which is where the throughput goes. Whether that is the prompt mix, the 256 MB LRU or this
host's I/O is unresolved; it needs a quiet host and a longer decode to separate.

## A native port, if one is ever wanted

Decoding this format in `zig/` would require, at minimum: the seven trellis code formats (`ht1`-`3`, `rtr1`-`4`)
and NVFP4 passthrough with their sign/rotation conventions, a page-aligned cold-store reader with an LRU and a
router that keeps hot-expert residency, the mmap int8 embedding with per-row scales, and the layer-18 PKM plus
Empirical-Bayes tree taps. That is a new family, not a quant variant of the existing one, and it duplicates a
runtime whose whole value is the split policy already trained into the checkpoint. Keep it external until a
target device class (8 GB Apple Silicon) needs TensorFold's kernels specifically.
