# Resume the Inkling 2 Mini Metal campaign

Read [the current handoff](../docs/roadmap.md#status). Use an Apple Silicon Mac
with Xcode and its Metal toolchain, the Zig version in `.zig-version`,
Python 3.15, `uv`, and `jaq`. The pinned oMLX environment uses Python 3.13.
Set `OMLX_INTERPRETER` if that interpreter lives outside uv's default install
directory.

Campaign tools keep temporary files, environments, and the GPU lock in the
primary checkout's `.work/`. The checkout and `~/models/` are enough to
recreate the inputs. [Checkpoint and source pins](sources.lock.json)

## Prepare the selected revision

Run these commands from the repository root.

```sh
make -C campaign check-zig host
diff -u campaign/host.json .work/host.json
make -C campaign fetch NAMES="inkling-2-mini inkling-2-mini-tiny inkling-2-mini-oq4e-mtp inkling-2-mini-dflash2"
zig build native tf-inkling2-loop-run -Dcpu=apple_m1
make -C campaign check-runtime
```

Compare the CPU, GPU, OS, Xcode, Metal, and Zig fields in the host records.
Free disk and thermal state describe the day each record was collected. The
campaign caps context at 32,768 total tokens, including reply headroom. Every
full checkpoint load uses the shared GPU lock and the 28 GB watchdog.
[Host reference](host.json) · [GPU watchdog](heavy.py)

## Qualify the candidate

```sh
make -C campaign evidence-tests
make -C campaign bench-suite TIER=edit NAMES=inkling-host
make -C campaign bench-suite TIER=change NAMES=inkling-gpu
make -C campaign omlx-setup
make -C campaign omlx-oracle-capture
make -C campaign omlx-oracle-gate
```

The suite rejects skipped checkpoint tests. `omlx-oracle-capture` recreates
16 teacher-forced histories from the pinned oMLX build. The gate verifies
the oracle digest and candidate receipts, then checks top-1 agreement, KL
divergence, and finite logits. [Gate thresholds](parity/inkling2-mini/omlx_gate.json)

To reproduce the two checkpoint-dependent failures recorded in the handoff,
run each test in isolation from the repository root.

```sh
INKLING_LOAD_LIMIT_GB=26 TF_INKLING2_LOOP_DIR="$HOME/models/Inkling-2-Mini@ed40e7da625f" \
  python3.15 campaign/heavy.py -- zig build test-inkling2-loop-filtered -Dcpu=apple_m1 \
  '-Dinkling-filter=batched independent cache steps match decode'
INKLING_LOAD_LIMIT_GB=26 TF_INKLING2_LOOP_OQ4E_DIR="$HOME/models/Inkling-2-Mini-oQ4e-mtp@3eea042751cd" \
  python3.15 campaign/heavy.py -- zig build test-inkling2-loop-filtered -Dcpu=apple_m1 \
  '-Dinkling-filter=fused batch-step and verify kernels keep'
```

Use `make -C campaign bench-list` to find the served smoke, concurrency,
quality, and Pi workloads. Use `bench-dry` with the same selection to inspect
their commands. Use the 1K oQ4e Metal 4 timeline for the next Round 3 probe.

```sh
make -C campaign profile-prefill > .work/tmp/inkling-prefill.log 2>&1
python3.15 campaign/kernels/inkling_profile.py timeline --split --log .work/tmp/inkling-prefill.log
```

## Pair the cleanup with its baseline

```sh
make -C campaign build-baseline
make -C campaign check-served-parity
```

The baseline target builds the exact pre-cleanup revision `581ed5eba` in a
detached worktree. The parity check compares three pinned prompts on that
binary and the candidate with DFlash2 enabled and disabled.

On a quiet M5 Max, check `perf-gate-ready`, run paired trials, and check
`perf-gate-ready -1` afterward.

```sh
make -C campaign bench PAIRS=5 \
  BIN="$PWD/.work/wt/inkling-pre-cleanup/zig-out/native/bin/tensorfold-native" \
  CANDIDATE_BIN="$PWD/zig-out/native/bin/tensorfold-native"
make -C campaign scorecard
```

The bench alternates binary order and records prompt lengths, generated
tokens, host conditions, and cache validity. Use matched valid pairs from
the same protocol. Repeat with `MODE=drafter` to pair DFlash2 on oQ4e. The
historical fully qualified frontier is `75c17da23`.
[Historical baseline](baseline.md)

An interrupted bench keeps the trials already recorded. Start a fresh run to
collect a new set of pairs.

## Run a comparator

- Run `make -C campaign omlx-setup omlx-smoke` for oMLX.
- Run `make -C campaign lamq-setup lamq-smoke` for the pinned LookAtMyQuant MLX runtime on the
  3.9+5.6 GB hot/cold split derivative. It is an external runtime; TensorFold does not serve that
  format. [LookAtMyQuant comparator](comparators/lookatmyquant/README.md)
- Run `make -C campaign nanoattention-setup nanoattention-plan` to prepare
  the original-checkpoint comparison. Run `nanoattention-bench` on a quiet
  host. For fidelity, first run `nanoattention-oracle-capture` to recreate
  the original checkpoint's CPU float32 logits, then run `nanoattention-fidelity`.
  [Nanoattention protocol](comparators/nanoattention/README.md)
- Run `make -C campaign splash-setup` before `splash-bench` or `splash-curve`.

For an earlier experiment's exact scripts and raw receipts, check out its
revision or the pre-cleanup tree at `581ed5eba`. The
`archive/hillclimb-scratch` branch holds the probes and logs recovered from
the original scratch directory.
