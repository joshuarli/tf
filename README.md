# TensorFold (Inkling 2 Mini)

A native Zig/Metal inference host for `thinkingmachines/Inkling-2-Mini`
(`inkling2_loop`) on Apple Silicon. It serves text over an OpenAI-compatible
API. The pinned DFlash2 drafter enables speculative decoding on the oQ4e
checkpoint. This checkout serves Inkling 2 Mini only.

## Requirements

macOS on Apple Silicon with Xcode's Metal toolchain, and the exact Zig version
in `.zig-version` (0.17.1). CI installs the owned Zig release pinned
in [the tools lock](.github/tools.lock.json).

## Install

```sh
zig build native
zig build tf-inkling2-loop-run
```

Binaries land in `zig-out/native/bin/`.

## Run

```sh
zig-out/native/bin/tensorfold-native --help
zig-out/native/bin/tensorfold-native serve MODEL --host 127.0.0.1 --port 8080
```

`MODEL` is a local checkpoint directory. `pull REPO[@REVISION]` downloads a
pinned checkpoint. Run `serve --help` for the full flag list. Checkpoint pins, the drafter setup, and
the exact fetch and qualification commands are in the
[campaign runbook](campaign/README.md).

## Checks

```sh
make test
make lint
```

`make test-ci` runs the host tests that build on any OS, and every pull request
runs it on Linux. `make test-host` adds the macOS scheduler tests; both run
without checkpoints. The hosted Xcode `ci` and `lint` jobs share a macOS runner
pool, so pull requests run them only on request: add the `macos-ci` label
(`gh pr edit <number> --add-label macos-ci`) or dispatch the workflows. Adding
the label starts the jobs; later pushes rerun them while it stays. Release
workflows can call the same jobs.

## Docs

- [Campaign runbook](campaign/README.md)
- [Inkling 2 Mini graph, weights and checks](docs/recipes/inkling-2-mini.md)
- [Roadmap and current status](docs/roadmap.md)
