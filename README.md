# TensorFold (Inkling 2 Mini)

A native Zig/Metal inference host for `thinkingmachines/Inkling-2-Mini`
(`inkling2_loop`) on Apple Silicon. It serves text over an OpenAI-compatible
API, with Anthropic Messages and Responses routes. The pinned DFlash2 drafter
enables speculative decoding on the oQ4e checkpoint. This checkout keeps the
Inkling family only.

## Requirements

macOS on Apple Silicon with Xcode's Metal toolchain, and the exact Zig version
in `.zig-version` (0.17.1).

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
pinned checkpoint and `chat MODEL` runs an interactive session. Run
`serve --help` for the full flag list. Checkpoint pins, the drafter setup, and
the exact fetch and qualification commands are in the
[campaign runbook](campaign/README.md).

## Checks

```sh
zig build test
zig build lint
```

## Docs

- [Campaign runbook](campaign/README.md)
- [Inkling 2 Mini graph, weights and checks](docs/recipes/inkling-2-mini.md)
- [Roadmap and current status](docs/roadmap.md)
