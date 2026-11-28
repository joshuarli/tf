# Third-party notices

TensorFold serves Inkling 2 Mini and its compatible DFlash2 drafter. Model
weights are fetched separately and retain the licenses recorded in
[campaign/sources.lock.json](campaign/sources.lock.json).

The Inkling Metal kernels follow the model graph in llama.cpp at `40b7a546`.
The DFlash2 code in `zig/src/families/qwen27/dflash/` implements the architecture
of [z-lab/dflash](https://github.com/z-lab/dflash), MIT License, Copyright © 2026 Z Lab.

The shared Metal kernels repeat arithmetic from [MLX](https://github.com/ml-explore/mlx)
and [mlx-lm](https://github.com/ml-explore/mlx-lm), MIT License, Copyright © 2023
Apple Inc. The shared DeltaNet code follows mlx-lm's Qwen and gated-delta math.
The [MIT terms](LICENSES/MIT.txt) accompany the distribution.

Shared EXL3 readers and Metal kernels implement the ExLlamaV3 format and
codebooks under the MIT attribution to Turboderp, Copyright © 2025 Turboderp.
EXLR8 packing, manifests and error tables follow kindlingai's
[EXLR8 v2 format](https://huggingface.co/kindlingai/glm-5.3-exlr8-k2-k3-k4),
licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Structured output: libtfgrammar

`lib/libtfgrammar` in the release archives is `zig/src/grammar/tf_grammar.cc` compiled with the C++ sources of
[xgrammar](https://github.com/mlc-ai/xgrammar) v0.2.8, Apache License 2.0, Copyright (c) 2024 by XGrammar Contributors
(its `NOTICE`: "XGrammar Copyright (c) 2024 by XGrammar Contributors"), and the headers it bundles:
[dlpack](https://github.com/dmlc/dlpack), Apache License 2.0, and [picojson](https://github.com/kazuho/picojson),
BSD 2-Clause License, Copyright 2009-2010 Cybozu Labs, Inc. and 2011-2014 Kazuho Oku. Nothing of theirs is in this
repository; the build reads a checkout given with `-Dxgrammar=DIR`, and each archive carries xgrammar's and dlpack's
license and xgrammar's notice in `LICENSES/`. picojson's license:

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
## Cortheon

`--cortheon` (`zig/src/server/cortheon/`) adapts [Cortheon](https://github.com/ashhart/Cortheon)'s task-classification word lists,
its stage sequences and their purposes, its rules for when a task needs outside sources, and its instruction-filter patterns,
rewritten in Zig. MIT License, Copyright (c) 2026 Cortheon contributors; the license text is below.
## Image patch preparation

`zig/src/core/picture/patches.zig` implements the image budgets and geometry described by the
[Qwen2-VL model card](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct),
[Qwen2.5-VL model card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and
[LFM2-VL model card](https://huggingface.co/LiquidAI/LFM2-VL-450M).
Its discrete sizing, patch ordering, normalization and cache identities are pinned by TensorFold's own tests and
black-box processing outputs. The implementation was rewritten from those behavior sources; the recorded comparison
data in `patches_test.zig` retains its provenance above.
## Pictures in the native engine

`zig/src/core/picture/` reads PNG, JPEG and WebP pictures to the RGB pixels Pillow loads them as (Pillow 12.3 for
TensorFold 0.6.6's PNG and JPEG, Pillow 13.0.0 for WebP), and the families' processors resize them. No libjpeg-turbo,
libwebp, Pillow or PyTorch code is included.

- JPEG pictures decode in libjpeg-turbo 3.1.4.1's TurboJPEG library (`libturbojpeg`), the release Pillow 12.3
  bundles, loaded at run time and called with Pillow's decoder settings. TensorFold neither includes nor ships it;
  libjpeg-turbo is under the IJG, BSD-3-Clause and zlib licenses.
- WebP pictures decode in libwebp 1.6.0's decoder library (`libwebpdecoder`), the release Pillow 13.0.0 bundles,
  loaded at run time. TensorFold neither includes nor ships it; libwebp is under the BSD-3-Clause license, Copyright
  (c) 2010, Google Inc.
- PNG pictures decode from the PNG specification on Zig's zlib inflater, and each layout becomes 8-bit samples as
  Pillow's PNG modes hold it. The bicubic resizes repeat, bit for bit, the fixed-point arithmetic of Pillow's
  `Image.resize` (MIT-CMU License, Copyright © 1997-2011 by Secret Labs AB, Copyright © 1995-2011 by Fredrik Lundh
  and contributors, Copyright © 2010 by Jeffrey 'Alex' Clark and contributors; the license is in
  `LICENSES/Pillow-MIT-CMU.txt`) and of PyTorch's antialiased uint8 bicubic (BSD-3-Clause, Copyright (c) 2016-
  Facebook, Inc. and the other holders listed in `LICENSES/PyTorch-BSD-3.txt`).
## DeepSeek-V4.1 shared checkpoint forms

The DeepSeek-V4.1 config and checkpoint planning combine @jayleaton’s chain (#727) and
@akol1’s #825 admission. The reference is DeepSeek AI’s MIT licensed inference at revision
2cba9e42aa026125f3ed06c6d98c1db82f7ca027, Copyright (c) 2023 DeepSeek.
EXL3 scanning reuses the common checkpoint scanner and retains its ExLlamaV3 attribution.

The shared Engram host code and token-map builder combine @jayleaton’s #668 and @akol1’s
#824, #825 and #826. Normalization, PCG64 and bucket metadata follow the pinned DeepSeek MIT reference
above. nfkd_data.zig is generated Unicode decomposition data from #824; it is kept verbatim.
## DeepSeek chat encoder output fixture

`zig/src/server/fixtures/deepseek_v41_encoder/cases.jsonl.gz` contains 328
request/output cases supplied from DeepSeek's encoder, under the MIT license,
Copyright (c) 2026 DeepSeek. The unmodified license is beside the fixture as
[`LICENSE`](zig/src/server/fixtures/deepseek_v41_encoder/LICENSE).
This is test data, not an encoder implementation. TensorFold's renderer was
written from these outputs and its existing code without consulting the encoder's source.

## Thinking-off checkpoint template fixtures

The fixtures in `zig/src/server/fixtures/thinking/` are unmodified release files, used only as host-test inputs:
- `glm53.jinja` and `glm53-tokenizer_config.json` come from
  [nvidia/GLM-5.3-Flash-NVFP4](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4) at revision `da920bb0b9f4`
  (NVIDIA's quantization of zai-org's GLM-5.3-Flash), under the MIT license its model card states. See
  [`LICENSES/MIT.txt`](LICENSES/MIT.txt).
- `lfm2.jinja` and `lfm2-tokenizer_config.json` come from
  [LiquidAI/LFM2.5-24B-A2B-MLX-4bit](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit) at revision
  `667408d494bde191c2cb9dd4f4549827816b9275`, under the LFM Open License v1.0. See
  [`LICENSES/LFM-Open-1.0.txt`](LICENSES/LFM-Open-1.0.txt).
- `qwen38.jinja` and `qwen38-tokenizer_config.json` come from
  [TensorFold/Qwen3.8-27B-MLX-4bit](https://huggingface.co/TensorFold/Qwen3.8-27B-MLX-4bit) at revision
  `70ae7fac63274ff2eac54152031433374cb80f2f` (an MLX conversion of
  [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), whose template it carries), under the Apache License 2.0.
  See [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt).


The pre-cleanup tree at `581ed5eba5f262f932e88fb38be1ce4796f67e80` retains
the complete upstream notice, including entries for retired components.
