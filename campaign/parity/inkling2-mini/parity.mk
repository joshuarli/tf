PYTHON ?= python3.15
# The fragment's own directory, independent of how many fragments the campaign Makefile included before it.
# `$(lastword $(MAKEFILE_LIST))` is this fragment while it is being read, so this is its own path.
CAMPAIGN_DIR ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST)))../..)
PARITY_DIR ?= $(CAMPAIGN_DIR)/parity/inkling2-mini/
TREE ?= $(abspath $(CAMPAIGN_DIR)/..)
MAIN_ROOT ?= $(abspath $(shell git rev-parse --path-format=absolute --git-common-dir)/..)
WORK ?= $(MAIN_ROOT)/.work
HEAVY_PY ?= $(firstword $(wildcard $(CAMPAIGN_DIR)/heavy.py $(MAIN_ROOT)/campaign/heavy.py))
PROVENANCE ?= $(PARITY_DIR)provenance.py
# The runner path under test: `logits` runs one position at a time (the decode kernels); `prefill` runs the
# chunked prefill kernels with PREFILL_CHUNK rows a chunk. The mode is part of the receipt's policy string,
# so a bin from one path is never reused as the other's.
RUNNER_MODE ?= logits
PREFILL_CHUNK ?= 128
RUNNER_ARGS = $(if $(filter prefill,$(RUNNER_MODE)),prefill $(PREFILL_CHUNK),logits)
ARITHMETIC_POLICY ?= f32-activations$(if $(filter prefill,$(RUNNER_MODE)),+prefill-$(PREFILL_CHUNK))
INKLING_PARITY_HISTORIES ?= $(PARITY_DIR)histories.json
WEIGHTS_ROOT ?= $(HOME)/models
INKLING_DIR ?= $(WEIGHTS_ROOT)/Inkling-2-Mini@ed40e7da625f
# Lane-scoped by default so concurrent lanes never share candidate bins.
LANE ?= $(shell git rev-parse --abbrev-ref HEAD 2>/dev/null || echo local)
METAL_LOGITS ?= $(WORK)/parity/inkling2-mini/metal-$(subst /,_,$(LANE))$(if $(filter prefill,$(RUNNER_MODE)),-prefill-$(PREFILL_CHUNK))
RUNNER ?= $(TREE)/zig-out/bin/tf-inkling2-loop-run
VOCAB ?= 200058

.PHONY: metal-logits clean-parity

# The same histories through the Metal runner, one model load a time inside the campaign's memory ceiling.
# Each candidate bin is keyed by a receipt to the runner binary, the model, the token history and the
# arithmetic policy; a bin whose receipt names different inputs is regenerated, never reused.
metal-logits: $(INKLING_PARITY_HISTORIES)
	@test -x $(RUNNER) || \
		{ echo "missing $(RUNNER); run zig build tf-inkling2-loop-run -Dcpu=apple_m1" >&2; exit 2; }
	@test -n "$(HEAVY_PY)" || { echo "missing campaign/heavy.py: every model load runs inside its ceiling" >&2; exit 2; }
	@mkdir -p $(METAL_LOGITS)
	@set -e; for name in $$(jaq -r '.[].name' $(INKLING_PARITY_HISTORIES)); do \
		jaq --arg n "$$name" '.[] | select(.name == $$n) | .token_ids' $(INKLING_PARITY_HISTORIES) > $(METAL_LOGITS)/$$name.tokens.json; \
		if $(PYTHON) $(PROVENANCE) check --output $(METAL_LOGITS)/$$name.bin --runner $(RUNNER) --model $(INKLING_DIR) \
			--tokens $(METAL_LOGITS)/$$name.tokens.json --policy $(ARITHMETIC_POLICY) --vocab $(VOCAB); then \
			continue; \
		fi; \
		$(PYTHON) $(HEAVY_PY) -- $(RUNNER) $(INKLING_DIR) $(METAL_LOGITS)/$$name.tokens.json $(RUNNER_ARGS) $(METAL_LOGITS)/$$name.bin; \
		$(PYTHON) $(PROVENANCE) write --output $(METAL_LOGITS)/$$name.bin --runner $(RUNNER) --model $(INKLING_DIR) \
			--tokens $(METAL_LOGITS)/$$name.tokens.json --policy $(ARITHMETIC_POLICY) --vocab $(VOCAB); \
	done

clean-parity:
	rm -rf $(WORK)/parity/inkling2-mini
