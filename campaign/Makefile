.DEFAULT_GOAL := bench-list
UV ?= uv
PYTHON ?= python3.15
NAMES ?=
MODEL ?= inkling2-mini-oq4e
BIN ?= $(abspath ../zig-out/native/bin/tensorfold-native)
BASELINE_REV := 581ed5eba5f262f932e88fb38be1ce4796f67e80
MAIN_ROOT := $(abspath $(shell git rev-parse --path-format=absolute --git-common-dir)/..)
WORK := $(MAIN_ROOT)/.work
BASELINE_WT := $(WORK)/wt/inkling-pre-cleanup
HEAVY_PY := $(CURDIR)/heavy.py
HEAVY := $(PYTHON) $(HEAVY_PY) --
export TMPDIR := $(WORK)/tmp
export UV_CACHE_DIR := $(WORK)/uv-cache
export HF_HOME := $(WORK)/hf-home
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: scratch fetch host check-zig build-baseline quality pi-harness

scratch:
	mkdir -p "$(TMPDIR)"

fetch: | scratch
	UV_PROJECT_ENVIRONMENT="$(WORK)/venv-campaign" $(UV) run --locked --project . --python "$(PYTHON)" python fetch.py $(if $(NAMES),--only $(NAMES),)

host: | scratch
	$(PYTHON) host.py --output "$(WORK)/host.json"

check-zig:
	@required=$$(cat ../.zig-version) && actual=$$(zig version) && \
	  { test "$$actual" = "$$required" || { echo "zig $$actual does not match $$required" >&2; exit 1; }; }

$(BASELINE_WT): | scratch
	git worktree add --detach "$@" $(BASELINE_REV)

build-baseline: check-zig | $(BASELINE_WT)
	@test "$$(git -C "$(BASELINE_WT)" rev-parse HEAD)" = "$(BASELINE_REV)"
	@test -z "$$(git -C "$(BASELINE_WT)" status --porcelain --untracked-files=all)"
	cd "$(BASELINE_WT)" && zig build native -Dcpu=apple_m1
	shasum -a 256 "$(BASELINE_WT)/zig-out/native/bin/tensorfold-native"

quality: quality-$(MODEL)

pi-harness: pi-harness-$(MODEL)

include $(sort $(wildcard */*.mk */*/*.mk))

.PHONY: check-runtime

check-runtime:
	$(PYTHON) tests/check_runtime.py "$(BIN)"

.PHONY: check-served-parity profile-prefill

check-served-parity: build-baseline | scratch
	$(PYTHON) tests/served_parity.py "$(BASELINE_WT)/zig-out/native/bin/tensorfold-native" "$(BIN)"

profile-prefill: | scratch
	cd .. && zig build tf-inkling2-loop-run -Dcpu=apple_m1
	INKLING_LOAD_LIMIT_GB=26 TF_METAL4_TIMELINE=2 TF_INKLING_PREFILL_PROFILE_BASE=0 \
		$(HEAVY) ../zig-out/bin/tf-inkling2-loop-run \
		"$(HOME)/models/Inkling-2-Mini-oQ4e-mtp@3eea042751cd" prompts/inkling/code-1024.json profile-prefill 512
