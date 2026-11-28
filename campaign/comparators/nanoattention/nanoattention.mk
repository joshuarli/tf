NANO_PROMPTS ?= code-512,code-1024
NANO_STEPS ?= 512
NANO_PAIRS ?= 3
NANO_VARIANT ?= optimized
NANO_NATIVE := $(WORK)/build/nanoattention-native/bin/native-compare

.PHONY: nanoattention-prepare nanoattention-setup nanoattention-smoke nanoattention-bench nanoattention-plan nanoattention-tests

nanoattention-tests:
	$(PYTHON) -B -m unittest discover -s comparators/nanoattention -p 'test_*.py'

nanoattention-prepare: | scratch
	$(MAKE) fetch NAMES=nanoattention
	$(PYTHON) comparators/nanoattention/setup.py --prepare-only

nanoattention-setup: check-zig
	$(MAKE) fetch NAMES="nanoattention inkling-2-mini"
	$(PYTHON) comparators/nanoattention/setup.py
	$(PYTHON) comparators/mlx-vlm/build_native.py --output $(NANO_NATIVE)

nanoattention-smoke: | scratch
	$(PYTHON) comparators/nanoattention/inkling.py \
		--prompts code-512 --steps 16 --pairs 1 --variant $(NANO_VARIANT)

nanoattention-bench: | scratch
	$(PYTHON) comparators/nanoattention/inkling.py \
		--prompts $(NANO_PROMPTS) --steps $(NANO_STEPS) --pairs $(NANO_PAIRS) --variant $(NANO_VARIANT)

nanoattention-plan: | scratch
	$(PYTHON) comparators/nanoattention/inkling.py --plan \
		--prompts $(NANO_PROMPTS) --steps $(NANO_STEPS) --pairs $(NANO_PAIRS) --variant $(NANO_VARIANT)

NANO_ORACLE := $(WORK)/parity/inkling2-mini/ref
NANO_HISTORIES := parity/inkling2-mini/histories.json

.PHONY: nanoattention-oracle-capture nanoattention-fidelity

nanoattention-oracle-capture: | scratch
	mkdir -p "$(NANO_ORACLE)"
	$(HEAVY) $(OMLX_ORACLE_PYTHON) ref/inkling2_loop_ref.py \
		--model "$(HOME)/models/Inkling-2-Mini@ed40e7da625f" --histories "$(NANO_HISTORIES)" \
		--out-dir "$(NANO_ORACLE)" --expert-cache-gib 10
	$(OMLX_ORACLE_PYTHON) parity/inkling2-mini/oracle.py --histories "$(NANO_HISTORIES)" --dir "$(NANO_ORACLE)"

nanoattention-fidelity: | scratch
	$(OMLX_ORACLE_PYTHON) parity/inkling2-mini/oracle.py --histories "$(NANO_HISTORIES)" --dir "$(NANO_ORACLE)"
	$(OMLX_ORACLE_PYTHON) comparators/nanoattention/shootout.py fidelity
