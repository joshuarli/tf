PI_MODEL ?= inkling-2-mini
PI_ONLY ?=
PI_BIN ?=
QUALIFY_RESULT ?=
QUALIFY_BASELINE ?=

.PHONY: pi-harness-inkling2-mini pi-harness-inkling2-mini-oq4e pi-qualify

pi-harness-inkling2-mini:
	PI_BIN='$(PI_BIN)' $(PYTHON) pi/run.py --model inkling2-mini \
		--bin '$(BIN)' --pi-model $(PI_MODEL) $(if $(PI_ONLY),--only '$(PI_ONLY)',)

pi-harness-inkling2-mini-oq4e:
	PI_BIN='$(PI_BIN)' $(PYTHON) pi/run.py --model inkling2-mini-oq4e \
		--bin '$(BIN)' --pi-model $(PI_MODEL) $(if $(PI_ONLY),--only '$(PI_ONLY)',)

pi-qualify:
	@test -n '$(QUALIFY_RESULT)' || { \
		echo "pi-qualify needs QUALIFY_RESULT=<pi result.json> (QUALIFY_BASELINE=<frozen result.json> for loss)" >&2; \
		exit 2; }
	$(PYTHON) pi/qualify.py \
		--result '$(QUALIFY_RESULT)' $(if $(QUALIFY_BASELINE),--baseline '$(QUALIFY_BASELINE)',)
