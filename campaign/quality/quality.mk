SET ?= dev
QUALIFY_RESULT ?=
QUALIFY_BASELINE ?=

.PHONY: quality-inkling2-mini quality-inkling2-mini-oq4e quality-cases-check quality-qualify

quality-inkling2-mini: quality-grammar
	$(PYTHON) quality/run.py \
		--model inkling2-mini --set $(SET) --bin '$(BIN)'

quality-inkling2-mini-oq4e: quality-grammar
	$(PYTHON) quality/run.py \
		--model inkling2-mini-oq4e --set $(SET) --bin '$(BIN)'

quality-qualify:
	@test -n '$(QUALIFY_RESULT)' -a -n '$(QUALIFY_BASELINE)' || { \
		echo "quality-qualify needs QUALIFY_RESULT=<run result.json> QUALIFY_BASELINE=<frozen baseline result.json>" >&2; \
		exit 2; }
	$(PYTHON) quality/qualify.py \
		--result '$(QUALIFY_RESULT)' --baseline '$(QUALIFY_BASELINE)'

quality-cases-check:
	$(PYTHON) quality/build_cases.py --check
	$(PYTHON) quality/manifest.py --check
