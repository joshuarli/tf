MODE ?= ar
CELLS ?= 1024,4096
PROMPTS ?= all
PAIRS ?= 1
CANDIDATE_BIN ?=

.PHONY: bench scorecard prompts-check

bench: | scratch
	$(PYTHON) bench/bench.py --model "$(MODEL)" --mode "$(MODE)" --cells "$(CELLS)" \
		--prompts "$(PROMPTS)" --pairs "$(PAIRS)" --bin "$(BIN)" \
		$(if $(CANDIDATE_BIN),--candidate-bin "$(CANDIDATE_BIN)")

scorecard:
	$(PYTHON) scorecard.py

prompts-check:
	$(PYTHON) bench/bench.py --check-prompts
