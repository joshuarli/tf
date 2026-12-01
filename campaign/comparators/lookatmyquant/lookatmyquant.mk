LAMQ_MODEL ?= $(HOME)/models/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB@5e4fec653bd6
LAMQ_CELLS ?= 1024
LAMQ_PAIRS ?= 1
LAMQ_PROMPTS ?= all

.PHONY: lamq-tests lamq-setup lamq-smoke lamq-bench

lamq-tests:
	$(PYTHON) -B -m unittest discover -s comparators/lookatmyquant -p 'test_*.py'

lamq-setup: | scratch
	$(MAKE) fetch NAMES="lookatmyquant inkling-2-mini-lookatmyquant"
	$(PYTHON) comparators/lookatmyquant/setup.py
	$(PYTHON) comparators/lookatmyquant/setup.py --verify-install

lamq-smoke: | scratch
	$(PYTHON) comparators/run.py lookatmyquant --model-dir $(LAMQ_MODEL) \
		--cells 1024 --pairs 1 --prompts code-1024 --mode greedy

lamq-bench: | scratch
	$(PYTHON) comparators/run.py lookatmyquant --model-dir $(LAMQ_MODEL) \
		--cells '$(LAMQ_CELLS)' --pairs $(LAMQ_PAIRS) --prompts '$(LAMQ_PROMPTS)' --mode greedy
