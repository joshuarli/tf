.PHONY: evidence-tests

evidence-tests: | scratch
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py'
	$(PYTHON) -m unittest discover -s fx -p 'test_*.py'
	$(PYTHON) -m unittest discover -s comparators/nanoattention -p 'test_*.py'
	$(OMLX_ORACLE_PYTHON) parity/inkling2-mini/test_omlx_gate.py
