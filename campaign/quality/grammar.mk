XGRAMMAR_REPO := https://github.com/mlc-ai/xgrammar
XGRAMMAR_TAG := v0.2.8
XGRAMMAR_DIR ?= $(WORK)/src/xgrammar-v0.2.8
GRAMMAR_LIB := $(abspath $(dir $(BIN))/../lib/libtfgrammar.dylib)

.PHONY: quality-xgrammar quality-grammar

$(XGRAMMAR_DIR):
	mkdir -p $(dir $(XGRAMMAR_DIR))
	git clone --branch $(XGRAMMAR_TAG) --recurse-submodules $(XGRAMMAR_REPO) $(XGRAMMAR_DIR)

quality-xgrammar: | $(XGRAMMAR_DIR)
	$(PYTHON) quality/verify_pins.py --dir $(XGRAMMAR_DIR)

quality-grammar: quality-xgrammar
	cd .. && zig build grammar -Dxgrammar="$(XGRAMMAR_DIR)" --prefix "$(abspath $(dir $(BIN))/../..)"
	test -f $(GRAMMAR_LIB)
	@echo "built $(GRAMMAR_LIB)"
