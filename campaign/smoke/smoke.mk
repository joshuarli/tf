SMOKE_BIN ?= $(BIN)

.PHONY: smoke

smoke: | scratch
	$(HEAVY) $(PYTHON) smoke/smoke.py --bin "$(SMOKE_BIN)" --model "$(MODEL)" --mode "$(MODE)" \
		--log "$(WORK)/logs/smoke/$(MODEL)-$(MODE).log"
