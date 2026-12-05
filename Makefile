.PHONY: native test test-ci test-host lint dead-code clean

native:
	zig build native

test:
	zig build test

test-ci:
	zig build test-inkling2-loop-portable

test-host:
	zig build test-inkling2-loop-host

lint:
	zig build lint

dead-code:
	python3 tools/zig/unreachable_files.py

clean:
	@for artifact in ./zig-out ./.zig-cache; do \
	  if test -L "$$artifact" || { test -e "$$artifact" && ! test -d "$$artifact"; }; then \
	    printf 'make clean: %s must be a local build directory\n' "$$artifact" >&2; exit 1; \
	  fi; \
	done
	rm -rf -- ./zig-out ./.zig-cache
