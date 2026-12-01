.PHONY: native test test-ci lint dead-code

native:
	zig build native

test:
	zig build test

test-ci:
	zig build test-inkling2-loop-host

lint:
	zig build lint

dead-code:
	python3 tools/zig/unreachable_files.py
