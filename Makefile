.PHONY: native test lint dead-code

native:
	zig build native

test:
	zig build test

lint:
	zig build lint

dead-code:
	python3 tools/zig/unreachable_files.py
