.PHONY: native test lint

native:
	zig build native

test:
	zig build test

lint:
	zig build lint
