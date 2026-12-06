.PHONY: install test test-file test-all test-gpu lint format format-check typecheck check data bench

install:
	uv sync --locked

test:
	uv run pytest -q -m "not gpu"

test-file:
	@test -n "$(FILE)" || (echo "usage: make test-file FILE=<path>" >&2; exit 1)
	uv run pytest -q "$(FILE)"

test-all:
	uv run pytest -q

test-gpu:
	uv run pytest -q -m gpu

lint:
	uv run ruff check .

format:
	uv run ruff format .

format-check:
	uv run ruff format --check .

typecheck:
	uv run mypy src

check: lint format-check typecheck test

data:
	@echo "make data: not implemented yet (see issue #4)" >&2
	@exit 1

bench:
	@echo "make bench: not implemented yet (see issue #22)" >&2
	@exit 1
