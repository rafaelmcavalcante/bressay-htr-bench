.PHONY: install test test-file test-all test-gpu lint format format-check typecheck notebook-check check data bench paddle-env paddle-parity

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
	uv run ruff check --no-cache .

format:
	uv run ruff format .

format-check:
	uv run ruff format --check --no-cache .

typecheck:
	uv run mypy src

notebook-check:
	uvx marimo@0.26.1 check notebooks/*.py

check: lint format-check typecheck notebook-check test

data:
	uv run htrbench data fetch

bench:
	@echo "make bench: not implemented yet (see issue #22)" >&2
	@exit 1

PADDLE_VENV ?= .venv-paddle
PADDLE_PYTHON ?= $(PADDLE_VENV)/bin/python

paddle-env:
	bash scripts/setup_paddle_env.sh

paddle-parity:
	@test -x "$(PADDLE_PYTHON)" || (echo "make paddle-parity: $(PADDLE_PYTHON) ausente; rode 'make paddle-env' primeiro" >&2; exit 1)
	$(PADDLE_PYTHON) -m htrbench paddle-parity \
		--index data/bressay-index.jsonl \
		--root data/bressay \
		--output results/paddle-parity \
		--levels words lines \
		--samples 20 \
		--seed 42 \
		--device auto
