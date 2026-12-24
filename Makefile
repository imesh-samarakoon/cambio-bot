PY := .venv/bin/python

.PHONY: setup test test-fast lint check bench train review

setup:
	python3 -m venv .venv
	.venv/bin/pip install -q --upgrade pip
	.venv/bin/pip install -q -e '.[dev]'

test:
	$(PY) -m pytest -q -n auto

test-fast:
	$(PY) -m pytest -q -n auto -m "not slow"

lint:
	.venv/bin/ruff check .

check: lint test-fast

bench:
	.venv/bin/cambio bench

train:
	.venv/bin/cambio train --config configs/train/base.yml

review:  # make review RUN=base
	.venv/bin/cambio review runs/$(RUN)
