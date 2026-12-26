PY := .venv/bin/python

.PHONY: setup test test-fast lint check bench train review sweep sweep-status sweep-stop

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

# the sweep: configs/train/$(SWEEP)/; the first was SWEEP=sweep (4 players)
SWEEP ?= sweep-1v1

sweep:  # ROADMAP 3.7 in the background (resumable); log: runs/$(SWEEP)-queue.log
	@scripts/sweep-ctl.sh status $(SWEEP) | grep -q '^running' && { echo "already running"; exit 1; } || true
	@SWEEP_PREFIX=$(SWEEP) nohup zsh scripts/sweep.sh > /dev/null 2>&1 &
	@sleep 2; scripts/sweep-ctl.sh status $(SWEEP)

sweep-status:
	@scripts/sweep-ctl.sh status $(SWEEP)

sweep-stop:
	@scripts/sweep-ctl.sh stop $(SWEEP)
