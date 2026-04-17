PYTHON ?= python

.PHONY: check-layout smoke train-baseline eval-baseline

check-layout:
	$(PYTHON) scripts/check_layout.py

smoke:
	bash scripts/run_smoke.sh

train-baseline:
	bash scripts/run_baseline_full.sh

eval-baseline:
	bash scripts/run_eval_icdar2015.sh
