PYTHON ?= python3
CLI = PYTHONPATH=training/craft/src $(PYTHON) -m craftlab

.PHONY: dataset-list prepare-baseline-data prepare-ddi100-data import-existing-layout check-layout smoke train-baseline eval-baseline test

dataset-list:
	$(CLI) dataset list

prepare-baseline-data:
	$(CLI) dataset prepare synthtext icdar2015

prepare-ddi100-data:
	$(CLI) dataset prepare ddi100

import-existing-layout:
	$(CLI) dataset import synthtext icdar2015

check-layout:
	$(CLI) dataset validate

smoke:
	$(CLI) train run smoke_baseline --python $(PYTHON)

train-baseline:
	$(CLI) train run baseline_v1 --python $(PYTHON)

eval-baseline:
	$(CLI) eval run baseline_v1 --python $(PYTHON)

test:
	$(PYTHON) -m unittest discover -s training/tests -p 'test_*.py'
