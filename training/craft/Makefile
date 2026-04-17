PYTHON ?= python3
CLI = PYTHONPATH=../..:src $(PYTHON) -m craftlab

.PHONY: dataset-list dataset-validate smoke train-baseline eval-baseline test

dataset-list:
	$(CLI) dataset list

dataset-validate:
	$(CLI) dataset validate

check-layout: dataset-validate

smoke:
	$(CLI) train run smoke_baseline --python $(PYTHON)

train-baseline:
	$(CLI) train run baseline_v1 --python $(PYTHON)

eval-baseline:
	$(CLI) eval run baseline_v1 --python $(PYTHON)

test:
	PYTHONPATH=../..:src $(PYTHON) -m unittest discover -s ../tests -p 'test_*.py'
