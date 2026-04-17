PYTHON ?= python

.PHONY: prepare-baseline-data import-existing-layout check-layout smoke train-baseline eval-baseline

prepare-baseline-data:
	bash scripts/data/prepare_synthtext.sh
	bash scripts/data/prepare_icdar2015.sh

import-existing-layout:
	bash scripts/data/import_existing_layout.sh

check-layout:
	$(MAKE) -C training/craft PYTHON="$(PYTHON)" check-layout

smoke:
	$(MAKE) -C training/craft PYTHON="$(PYTHON)" smoke

train-baseline:
	$(MAKE) -C training/craft PYTHON="$(PYTHON)" train-baseline

eval-baseline:
	$(MAKE) -C training/craft PYTHON="$(PYTHON)" eval-baseline
