# Local interactive workbench. Run `make help`.
PYTHON ?= python
DATA   ?= app/data
URL    := http://127.0.0.1:8777/

.PHONY: help app-install app-data app app-test

help:  ## List the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

app-install:  ## Install the workbench's pinned dependencies (the [app] extra)
	$(PYTHON) -m pip install -e ".[app]"

app-data:  ## Build the workbench data bundle from output/ into app/data/
	$(PYTHON) -m codenames.app.build --output-dir output --out $(DATA)

app:  ## Build the bundle if missing, then serve the workbench at 127.0.0.1:8777
	@test -f $(DATA)/manifest.json || $(MAKE) app-data
	@echo "Workbench: $(URL)"
	$(PYTHON) -m codenames.app.ui

app-test:  ## Run the workbench tests
	$(PYTHON) -m pytest -q tests/app
