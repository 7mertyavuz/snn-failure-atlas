PYTHON ?= python
export PYTHONPATH := src
.PHONY: test example report
test:
	$(PYTHON) -m pytest tests/ -v
example:
	$(PYTHON) examples/diagnose_dead_network.py
report:
	$(PYTHON) -m snn_atlas.cli report --format markdown
