.PHONY: install test cov serve

install:
	pip install -e ".[dev]"

test:
	pytest -q

cov:
	pytest --cov=slm_harness --cov-report=term-missing

serve:
	python3 -m slm_harness.cli serve --host 127.0.0.1 --port 8780
