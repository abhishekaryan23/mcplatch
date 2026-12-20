.PHONY: install test cov serve

install:
	pip install -e ".[dev]"

test:
	pytest -q

cov:
	pytest --cov=mcplatch --cov-report=term-missing

serve:
	python3 -m mcplatch.cli serve --host 127.0.0.1 --port 8780
