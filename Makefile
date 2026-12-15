.PHONY: test lint format build clean fresh-test

test:
	pytest -q

fresh-test:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
	pytest -q

lint:
	ruff check .
	mypy src/

format:
	ruff format .

build:
	python -m build

clean:
	rm -rf dist/ build/ *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +