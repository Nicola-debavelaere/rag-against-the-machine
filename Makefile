.PHONY: venv install run debug clean lint

UV = uv

venv:
	$(UV) venv --python 3.12 $(VENV)

install:
	uv sync --python 3.12

run:
	$(UV) run python -m src index
	$(UV) run python -m src search_dataset
	$(UV) run python -m src answer_dataset
	$(UV) run python -m src evaluate

debug:
	$(UV) run python -m pdb -m src

lint:
	$(UV) run flake8 src
	$(UV) run mypy src --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -name "*.pyc" -delete
