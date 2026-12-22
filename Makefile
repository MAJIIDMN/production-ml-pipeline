# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync

.PHONY: setup hooks test lint format data sample clean

setup:            ## core + dev tools; enough for tests and the offline smoke run
	uv sync --frozen

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format:
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

data:             ## download the UCI dataset (2.9 MB), checked against its hash
	$(RUN) mlpipe data

sample:           ## rebuild the committed sample from the full dataset
	$(RUN) mlpipe sample

clean:            ## remove run outputs
	rm -rf runs
