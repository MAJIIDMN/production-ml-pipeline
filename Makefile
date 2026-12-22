# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync

CONFIG ?= configs/pipeline.yaml
DAYS ?= 60
PORT ?= 8000
CODE := src tests flows scripts

.PHONY: setup hooks test lint format data sample simulate smoke serve clean

setup:            ## core + dev tools; enough for tests and the offline smoke run
	uv sync --frozen

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check $(CODE)
	$(RUN) ruff format --check $(CODE)

format:
	$(RUN) ruff check --fix $(CODE)
	$(RUN) ruff format $(CODE)

data:             ## download the UCI dataset (2.9 MB), checked against its hash
	$(RUN) mlpipe data

sample:           ## rebuild the committed sample from the full dataset
	$(RUN) mlpipe sample

simulate:         ## replay DAYS of the feed with CONFIG and write the timeline (about a minute)
	$(RUN) mlpipe simulate --days $(DAYS) -c $(CONFIG)

smoke:            ## the same replay on the committed sample, offline; writes to runs/sample/
	$(RUN) mlpipe simulate --days 30 -c configs/sample.yaml

serve:            ## POST /predict on 127.0.0.1:PORT with the model from the last run
	$(RUN) mlpipe serve --port $(PORT) -c $(CONFIG)

clean:            ## remove run outputs
	rm -rf runs
