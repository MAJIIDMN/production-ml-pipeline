# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync

CONFIG ?= configs/pipeline.yaml
DAYS ?= 60
PORT ?= 8000
CODE := src tests flows scripts

.PHONY: setup hooks test lint format data sample simulate reports figure smoke serve latency clean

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

reports:          ## rerun the three committed scenarios into reports/ (about 2 minutes)
	$(RUN) mlpipe simulate -c configs/pipeline.yaml --out reports/pipeline
	$(RUN) mlpipe simulate -c configs/no-drift.yaml --out reports/no-drift
	$(RUN) mlpipe simulate -c configs/concept-only.yaml --out reports/concept-only

figure:           ## redraw docs/images/timeline.png (installs matplotlib)
	uv run --frozen --extra figures mlpipe figure

serve:            ## POST /predict on 127.0.0.1:PORT with the model from the last run
	$(RUN) mlpipe serve --port $(PORT) -c $(CONFIG)

latency:          ## time 1,000 requests against a running `make serve`
	$(RUN) python scripts/latency.py --port $(PORT)

clean:            ## remove run outputs
	rm -rf runs
