# Production ML pipeline

A credit-risk model that runs daily, notices when the data drifts, and retrains itself behind a gate.

[![ci](https://github.com/MAJIIDMN/production-ml-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/MAJIIDMN/production-ml-pipeline/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Quick start](#quick-start) · [Results](#results) · [How it works](#how-it-works) · [Usage](#usage) · [Limitations](#limitations) · [Design](docs/DESIGN.md) · [Runbook](docs/RUNBOOK.md)

![Two charts over 60 days. ROC AUC falls from 0.78 to 0.58 when drift starts on day 21. The model in production climbs back above 0.70 after five promotions, while the first model stays near 0.57. Below, the largest PSI jumps over its alarm line on day 21 and drops under it after day 45.](docs/images/timeline.png)

On day 21 of this replay the clients change. The pipeline raises an alarm the same day and retrains, but its gate turns down three new models, because no outcome from after the change has arrived yet. The first model that helps goes live after day 30. From day 46 ROC AUC averages 0.728, against 0.572 for the original model on the same clients.

The data is real, and the drift is injected: see [Limitations](#limitations).

## Why

Training a model is the short part. Afterwards somebody has to answer these questions every day:

- Is today's data fit to score?
- Does the API compute features the same way training did?
- Has the world changed, and is the model still good?
- Is the retrained model better, or only newer?

This repository answers them with small steps that you can run on a laptop, without Docker or a cloud account. A replay with a known change then shows how well the answers work.

## Quick start

You need Python 3.11 or newer, [uv](https://docs.astral.sh/uv/) and `make`.

```bash
git clone https://github.com/MAJIIDMN/production-ml-pipeline.git
cd production-ml-pipeline
make setup
make data simulate
```

`make data` downloads the dataset (2.9 MB). `make simulate` replays 60 days in about a minute, prints one line per day and ends with the table below. The full timeline is in `runs/pipeline/timeline.md`.

Without network access, `make smoke` replays 30 days on the committed sample instead.

## Results

All numbers come from `make reports`, which writes the full timelines to [reports/](reports/). ROC AUC is the mean over the days of a phase, measured with every outcome in the data. The pipeline itself only saw outcomes that were 7 days old.

### Main scenario: inputs and outcomes change on day 21

| Days | Drift | Model | ROC AUC | First model, same days | Median PSI |
|---|---|---|---|---|---|
| 1-20 | no | v1 | 0.776 | 0.776 | 0.04 |
| 21-30 | yes | v1 | 0.577 | 0.577 | 0.83 |
| 31-33 | yes | v5 | 0.603 | 0.575 | 1.13 |
| 34-36 | yes | v6 | 0.663 | 0.584 | 0.89 |
| 37-42 | yes | v7 | 0.687 | 0.575 | 0.54 |
| 43-45 | yes | v9 | 0.720 | 0.559 | 0.33 |
| 46-60 | yes | v10 | 0.728 | 0.572 | 0.19 |

Versions 2, 3, 4 and 8 were trained and rejected.

### Three scenarios side by side

| Scenario | First alarm | First promotion | ROC AUC at the end | Without retraining |
|---|---|---|---|---|
| Inputs and outcomes change | day 21, the first drifted day | day 30 | 0.728 (days 46-60) | 0.572 |
| Only outcomes change | day 28, when labels arrive | day 28 | 0.657 (days 39-60) | 0.565 |
| Nothing changes | none in 60 days | none | 0.775 (days 1-60) | 0.775 |

- PSI finds a change in the inputs at once and is blind to a change in the outcomes. It stays at 0.04 in the second scenario, where the alarm comes from ROC AUC on late labels.
- Fast detection does not give fast recovery. The label delay sets the pace: 9 days pass between the change and the first useful model.
- The quality before the drift does not come back in full within the 60 days.

### Operations

| Measure | Result | How |
|---|---|---|
| API latency, one client per request | p50 21 to 22 ms, p95 27 to 38 ms over four runs | `make serve`, then `make latency`: 1,000 requests, 2 vCPU VPS |
| Batch and API scores | identical | `tests/test_api.py` |
| Rebuilding v1 and v10 from their saved configs | same data hash, same scores | `uv run mlpipe reproduce 10` |
| 60-day replay with 10 trainings | 45 to 50 s | `make simulate`, same VPS |

## How it works

```mermaid
flowchart LR
  F[daily feed] --> V[validate]
  V -->|broken| Q[(quarantine)]
  V --> B[features]
  B --> S[(feature store<br/>Parquet + SQLite)]
  S --> P[score batch]
  S --> A[POST /predict]
  P --> M[monitor<br/>PSI, ROC AUC]
  L[labels, 7 days late] --> M
  M -->|alarm| T[train challenger]
  S -->|as of scoring time| T
  T --> G{better than<br/>production?}
  G -->|yes| R[(registry)]
  G -->|no| X[rejected,<br/>try again in 3 days]
  R --> P
  R --> A
```

- **Validation** rejects a whole batch if one row breaks the schema. Labels for older days still arrive.
- **The feature store** writes training snapshots and online rows in one call, from the same frame. Training joins each client to the features known when that client was scored.
- **The gate** compares both models on the three newest labelled days, which neither has seen. The new one must add 0.01 ROC AUC and win 95% of bootstrap resamples.
- **The registry** is a folder per version, a pointer to the one in production and a log of every decision.

Model stages, metrics, version folders and PSI come from [tabkit](https://github.com/MAJIIDMN/tabkit) v0.1.2. [docs/DESIGN.md](docs/DESIGN.md) has the interfaces, the failure modes and the nine decision records.

## Usage

### Serve predictions

```bash
make serve
```

```bash
curl -s -X POST 127.0.0.1:8000/predict -H 'content-type: application/json' -d '{"client_id": 1}'
```

```text
{"client_id":1,"default_probability":0.3185652529143162,"flagged":false,"model_version":10,"features_at":"2025-02-03T00:00:00"}
```

The API reads the features itself, so a caller sends only the id. It answers 404 for a client without features and follows a promotion or rollback without a restart. Interactive docs are at `/docs`.

### Run it day by day

```bash
uv run mlpipe init -o runs_dir=runs/demo       # history and first model
uv run mlpipe run-day -o runs_dir=runs/demo    # next day; repeat
uv run mlpipe history -o runs_dir=runs/demo    # every decision and its reason
```

`mlpipe --help` lists the rest: batch scoring, replaying a day, rollback and rebuilding a version. The [runbook](docs/RUNBOOK.md) says what to do for each alarm.

### Optional tools

| Tool | Command | Status |
|---|---|---|
| MLflow | `uv run --extra mlflow mlpipe init -o mlflow=true -o runs_dir=runs/mlflow` | Ran once by hand, logging to SQLite |
| Prefect | `uv run --extra prefect python flows/prefect_daily.py` | Ran once by hand, one task per step |
| Evidently | `uv run scripts/evidently_report.py runs/pipeline --version 1 --date 2025-01-21` | Ran once by hand, in its own environment |
| Docker Compose | `cp .env.example .env`, set the password, `docker compose up` | **Never run.** Written without a Docker host |

## Configuration

[configs/pipeline.yaml](configs/pipeline.yaml) is the main scenario. The other files extend it and change only what differs. Any setting can be overridden with `-o`:

```bash
uv run mlpipe simulate -o runs_dir=runs/slow-labels -o feed.label_delay_days=14
```

| Setting | Default | Meaning |
|---|---|---|
| `feed.label_delay_days` | 7 | Days until outcomes are known |
| `feed.drift` | from day 21 | What changes and when; `null` turns it off |
| `training.model` | `hgb` | Any tabkit model, for example `{impl: logreg}` |
| `training.window_days` | 28 | Labelled days used, the test days included |
| `gate.min_gain`, `gate.min_win_rate` | 0.01, 0.95 | What a new model must achieve |
| `monitoring.psi_alarm` | 0.25 | Depends on batch size: smaller batches are noisier |
| `monitoring.auc_drop` | 0.05 | Allowed fall below the gate's test result |

## Limitations

- **The drift is injected.** The recovery shows that the loop works on a change that can be learned. It says nothing about the size of real incidents. [data/README.md](data/README.md) lists everything that is simulated.
- **One seed, one drift per scenario.** Daily ROC AUC on 400 clients moves by several points, so compare phases, not days.
- **A weak model can stay.** The ROC AUC alarm compares a model with its own gate result. In the outcome-only scenario the last model sets a low bar and is never challenged again.
- **Labels take 7 days here.** Real defaults take a month or more. With a delay of 14 days (the command [above](#configuration)) the first promotion moves from day 30 to day 36.
- **Repeated gates.** Each alarm allows another attempt every 3 days, so a lucky model can eventually pass.
- **No access control.** The API has no authentication and binds to localhost. Model files are pickles, so load only registries you wrote yourself.
- **Single machine.** SQLite, local files and one scheduler at a time.
- **Not a lending system.** The data is from Taiwan in 2005. Sex, age and marital status are left out of the model, but its fairness has not been checked.

## Roadmap

- [x] Daily feed with drift, validation, features, training and registry
- [x] Point-in-time feature store, API, CI
- [x] Monitoring, automatic retraining, three scenarios
- [ ] Scheduled retraining next to the alarms, to challenge weak models
- [ ] Run the Compose stack and deploy it with Terraform
- [ ] Shadow or canary release before a promotion
- [ ] Explanations per prediction and a fairness report
- [ ] Feast behind the same interface

## Development

```bash
make lint test    # ruff and pytest, offline
make figure       # redraw the chart (installs matplotlib)
```

| Folder | Content |
|---|---|
| `src/mlpipe/` | The pipeline, one module per step |
| `configs/` | The scenarios |
| `reports/` | Committed timelines of the three scenarios |
| `flows/`, `scripts/` | Prefect flow, Evidently report, latency check |
| `docs/` | Design, runbook, decision records |

## License

Code: [MIT](LICENSE). Data: Default of Credit Card Clients by I-Cheng Yeh, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source and changes are described in [data/README.md](data/README.md).
