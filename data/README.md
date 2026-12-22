# Data

| | |
|---|---|
| Dataset | Default of Credit Card Clients |
| Source | UCI Machine Learning Repository, <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients> |
| Citation | Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C55S3H> |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Accessed | 2026-12-22 |
| Size | 30,000 clients, 23 input columns, 2.9 MB, 22.1% defaulted |

`make data` downloads the file to `data/raw/credit.csv` (git-ignored) and refuses it unless its SHA-256 matches the one in `src/mlpipe/source.py`.

`data/sample/credit.csv` is a random sample of 4,500 clients (seed 0) in the original layout. Tests and `make smoke` use it, so they need no network. `make sample` rebuilds it.

## What the project adds

The dataset is a single snapshot from Taiwan in 2005, without application dates. Three things in this repository are therefore **simulated**, and `src/mlpipe/feed.py` is the only place that does it:

- **Days.** Clients are dealt to days at random. The calendar dates are labels.
- **Label delay.** The outcome of a day's clients becomes visible 7 days later. Real defaults take a month or more.
- **Drift.** In the configured window, bills grow by 20% and payments shrink by 20%. 70% of the defaults among clients who pay late disappear, and 35% of on-time clients above 70% of their limit default.

## Columns

| Column | Meaning |
|---|---|
| `client_id` | Row id |
| `credit_limit` | Credit granted, in New Taiwan dollars |
| `sex`, `marriage`, `age` | Kept in the raw records, never used by the model ([ADR 0007](../docs/adr/0007-leave-out-protected-attributes.md)) |
| `education` | 1 graduate school, 2 university, 3 high school, 4 other; 0, 5 and 6 occur but are undocumented |
| `delay_1` to `delay_6` | Repayment status, latest month first. Above 0: months late. 0, -1 and -2: not late |
| `bill_1` to `bill_6` | Statement balance, latest month first. Negative means a credit balance |
| `paid_1` to `paid_6` | Amount paid, latest month first |
| `defaulted` | 1 if the client defaulted the following month |
