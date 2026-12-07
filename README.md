# Web Traffic & Capacity Forecaster

Capacity planners can replay traffic forecasts, add headroom, and compare spare-versus-insufficient capacity outcomes.

**Release:** verified historical replay on real public data, not a live deployment. Open [the static dashboard](site/index.html) after cloning or serve it below. The [metrics](site/metrics.json) identify the training/test dates, baseline, evaluation, and source hashes. [Download the segment results](site/segments.csv).

## Run the project

```bash
python -m pip install -r requirements.txt
python run.py
python verify.py
python -m http.server 8000 --directory site
```

The pipeline downloads and caches source data on first use. Set `PORTFOLIO_DATA` to use an existing local cache. Run the last command and open localhost:8000, or build this repository's Docker image to host the published report.

## Data and evaluation

[Wikimedia Analytics API, user pageviews on English Wikipedia, all access methods.](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/) Raw data is downloaded at runtime and not republished here. Model is histogram gradient boosting. The training-to-test split is chronological; tuning was not performed on the test set.

* Real hourly public pageviews in October–November 2026, with the last 15 days held out. Pageviews are a workload proxy, not CPU, latency or cloud bill data.
* Transparent capacity scenario: one slot handles 1,000,000 pageviews per hour; allocate the ceiling of predicted views plus 15% headroom. This is a scenario assumption, not a benchmark of cloud instances.
* No instantaneous autoscaling, cache-hit telemetry, cost savings or latency SLA claims. Compare shortage hours and unused slot-equivalent hours during historical replay.

## Monitoring and limits

Watch missing or duplicate timestamps, missing features, and changes in the scoring population. When outcomes arrive, track performance by month and operating segment against the baseline. Use a prospective replay before replacing the reference with the learned model. The reports do not execute operational actions.

## Repository contents

- `ingest.py`: source retrieval, validation and feature input preparation.
- `run.py`: model training, baseline, holdout scoring and report generation.
- `site/`: versioned report, aggregates and held-out metrics.
- `verify.py`: output contract and chronology checks; can run without external data.
- `Dockerfile`: optionally serve the static report in a container.
