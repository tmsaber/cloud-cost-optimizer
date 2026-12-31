# Dynamic Energy & Cloud Cost Optimizer

SARIMAX-based forecasting engine for AWS Auto Scaling Group compute load,
paired with a risk-aware Spot-vs-On-Demand & Savings Plan cost optimization
engine, out-of-sample rolling backtest simulator, formal data contract
enforcement, automated daily MLOps pipeline with drift detection and
champion/challenger versioning, and an interactive FastAPI + React FinOps web
application (with legacy Streamlit fallback).

![FinOps Forecast, 3-Tier Dispatch & Strategy Comparison](docs/images/overview.png)

## Repo structure

```
cloud-cost-optimizer/
├── config/
│   └── iam_policy.json              # Least-privilege read-only IAM policy
├── data/
│   ├── raw/                         # Untouched AWS/mock pulls (gitignored)
│   ├── processed/                   # cloud_metrics_hourly.csv (gitignored)
│   └── predictions/                 # Daily forecast_*.csv & schedule_*.csv
├── models/
│   └── production/
│       └── sarimax_cpu_model.pkl    # Production spec used by pipeline, notebooks & app
├── notebooks/
│   ├── 02_eda_stationarity.ipynb    # ADF/KPSS, seasonal decomposition, ACF/PACF
│   ├── 03_sarimax_5fold_fixed.ipynb # 5-fold expanding walk-forward CV + test
│   └── 05_xgboost_vs_sarimax.ipynb  # Direct multi-horizon XGBoost challenger
├── src/
│   ├── api/
│   │   └── app.py                   # FastAPI REST API + built React SPA server
│   ├── ingest_aws_data.py           # AWS CloudWatch + EC2 Spot ingestion (--mock supported)
│   ├── cost_optimizer.py            # 24h On-Demand vs Spot schedule, sizing & champion forecast
│   ├── data/
│   │   ├── contract.py              # Schema validation + forecast-time leakage & freshness guard
│   │   ├── provenance.py            # Explicit live vs mock/catalog/override source tags
│   │   └── nab_loader.py            # Curated AWS NAB trace loader & 1h contract adapter
│   ├── features/
│   │   └── build_features.py        # Leakage-free origin-relative lag features
│   ├── mlops/
│   │   ├── drift.py                 # KS two-sample, PSI & residual bias/MAE drift detection
│   │   ├── tracking.py              # Local MLflow experiment & artifact tracking (mlruns/)
│   │   ├── registry.py              # Atomic versioned model registry & rollback (model_registry/)
│   │   └── lifecycle.py             # Champion/Challenger gates, warm-start CV & rollback CLI
│   ├── models/
│   │   ├── spot_forecaster.py       # Walk-forward validated XGBoost quantile Spot (p50/p95) forecaster
│   │   ├── xgboost_model.py         # Direct multi-horizon XGBoost challenger
│   │   └── champion_challenger.py   # MAE-threshold promotion gate
│   ├── pricing/
│   │   └── aws_pricing.py           # Regional On-Demand catalog + AWS Price List API resolver
│   └── pipeline/
│       ├── daily_pipeline.py        # Automated ingest -> validate -> backfill -> drift/retrain -> forecast
│       └── nab_validation.py        # Walk-forward & anomaly validation on real NAB AWS traces
├── frontend/                        # React + TypeScript + Tailwind + Recharts + Three.js web UI
│   └── public/models/
│       └── cluster_modules.glb      # Blender-crafted PBR cloud compute & AZ module assets
├── app/
│   └── streamlit_app.py             # Legacy Streamlit fallback UI
├── model_registry/                  # Local versioned artifacts (v0001 seeded from production SARIMAX)
├── scripts/
│   └── run_daily.ps1                # Local Windows Task Scheduler daily runner (--mock default)
├── Dockerfile                       # Multi-stage Node 22 + Python 3.11 container image
├── .dockerignore
├── docker-compose.yml               # Local pipeline + FastAPI/React web app services
├── tests/
│   ├── test_api.py                  # FastAPI endpoints & SPA serving tests
│   ├── test_contract.py
│   ├── test_ingest.py               # Pure helpers + moto-mocked AWS tests
│   ├── test_pricing.py              # Catalog, override & mocked AWS Price List API tests
│   ├── test_features.py
│   ├── test_spot_forecaster.py      # Spot quantile forecaster, per-hour cutoff & Docker tests
│   ├── test_champion_challenger.py
│   ├── test_cost_optimizer.py
│   ├── test_daily_pipeline.py
│   ├── test_mlops_drift.py          # KS, PSI & residual bias/MAE drift detection tests
│   ├── test_mlops_tracking.py       # Local MLflow tracking & artifact logging tests
│   ├── test_mlops_registry.py       # Versioned registry, integrity & rollback tests
│   ├── test_mlops_lifecycle.py      # Promotion gates, warm-start CV & scheduling tests
│   ├── test_nab_validation.py       # Offline NAB resampling & evaluation tests
│   └── test_streamlit_app.py        # Streamlit AppTest smoke suite
├── .github/workflows/
│   ├── ci.yml
│   └── daily_forecast.yml           # Scheduled & manual deterministic mock forecast workflow
├── pyproject.toml
└── requirements.txt
```

## 1. IAM setup

Create a dedicated IAM user or role for this pipeline (do not reuse
personal/admin credentials) and attach `config/iam_policy.json`:

```bash
aws iam create-policy \
  --policy-name CloudCostOptimizerReadOnly \
  --policy-document file://config/iam_policy.json

aws iam attach-user-policy \
  --user-name cloud-cost-optimizer-svc \
  --policy-arn arn:aws:iam::<ACCOUNT_ID>:policy/CloudCostOptimizerReadOnly
```

Minimum permissions (all read-only):

| Action | Why |
|---|---|
| `cloudwatch:GetMetricData` | Batched per-instance CPUUtilization pulls |
| `cloudwatch:GetMetricStatistics` | Fallback single-metric queries |
| `cloudwatch:ListMetrics` | Optional discovery/debugging |
| `autoscaling:DescribeAutoScalingGroups` | Resolve ASG -> instance IDs / types / AZs |
| `autoscaling:DescribeAutoScalingInstances` | Cross-check instance lifecycle state |
| `ec2:DescribeSpotPriceHistory` | Spot price time series |
| `ec2:DescribeInstanceTypes` | Validate instance type metadata (vCPU/mem) |
| `ec2:DescribeAvailabilityZones` | AZ validation |

## 2. Credentials & setup

Copy `.env.example` to `.env` and fill in `AWS_PROFILE` (recommended) or
static keys, or rely on an EC2/ECS IAM role in production.

```bash
# Linux / macOS
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```powershell
# Windows PowerShell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Running the pipeline & dashboard

```bash
# 1. Ingest data (synthetic mock mode — no AWS account required)
python src/ingest_aws_data.py --mock --lookback-days 30

# Or pull from a real ASG:
python src/ingest_aws_data.py --asg-name my-production-asg --lookback-days 30 --period-seconds 3600

# 2. Validate the data contract explicitly
python -m src.data.contract data/processed/cloud_metrics_hourly.csv

# 3. Run the daily pipeline (validate -> backfill actuals -> forecast -> schedule)
python -m src.pipeline.daily_pipeline --skip-ingest

# 4. Build & launch the interactive FastAPI + React web app (http://127.0.0.1:8000)
cd frontend && npm install && npm run build && cd ..
uvicorn src.api.app:app --port 8000

# Or run the legacy Streamlit fallback dashboard:
streamlit run app/streamlit_app.py
```

## 4. Real-Trace Validation (Numenta Anomaly Benchmark)

To validate forecasting, champion/challenger gating, and drift behavior on real AWS CloudWatch CPU/ASG traces (without live AWS credentials), run the curated 3-trace NAB suite (`ec2_5f5533`, `grok_asg`, `asg_misconfig`):

```bash
python -m src.pipeline.nab_validation --datasets ec2_5f5533 grok_asg asg_misconfig
```

Observed benchmark results (5-fold expanding walk-forward CV + untouched 24h test, `exog=["is_weekend"]`):

| Dataset | Role | SARIMAX CV MAE | Seasonal-24h Naive MAE | XGBoost CV MAE | Anomaly vs Normal MAE | Verdict |
|---|---|---:|---:|---:|---|---|
| `ec2_5f5533` | Diurnal EC2 baseline (`337h`, `acf24=+0.87`) | `1.234` | `1.231` | `2.038` | `2.800` vs `0.803` | `KEEP SARIMAX` |
| `grok_asg` | Seasonal AWS ASG (`386h`, `acf24=+0.79`) | `1.168` | `7.335` | `12.403` | `3.114` vs `0.594` | `KEEP SARIMAX` |
| `asg_misconfig` | ASG regime shift (`720h` window) | `5.100` | `6.396` | `5.681` | `20.857` vs `7.039` | `KEEP SARIMAX` |

## 5. Tests

```bash
pytest tests/ -v
```

## 6. Known limitations

- **ASG fleet history:** CloudWatch has no single historical "ASG CPU" metric.
  `ingest_aws_data.py` pulls per-instance `CPUUtilization` for currently
  `InService` instances and aggregates across timestamps; instances that
  terminated during the lookback window are not included.
- **Simulated / estimated pricing when offline:** In mock mode (or without live
  AWS credentials), Spot prices use deterministic simulated series
  (`mock_simulated`), On-Demand rates use `STATIC_ON_DEMAND_CATALOG`
  (`static_catalog_estimate`) unless overridden (`manual_override`), and all
  schedules and UI banners explicitly mark `is_simulated=True`.
- **Spot price & spike estimation when fallback triggers:** Future Spot allocation
  uses walk-forward validated XGBoost quantile (`p50`/`p95`) forecasts per
  `(instance_type, availability_zone)` via `src/models/spot_forecaster.py`, and
  automatically falls back to the trailing 168h median + `p95` estimator when a
  short or non-improving series triggers the safety gate.

## MLOps Lifecycle, Registry & Scheduling

- **Experiment tracking (`src/mlops/tracking.py`):** Uses local `mlflow-skinny` (`mlruns/`) to log parameters, walk-forward CV MAE, untouched 24h holdout MAE, Seasonal-24h Naive baseline MAE, convergence/contract checks, and serialized candidate artifacts without paid cloud services.
- **Versioned registry (`src/mlops/registry.py`, `model_registry/`):** `v0001` is seeded from `models/production/sarimax_cpu_model.pkl` with SHA-256 checksum verification. Every registered version artifact is immutable under `model_registry/versions/`, `registry.json` updates atomically via `os.replace`, and `models/production/sarimax_cpu_model.pkl` remains untouched as the fallback baseline.
- **Champion/Challenger promotion gates (`src/mlops/lifecycle.py`):** Evaluates both SARIMAX and XGBoost challengers chronologically (walk-forward CV + untouched 24h holdout). A candidate is promoted **only** if all gates pass:
  1. Valid data contract & leakage check passed
  2. Model converged cleanly & produced finite predictions
  3. CV MAE improves over the active champion by `>= 3.0%`
  4. Holdout MAE does not regress beyond tolerance vs. the active champion
  5. CV MAE strictly beats the Seasonal-24h Naive baseline
  Failed or non-improving candidates are logged in `registry.json` and MLflow with explicit rejection reasons while keeping the active champion intact.
- **Daily pipeline & drift-triggered retraining (`src/pipeline/daily_pipeline.py`, `src/mlops/drift.py`):** Monitors backfilled rolling MAE (`--drift-mae-threshold`), systematic residual bias, and statistical distribution shift (`cpu_avg` 7-day window vs. baseline via Kolmogorov–Smirnov KS test + Population Stability Index PSI via `--drift-psi-threshold` / `--drift-ks-threshold`). Champion SARIMAX evaluation uses frozen state-space filtering (`mod.filter(params)`) while SARIMAX candidates warm-start from active champion parameters (`--n-folds`, `--sarimax-maxiter`). If retraining fails or no candidate passes all gates, the active champion is preserved.
- **CLI & scheduling commands:**

```bash
# Inspect active champion, version history, and lifecycle events
python -m src.mlops.lifecycle status

# Run KS / PSI statistical & residual drift analysis
python -m src.mlops.drift --csv data/processed/cloud_metrics_hourly.csv

# Evaluate challengers manually against the latest CSV (supports --n-folds & --sarimax-maxiter)
python -m src.mlops.lifecycle retrain --csv data/processed/cloud_metrics_hourly.csv --n-folds 5 --sarimax-maxiter 200

# Safely roll back active champion to the previous version (or --version v0001)
python -m src.mlops.lifecycle rollback

# Run the daily pipeline with mock data and drift-triggered evaluation
python -m src.pipeline.daily_pipeline --mock --retrain
```

```powershell
# Local Windows PowerShell runner (uses mock mode by default; logs under logs/)
.\scripts\run_daily.ps1 -Retrain

# Register a daily Windows Task Scheduler job (runs at 06:00 daily)
schtasks /Create /TN "CloudCostOptimizerDaily" /TR "powershell.exe -ExecutionPolicy Bypass -File C:\Users\PMS\Desktop\project\cloud-cost-optimizer\scripts\run_daily.ps1" /SC DAILY /ST 06:00 /F
```

- **GitHub Actions scheduling (`.github/workflows/daily_forecast.yml`):** Runs daily on cron (`0 6 * * *`) or manual `workflow_dispatch` strictly with deterministic `--mock` data (no live AWS credentials or paid infrastructure) and uploads forecast, schedule, and lifecycle reports as workflow artifacts.
- **Spot Price & Spike Forecasting (`src/models/spot_forecaster.py`):** Evaluates a direct multi-horizon XGBoost quantile (`p50`/`p95`) Spot forecaster via walk-forward CV per selected `(instance_type, availability_zone)` and enforces per-hour economic cutoffs in `cost_optimizer.py` (automatically falling back to the trailing 168h quantile estimator if CV does not beat the baseline).
- **Web Application (`src/api/app.py` + `frontend/`):** FastAPI REST API + React/TypeScript/Tailwind/Recharts/Three.js web app with interactive FinOps simulator presets, **Real AWS NAB Trace Replay** (`ec2_5f5533`, `grok_asg`, `asg_misconfig`, `ec2_ac20cd` via `POST /api/optimize`), **Side-by-Side Strategy Trade-Off Comparison** (`POST /api/compare-strategies`), **Interactive 3D Pareto Trade-Off Explorer** (`POST /api/optimize-surface`, click-to-apply guardrails), **Blender-Crafted 3D Infrastructure Twin + Live NAB Incident Replay** (`frontend/public/models/cluster_modules.glb`, 24h scrubber across Multi-AZ Savings Plan/On-Demand/Spot tiers), **Out-of-Sample Rolling Backtest Simulator** (`POST /api/backtest`, 7d/14d/30d ledger), thread-safe forecast/backtest caching, dark/light themes, real-time CPU & Spot quantile visualizations, CSV export, guarded MLOps retrain/rollback triggers, and simulation provenance badges.

![Rolling Historical FinOps Backtest Simulator](docs/images/rolling-backtest.png)

![Interactive 3D Pareto Trade-Off Explorer](docs/images/tradeoff-3d.png)

![Blender-Crafted 3D Infrastructure Twin & Live NAB Replay](docs/images/twin-3d.png)

```bash
# Run integrated FastAPI backend + built React UI on http://127.0.0.1:8000
cd frontend && npm install && npm run build && cd ..
uvicorn src.api.app:app --port 8000

# Or run frontend hot-reload dev server (http://localhost:5173) against FastAPI (:8000)
uvicorn src.api.app:app --reload --port 8000
cd frontend && npm run dev
```

- **Docker Packaging & Cloud Container Deployment (`Dockerfile`, `docker-compose.yml`, `render.yaml`):** The multi-stage Docker image builds the React SPA, seeds fresh deterministic mock telemetry on container startup (`--mock`, no AWS credentials needed), and serves the unified FastAPI + React web app on `0.0.0.0:${PORT:-8000}`:

```bash
# Run deterministic mock ingestion, contract check, and daily pipeline in Docker
docker compose run --rm pipeline

# Start the containerized FastAPI + React web app (http://localhost:8000)
docker compose up -d dashboard

# Single-container web server deployment (Render / Fly.io / Hugging Face Spaces)
docker build -t cloud-cost-optimizer .
docker run -p 8000:8000 cloud-cost-optimizer
```

> **One-click free-tier container deploy:** Connect `tmsaber/cloud-cost-optimizer` on **Render** (`render.yaml` Docker Blueprint) or **Hugging Face Spaces / Fly.io** using the root `Dockerfile` — the container runs completely offline/simulated via deterministic mock data + cached NAB traces with zero paid AWS account required.

## Roadmap & MLOps Status

- [x] Step 1 — AWS ingestion + deterministic mock stream (`src/ingest_aws_data.py`)
- [x] Step 2 — EDA, stationarity testing, leakage-free SARIMAX (`02`, `03`)
- [x] Step 3 — Risk-aware cost optimization & Spot placement engine (`src/cost_optimizer.py`, `src/pricing/aws_pricing.py`)
- [x] Step 4 — Champion/Challenger backtesting (`05`) + real-trace NAB validation (`nab_validation.py`)
- [x] Step 5 — Multi-tab FinOps & MLOps Web Interface (`src/api/app.py` + `frontend/`, with legacy Streamlit fallback in `app/streamlit_app.py`)
- [x] Level 4 (Local / Simulated Production MLOps) — data contract & freshness guard (`src/data/contract.py`), explicit provenance tags (`src/data/provenance.py`), prediction store (`data/predictions/`), actuals backfill, KS/PSI statistical & residual MAE/bias drift detection (`src/mlops/drift.py`), local MLflow tracking (`src/mlops/tracking.py`), immutable versioned registry & rollback (`src/mlops/registry.py`), strict chronological Champion/Challenger promotion gates with frozen champion filtering & warm-start SARIMAX CV (`src/mlops/lifecycle.py`), walk-forward validated quantile Spot price & spike forecasting (`src/models/spot_forecaster.py`), PowerShell & GitHub Actions mock scheduling (`scripts/run_daily.ps1`, `.github/workflows/daily_forecast.yml`), multi-stage Docker packaging (`Dockerfile`, `docker-compose.yml`), independent Git repo, and verified push/PR GitHub Actions CI (`.github/workflows/ci.yml`).
- **Simulation scope:** All AWS metrics and EC2 Spot prices run in deterministic simulation + Moto/static-catalog mode (no paid AWS account required).
