# Dynamic Energy & Cloud Cost Optimizer

SARIMAX-based forecasting engine for AWS Auto Scaling Group compute load,
paired with a Spot-vs-On-Demand cost optimization decision engine, formal
data contract enforcement, automated daily pipeline with actuals backfill,
and a Streamlit operational dashboard.

## Repo structure

```
cloud-cost-optimizer/
├── app/
│   └── streamlit_app.py             # Multi-tab operational dashboard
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
│   ├── ingest_aws_data.py           # AWS CloudWatch + EC2 Spot ingestion (--mock supported)
│   ├── cost_optimizer.py            # 24h On-Demand vs Spot schedule & savings engine
│   ├── data/
│   │   ├── contract.py              # Schema validation + forecast-time leakage guard
│   │   ├── provenance.py            # Explicit live vs mock/catalog/override source tags
│   │   └── nab_loader.py            # Curated AWS NAB trace loader & 1h contract adapter
│   ├── features/
│   │   └── build_features.py        # Leakage-free origin-relative lag features
│   ├── models/
│   │   ├── xgboost_model.py         # Direct multi-horizon XGBoost challenger
│   │   └── champion_challenger.py   # MAE-threshold promotion gate
│   ├── pricing/
│   │   └── aws_pricing.py           # Regional On-Demand catalog + AWS Price List API resolver
│   └── pipeline/
│       ├── daily_pipeline.py        # Automated ingest -> validate -> backfill -> forecast -> schedule
│       └── nab_validation.py        # Walk-forward & anomaly validation on real NAB AWS traces
├── tests/
│   ├── test_contract.py
│   ├── test_ingest.py               # Pure helpers + moto-mocked AWS tests
│   ├── test_pricing.py              # Catalog, override & mocked AWS Price List API tests
│   ├── test_features.py
│   ├── test_champion_challenger.py
│   ├── test_cost_optimizer.py
│   ├── test_daily_pipeline.py
│   ├── test_nab_validation.py       # Offline NAB resampling & evaluation tests
│   └── test_streamlit_app.py        # Streamlit AppTest smoke suite
├── .github/workflows/ci.yml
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

# 4. Launch the interactive dashboard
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
- **Short-horizon Spot estimation:** Future Spot allocation uses trailing
  median + `p95` spike risk from recent lookback (`spot_prices_hourly.csv`)
  with an economic cutoff (`min_spot_discount_pct`) and `max_spot_fraction`
  cap, rather than a separate Spot price time-series forecast model.

## Roadmap & MLOps Status

- [x] Step 1 — AWS ingestion + deterministic mock stream (`src/ingest_aws_data.py`)
- [x] Step 2 — EDA, stationarity testing, leakage-free SARIMAX (`02`, `03`)
- [x] Step 3 — Risk-aware cost optimization & Spot placement engine (`src/cost_optimizer.py`, `src/pricing/aws_pricing.py`)
- [x] Step 4 — Champion/Challenger backtesting (`05`) + real-trace NAB validation (`nab_validation.py`)
- [x] Step 5 — Multi-tab Streamlit operational dashboard with provenance & risk views (`app/streamlit_app.py`)
- [ ] Level 4 (Production MLOps) — **partial**:
  - **Done:** data contract & freshness guard (`src/data/contract.py`), explicit provenance tags (`src/data/provenance.py`), prediction store (`data/predictions/`), actuals backfill, simple MAE-based refit trigger (`--drift-mae-threshold`), independent Git repo, and verified push/PR GitHub Actions CI (`.github/workflows/ci.yml`).
  - **Next priorities:**
    1. **Live AWS ASG Verification:** Run `daily_pipeline.py --no-mock` with live AWS Price List API (`use_live_aws_pricing=True`) against a real sandbox ASG.
    2. **Spot Price Forecasting:** Add a dedicated short-horizon Spot price forecast model instead of trailing median/p95 risk estimates.
    3. **Full MLOps:** Scheduled daily runs, MLflow tracking, model versioning and rollback, KS/PSI drift tests, automated champion/challenger promotion, and Docker packaging.
