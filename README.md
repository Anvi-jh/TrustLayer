# TrustLayer: Data Profiling, Statistical Validation & ML Explainability

[Data Formulator](https://github.com/microsoft/data-formulator) (Microsoft, MIT licence) helps you
explore data with AI-made charts. TrustLayer asks **"should you believe it?"**
and **"what predicts it?"** — either plugged into Data Formulator or hosted as a standalone web app.

## Run it locally (Windows / macOS / Linux, Python 3.11+)

### Option A: Standalone Dashboard (no Data Formulator required)
```bash
pip install -r requirements-deploy.txt
python -m trustlayer.standalone
```
Open `http://localhost:7860/` and click **Load Sample Campaign Data**, or drop any **CSV, TSV, Excel (`.xlsx`/`.xls`), Parquet, or JSON** file (up to 150 MB by default).

### Option B: Integrated with Data Formulator
```bash
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m trustlayer
```
Open the address printed and add `/trust`.

### Environment Variables (optional)
- `PORT`: server port in standalone mode (default `7860`)
- `TRUSTLAYER_MAX_UPLOAD_MB`: maximum upload size in MB (default `150`)
- `TRUSTLAYER_HISTORY_PATH`: custom JSON file path for saved analysis history (default `~/.trustlayer/history.json`)

## Deploy online (Render / Railway / Hugging Face Spaces / Docker)

TrustLayer includes `wsgi.py`, `requirements-deploy.txt`, `Dockerfile`, `Procfile`, and `render.yaml`:
- **Render**: Push to GitHub and connect the repo; `render.yaml` installs `requirements-deploy.txt` and starts `gunicorn ... wsgi:app` with health check `/api/trust/health`.
- **Docker / Hugging Face Spaces**: Build with `Dockerfile` (exposes port `7860`).
- **Railway / Heroku**: Uses `Procfile` and `requirements-deploy.txt`.

## Features

| Area | Capabilities |
|---|---|
| Data Loading & Cleaning | Multi-format ingestion (CSV/TSV with delimiter & encoding auto-detection, Excel, Parquet, JSON), upload-once session caching (`dataset_id`), 20-row data preview, and non-destructive cleaning filters (`deduplicate`, `dropna`, 1.5xIQR winsorizing/trimming) |
| Data Profiling | Total rows & columns, missing-value %, duplicate records, 1.5xIQR outlier distribution, numeric/categorical summaries, and datetime column detection |
| Visualizations | Interactive SVG histograms, category bars, group mean ± 95% CI plots, overlaid distributions, Pearson/Spearman correlation heatmaps, 1.5xIQR boxplots, ROC curves, confusion matrices, actual-vs-predicted & residual scatter plots |
| Statistical Validation | 2-group comparisons (Welch's t-test, Cohen's d, 95% CIs, Mann–Whitney U, 2,000x Bootstrap CIs), 3+ group comparisons (Welch/Alexander–Govern ANOVA, Kruskal–Wallis H, eta² bootstrap CI, Holm–Bonferroni post-hoc), binary/conversion-rate A/B tests (Wilson 95% CIs, risk difference, lift, odds ratio), paired before/after tests (paired t-test & Wilcoxon signed-rank), Simpson's paradox checks, Benjamini–Hochberg FDR covariate balance, Chi-square + Cramér's V, quartile auto-binning, and time-series autocorrelation warnings |
| ML Explainability | Compares Baseline, Linear/Logistic Regression, Random Forest, and HistGradientBoosting via 5-fold CV and held-out test evaluation; extracts year/month/day-of-week from datetime columns; permutation importance (± std), confusion matrix, classification report, binary ROC-AUC, and regression R² / RMSE / MAE / residuals |
| Data Leakage Guard | Flags columns with single-feature CV > 0.98 and explains why (CV/test scores, correlation, deterministic mapping purity, sample mappings, suspicious names), with interactive feature inspection and 1-click exclude & re-train |
| Reporting & History | Downloadable multi-section PDF report (`fpdf2`) and persistent JSON analysis history |

## Tests & Benchmark

```bash
python -m pytest tests -v
python -m tests.benchmark
```

- **Unit & Integration Suite (`tests/test_trustlayer.py`)**: 12 passing tests covering profiling, 2-group & multi-group ANOVA, proportions, paired tests, Chi-square, ML classification/regression, leakage investigation, PDF generation, multi-format uploads, caching, and history routes.
- **Synthetic Trap Benchmark (`tests/benchmark.py`)**: 491/500 planted traps caught (`100/100` Simpson's paradox, `100/100` Outliers, `100/100` Small sample, `91/100` Pure noise, `100/100` Biased missing data), 0/100 false alarms on clean data.

## Files

- `trustlayer/data_io.py`: multi-format file parsing, upload-once LRU cache, cleaning, datetime detection, preview
- `trustlayer/profile.py`: dataset profiling, outlier stats, histograms, boxplots, correlation matrices
- `trustlayer/checks.py`: 2-group, multi-group ANOVA, proportion, paired, and Chi-square statistical checks
- `trustlayer/predict.py`: 4-model ML pipeline, explainability diagnostics, and leakage investigation
- `trustlayer/report.py`: styled PDF report generator (`fpdf2`)
- `trustlayer/history.py`: thread-safe JSON analysis history store
- `trustlayer/web.py` & `trustlayer/page.html`: Flask blueprint routes and interactive dashboard UI
- `trustlayer/standalone.py`, `trustlayer/__main__.py`, `wsgi.py`: standalone, Data Formulator, and Gunicorn entrypoints
- `tests/`: unit/integration tests and synthetic trap benchmark

## Limitations

- The trust score is a transparent rule of thumb (`100` minus penalties), not a probability.
- Standard group and paired p-values assume independent rows (TrustLayer warns when a datetime column shows lag-1 autocorrelation, but does not run full time-series models).
- With many columns, hidden-factor checks can flag post-treatment variables or coincidences.
- ML training samples datasets larger than `20,000` rows down to `20,000` rows for responsiveness.
