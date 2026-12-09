# TrustLayer: Statistical Validation & ML Explainability

[Data Formulator](https://github.com/microsoft/data-formulator) (Microsoft, MIT licence) helps you
explore data with AI-made charts. TrustLayer asks **"should you believe it?"**
and **"what predicts it?"** — either plugged into Data Formulator or hosted standalone.

## Run it locally (Windows / macOS / Linux, Python 3.11+)

### Option A: With Data Formulator
```bash
python -m venv .venv
.venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m trustlayer
```
Open the address printed and add `/trust`.

### Option B: Standalone Dashboard (no Data Formulator required)
```bash
pip install -r requirements-deploy.txt
python -m trustlayer.standalone
```
Open `http://localhost:7860/` and click **Load Sample Campaign Data** (or upload any CSV).

## Deploy online for recruiters (Render / Railway / Hugging Face Spaces)

TrustLayer includes `wsgi.py`, `requirements-deploy.txt`, `Dockerfile`, `Procfile`, and `render.yaml`:
- **Render**: Push to GitHub and connect the repo; `render.yaml` configures `pip install -r requirements-deploy.txt` and `gunicorn ... wsgi:app`.
- **Docker / Hugging Face Spaces**: Build with `Dockerfile` (exposes port `7860`).
- **Railway / Heroku**: Uses `Procfile` and `requirements-deploy.txt`.

## Features

| Area | Capabilities |
|---|---|
| Data Profiling | Rows & columns, missing-value %, duplicate records, 1.5xIQR outlier distribution, numeric & categorical summaries |
| Visualizations | Interactive distribution histograms, group comparisons with 95% CIs, Pearson/Spearman correlation heatmap, outlier boxplots |
| Statistical Validation | Sample size, missingness bias, Welch's t-test + 95% CI, Cohen's d + 95% CI, Mann-Whitney U, 2,000x Bootstrap CIs, Chi-square test & Cramer's V, Simpson's paradox detection |
| ML Explainability | Baseline vs Linear/Logistic vs Random Forest (5-fold CV + held-out test), permutation importance with uncertainty, confusion matrix & classification report, actual vs predicted scatter |
| Data Leakage Guard | Explains why a feature was flagged (CV score, correlation/mapping purity, sample mappings), interactive feature investigation, and 1-click exclude & re-train |
| Reporting & History | Styled downloadable PDF report (`fpdf2`) and persistent JSON analysis history |

## Tests & Benchmark

```bash
python -m pytest tests
python -m tests.benchmark
```

## Limitations

- The trust score is a transparent rule of thumb, not a probability.
- Group validation compares two groups on one numeric column and assumes independent rows (not for time series).
- With many columns, hidden-factor checks can flag post-treatment variables or coincidences.
