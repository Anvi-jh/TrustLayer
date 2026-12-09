"""Statistical trust checks: 2-group, multi-group ANOVA/Kruskal, proportions, paired, and Chi-square.

Every check returns a status (pass / warn / fail), a penalty and a plain-English reason.
The score is a transparent rule of thumb (100 minus penalties), not a probability.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from .data_io import is_datetime_series
from .profile import _boxplot_stats, clean_float

MAX_LEVELS = 10      # columns with more distinct values are not used to split the data
MIN_CELL = 5         # smallest group size needed inside a subgroup


def _result(name, status, penalty, message):
    return {"check": name, "status": status, "penalty": penalty, "message": message}


def _holm_adjust(p_values):
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda t: (1.0 if t[1] is None else t[1]))
    adjusted = [None] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if p is None:
            adjusted[orig_idx] = None
            continue
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = clean_float(running_max, 8)
    return adjusted


def _fdr_adjust(p_values):
    """Benjamini-Hochberg FDR adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda t: (1.0 if t[1] is None else t[1]))
    adjusted = [None] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank]
        if p is None:
            adjusted[orig_idx] = None
            continue
        adj = min(1.0, (m / (rank + 1)) * float(p))
        running_min = min(running_min, adj)
        adjusted[orig_idx] = clean_float(running_min, 8)
    return adjusted


def _mean_ci(series, confidence=0.95):
    n = len(series)
    mean = float(series.mean())
    if n < 2:
        return [clean_float(mean, 4), clean_float(mean, 4)]
    se = float(series.std(ddof=1)) / np.sqrt(n)
    if se == 0 or not np.isfinite(se):
        return [clean_float(mean, 4), clean_float(mean, 4)]
    margin = float(stats.t.ppf((1 + confidence) / 2, df=n - 1) * se)
    return [clean_float(mean - margin, 4), clean_float(mean + margin, 4)]


def _wilson_ci(successes, n, z=1.959963984540054):
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return [None, None]
    p = successes / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    return [clean_float(max(0.0, center - half), 4), clean_float(min(1.0, center + half), 4)]


def _cohens_d_ci(d, n1, n2, confidence=0.95):
    if d is None or n1 < 2 or n2 < 2:
        return [None, None]
    se = np.sqrt((n1 + n2) / (n1 * n2) + (d ** 2) / (2 * (n1 + n2)))
    z = float(stats.norm.ppf((1 + confidence) / 2))
    return [clean_float(d - z * se, 3), clean_float(d + z * se, 3)]


def _bootstrap_cis(a_vals, b_vals, n_resamples=2000, seed=42):
    """Vectorized percentile bootstrap 95% CIs for mean diff, median diff, and Cohen's d."""
    if len(a_vals) + len(b_vals) > 8000:
        n_resamples = 1000
    rng = np.random.default_rng(seed)
    na, nb = len(a_vals), len(b_vals)
    idx_a = rng.integers(0, na, size=(n_resamples, na))
    idx_b = rng.integers(0, nb, size=(n_resamples, nb))
    samp_a = a_vals[idx_a]
    samp_b = b_vals[idx_b]

    mean_diffs = samp_a.mean(axis=1) - samp_b.mean(axis=1)
    median_diffs = np.median(samp_a, axis=1) - np.median(samp_b, axis=1)

    if na > 1 and nb > 1:
        var_a = samp_a.var(axis=1, ddof=1)
        var_b = samp_b.var(axis=1, ddof=1)
        pooled = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            d_boot = np.where(pooled > 0, mean_diffs / pooled, 0.0)
        d_ci = [clean_float(np.quantile(d_boot, 0.025), 3), clean_float(np.quantile(d_boot, 0.975), 3)]
    else:
        d_ci = [None, None]

    return {
        "n_resamples": int(n_resamples),
        "mean_diff_ci_95": [clean_float(np.quantile(mean_diffs, 0.025), 4),
                            clean_float(np.quantile(mean_diffs, 0.975), 4)],
        "median_diff_ci_95": [clean_float(np.quantile(median_diffs, 0.025), 4),
                              clean_float(np.quantile(median_diffs, 0.975), 4)],
        "cohens_d_ci_95": d_ci,
        "a_median_ci_95": [clean_float(np.quantile(np.median(samp_a, axis=1), 0.025), 4),
                           clean_float(np.quantile(np.median(samp_a, axis=1), 0.975), 4)],
        "b_median_ci_95": [clean_float(np.quantile(np.median(samp_b, axis=1), 0.025), 4),
                           clean_float(np.quantile(np.median(samp_b, axis=1), 0.975), 4)],
    }


def _bootstrap_single_median_ci(vals, n_resamples=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(vals)
    if n == 0:
        return [None, None]
    if n > 5000:
        n_resamples = 500
    idx = rng.integers(0, n, size=(n_resamples, n))
    meds = np.median(vals[idx], axis=1)
    return [clean_float(np.quantile(meds, 0.025), 4), clean_float(np.quantile(meds, 0.975), 4)]


def prepare_group_column(frame, group, group_mode="exact", n_bins=4, top_n=6):
    """Optionally bin numeric grouping columns or collapse high-cardinality categories."""
    if group not in frame.columns:
        raise ValueError(f"Grouping column '{group}' not found.")
    df = frame.copy()
    s = df[group]
    if group_mode == "auto_bin" and pd.api.types.is_numeric_dtype(s) and s.nunique() > n_bins:
        binned = pd.qcut(s, q=n_bins, duplicates="drop")
        df[group] = binned.astype("string")
    elif group_mode == "top_n" and s.nunique() > top_n:
        top_vals = set(s.dropna().astype(str).value_counts().head(top_n).index)
        df[group] = s.astype("string").where(s.astype("string").isin(top_vals) | s.isna(), f"Other")
    else:
        df[group] = s.astype("string")
    return df


def _datetime_independence_note(frame, metric):
    """Detect datetime columns and warn if metric exhibits strong lag-1 autocorrelation."""
    dt_cols = [c for c in frame.columns if c != metric and is_datetime_series(frame[c])]
    if not dt_cols:
        return None
    dt_col = dt_cols[0]
    parsed = pd.to_datetime(frame[dt_col], errors="coerce", format="mixed")
    sub = pd.DataFrame({"dt": parsed, "m": pd.to_numeric(frame[metric], errors="coerce")}).dropna().sort_values("dt")
    if len(sub) < 20 or sub["m"].std() == 0:
        return f"Detected time column '{dt_col}'. Verify rows are independent observations rather than correlated time series."
    autocorr = float(sub["m"].autocorr(lag=1))
    if np.isfinite(autocorr) and abs(autocorr) > 0.25:
        return (f"Detected time column '{dt_col}' with lag-1 autocorrelation r = {autocorr:.2f}. "
                "Standard p-values assume independent rows and may be overconfident on time series.")
    return f"Detected time column '{dt_col}' (lag-1 autocorr r = {autocorr:.2f})."


def sample_size(a, b):
    n = min(len(a), len(b))
    if n < 10:
        return _result("Sample size", "fail", 35, f"Smallest group has only {n} rows.")
    if n < 30:
        return _result("Sample size", "warn", 15, f"Smallest group has {n} rows (under 30).")
    return _result("Sample size", "pass", 0, f"Smallest group has {n} rows.")


def _sample_size_multi(series_list):
    n = min(len(s) for s in series_list)
    if n < 10:
        return _result("Sample size", "fail", 35, f"Smallest group has only {n} rows.")
    if n < 30:
        return _result("Sample size", "warn", 15, f"Smallest group has {n} rows (under 30).")
    return _result("Sample size", "pass", 0, f"Smallest group has {n} rows across {len(series_list)} groups.")


def missing_data(frame, metric, group, groups):
    rates = [float(frame.loc[frame[group] == g, metric].isna().mean()) for g in groups]
    worst = max(rates)
    gap = max(rates) - min(rates)
    if len(groups) == 2:
        text = f"Missing {metric}: {rates[0]:.0%} vs {rates[1]:.0%}."
    else:
        text = f"Missing {metric} ranges from {min(rates):.0%} to {worst:.0%} across {len(groups)} groups."
    if worst > 0.30 or gap > 0.10:
        return _result("Missing data", "warn", 15, text + " Missing rows may bias the comparison.")
    return _result("Missing data", "pass", 0, text)


def significance(a, b):
    """Welch's t-test (unequal variances), Cohen's d, and 95% confidence intervals."""
    if len(a) < 2 or len(b) < 2 or (a.std() == 0 and b.std() == 0):
        return _result("Significance", "fail", 35, "Not enough variation or data to test."), None, None, [None, None], [None, None]
    res = stats.ttest_ind(a, b, equal_var=False)
    p = float(res.pvalue)
    ci = res.confidence_interval(confidence_level=0.95)
    diff_ci = [clean_float(ci.low, 4), clean_float(ci.high, 4)]

    pooled = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    d = float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0
    d_ci = _cohens_d_ci(d, len(a), len(b))

    ci_str = (f"95% CI for diff [{diff_ci[0]:.3g}, {diff_ci[1]:.3g}]"
              if diff_ci[0] is not None and diff_ci[1] is not None else "")
    d_ci_str = (f" [{d_ci[0]:.2f}, {d_ci[1]:.2f}]"
                if d_ci[0] is not None and d_ci[1] is not None else "")
    text = f"Welch p = {p:.3g}, Cohen's d = {d:.2f} (95% CI{d_ci_str}); {ci_str}."
    if p >= 0.05:
        return _result("Significance", "fail", 35, text + " The gap could easily be chance."), p, d, diff_ci, d_ci
    if abs(d) < 0.2:
        return _result("Significance", "warn", 15, text + " Real but very small."), p, d, diff_ci, d_ci
    return _result("Significance", "pass", 0, text), p, d, diff_ci, d_ci


def mann_whitney_test(a, b):
    """Non-parametric Mann-Whitney U test and rank-biserial correlation."""
    a_arr, b_arr = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    na, nb = len(a_arr), len(b_arr)
    if na < 1 or nb < 1:
        return None
    if np.all(a_arr == a_arr[0]) and np.all(b_arr == b_arr[0]) and a_arr[0] == b_arr[0]:
        return {
            "u_statistic": clean_float(na * nb / 2, 2),
            "p_value": 1.0,
            "rank_biserial": 0.0,
            "median_diff": 0.0,
            "interpretation": "Identical constant values in both groups (p = 1.0).",
        }
    res = stats.mannwhitneyu(a_arr, b_arr, alternative="two-sided")
    u_stat = float(res.statistic)
    p_val = float(res.pvalue)
    r_rb = float((2.0 * u_stat) / (na * nb) - 1.0)
    med_diff = float(np.median(a_arr) - np.median(b_arr))
    interp = ("Distributions differ significantly (non-parametric p < 0.05)."
              if p_val < 0.05 else "No statistically significant rank shift (p >= 0.05).")
    return {
        "u_statistic": clean_float(u_stat, 2),
        "p_value": clean_float(p_val, 6),
        "rank_biserial": clean_float(r_rb, 3),
        "median_diff": clean_float(med_diff, 4),
        "interpretation": interp,
    }


def chi_square_test(frame, col_a, col_b, n_boot=500, collapse_top_n=False):
    """Chi-square test of independence between two categorical columns with Cramer's V."""
    if col_a == col_b:
        raise ValueError("Pick two different columns for the Chi-square test.")
    if col_a not in frame.columns or col_b not in frame.columns:
        raise ValueError("Selected column not found in dataset.")
    sub = frame[[col_a, col_b]].dropna().copy()
    if len(sub) < 5:
        raise ValueError("Need at least 5 complete rows for a Chi-square test.")
    s_a = sub[col_a].astype(str)
    s_b = sub[col_b].astype(str)

    if collapse_top_n:
        if s_a.nunique() > 15:
            top_a = set(s_a.value_counts().head(14).index)
            s_a = s_a.where(s_a.isin(top_a), "Other")
        if s_b.nunique() > 15:
            top_b = set(s_b.value_counts().head(14).index)
            s_b = s_b.where(s_b.isin(top_b), "Other")

    if s_a.nunique() < 2 or s_b.nunique() < 2:
        raise ValueError("Both columns need at least 2 distinct categories.")
    if s_a.nunique() > 25 or s_b.nunique() > 25:
        raise ValueError("Columns have too many distinct categories (max 25) for a contingency table.")

    table = pd.crosstab(s_a, s_b)
    chi2, p_val, dof, expected = stats.chi2_contingency(table)
    n_total = int(table.to_numpy().sum())
    min_dim = min(table.shape[0] - 1, table.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / (n_total * min_dim))) if n_total > 0 and min_dim > 0 else 0.0

    v_ci = [None, None]
    if n_boot > 0 and n_total >= 10 and min_dim > 0:
        rng = np.random.default_rng(42)
        codes_a, _ = pd.factorize(s_a)
        codes_b, _ = pd.factorize(s_b)
        na_cat, nb_cat = int(codes_a.max() + 1), int(codes_b.max() + 1)
        flat = codes_a * nb_cat + codes_b
        boot_vs = []
        for _ in range(n_boot):
            idx = rng.integers(0, n_total, size=n_total)
            ct = np.bincount(flat[idx], minlength=na_cat * nb_cat).reshape(na_cat, nb_cat)
            row_s = ct.sum(axis=1) > 0
            col_s = ct.sum(axis=0) > 0
            ct = ct[np.ix_(row_s, col_s)]
            if ct.shape[0] > 1 and ct.shape[1] > 1:
                c2 = stats.chi2_contingency(ct, correction=False)[0]
                md = min(ct.shape[0] - 1, ct.shape[1] - 1)
                boot_vs.append(np.sqrt(c2 / (n_total * md)))
        if len(boot_vs) >= 20:
            v_ci = [clean_float(np.quantile(boot_vs, 0.025), 3), clean_float(np.quantile(boot_vs, 0.975), 3)]

    low_expected = int((expected < 5).sum())
    warning = (f"{low_expected} cells have expected count < 5; p-value may be approximate."
               if low_expected > 0 else None)
    interp = (f"Significant association between '{col_a}' and '{col_b}' (p = {p_val:.3g}, Cramer's V = {cramers_v:.2f})."
              if p_val < 0.05 else
              f"No significant association between '{col_a}' and '{col_b}' (p = {p_val:.3g}).")

    return {
        "col_a": str(col_a),
        "col_b": str(col_b),
        "n": n_total,
        "chi2": clean_float(chi2, 4),
        "p_value": clean_float(p_val, 6),
        "dof": int(dof),
        "cramers_v": clean_float(cramers_v, 3),
        "cramers_v_ci_95": v_ci,
        "row_labels": [str(r) for r in table.index],
        "col_labels": [str(c) for c in table.columns],
        "observed": [[int(v) for v in row] for row in table.to_numpy()],
        "expected": [[clean_float(v, 2) for v in row] for row in expected],
        "warning": warning,
        "interpretation": interp,
    }


def outliers(a, b):
    """Drop points outside 1.5 x IQR in each group and see whether the gap survives."""
    def trim(x):
        q1, q3 = x.quantile([0.25, 0.75])
        spread = 1.5 * (q3 - q1)
        return x[(x >= q1 - spread) & (x <= q3 + spread)]

    before = a.mean() - b.mean()
    ta, tb = trim(a), trim(b)
    after = ta.mean() - tb.mean()
    removed = len(a) + len(b) - len(ta) - len(tb)
    noise = 2 * np.sqrt(a.var() / len(a) + b.var() / len(b))
    text = f"Gap {before:.3g} with all rows, {after:.3g} without {removed} outliers."
    if abs(before) > 0 and (before * after < 0 or abs(after) < 0.5 * abs(before)) \
            and abs(before - after) > 0.5 * noise:
        return _result("Outliers", "fail", 30, text + " A few extreme values drive the result.")
    return _result("Outliers", "pass", 0, text)


def _outliers_multi(series_list):
    def trim(x):
        q1, q3 = x.quantile([0.25, 0.75])
        spread = 1.5 * (q3 - q1)
        return x[(x >= q1 - spread) & (x <= q3 + spread)]

    trimmed = [trim(s) for s in series_list]
    removed = sum(len(s) for s in series_list) - sum(len(t) for t in trimmed)
    if any(len(t) < 2 for t in trimmed):
        return _result("Outliers", "warn", 15, f"Trimming {removed} outliers leaves too few rows to re-test.")
    p_before = float(stats.alexandergovern(*[s.to_numpy(dtype=float) for s in series_list]).pvalue) if all(s.std() > 0 for s in series_list) else 1.0
    p_after = float(stats.alexandergovern(*[t.to_numpy(dtype=float) for t in trimmed]).pvalue) if all(t.std() > 0 for t in trimmed) else 1.0
    text = f"Removed {removed} IQR outliers across {len(series_list)} groups (ANOVA p: {p_before:.3g} -> {p_after:.3g})."
    if p_before < 0.05 and p_after >= 0.05:
        return _result("Outliers", "fail", 30, text + " Significance disappears without extreme values.")
    return _result("Outliers", "pass", 0, text)


def confounding(frame, metric, group, groups):
    """Look for Simpson's paradox: compare A and B inside each level of every other column."""
    g1, g2 = groups
    data = frame.dropna(subset=[metric])
    overall = data.loc[data[group] == g1, metric].mean() - data.loc[data[group] == g2, metric].mean()
    worst = None
    subgroups = {}
    for column in data.columns.drop([metric, group]):
        values = data[column]
        if values.nunique() > MAX_LEVELS:
            if not pd.api.types.is_numeric_dtype(values):
                continue
            values = pd.qcut(values, 4, duplicates="drop")
        gaps, weights, breakdown = [], [], []
        for lvl, part in data.groupby(values, observed=True):
            x = part.loc[part[group] == g1, metric]
            y = part.loc[part[group] == g2, metric]
            if len(x) >= MIN_CELL and len(y) >= MIN_CELL:
                gaps.append(x.mean() - y.mean())
                weights.append(len(x) + len(y))
                breakdown.append({
                    "level": str(lvl),
                    "a_n": int(len(x)),
                    "a_mean": clean_float(x.mean(), 4),
                    "a_ci": _mean_ci(x),
                    "b_n": int(len(y)),
                    "b_mean": clean_float(y.mean(), 4),
                    "b_ci": _mean_ci(y),
                    "gap": clean_float(x.mean() - y.mean(), 4),
                })
        if len(gaps) < 2 or sum(weights) < 0.8 * len(data):
            continue
        adjusted = float(np.average(gaps, weights=weights))
        reversed_share = np.average(np.sign(gaps) == -np.sign(overall), weights=weights)
        if overall * adjusted < 0 and reversed_share > 0.5:
            level, penalty = 2, 50
        elif abs(adjusted) < 0.5 * abs(overall):
            level, penalty = 1, 25
        else:
            continue
        shift = abs(overall - adjusted)
        subgroups[str(column)] = breakdown
        if worst is None or (level, shift) > worst[:2]:
            worst = (level, shift, column, adjusted, penalty)
    if worst is None:
        return _result("Hidden factor", "pass", 0, "No other column reverses or halves the gap."), None, []
    level, _, column, adjusted, penalty = worst
    detail = subgroups.get(str(column), [])
    if level == 2:
        return (_result("Hidden factor", "fail", penalty,
                        f"Simpson's paradox: overall gap is {overall:.3g}, but within levels of "
                        f"'{column}' it is {adjusted:.3g} (direction reverses)."),
                str(column), detail)
    return (_result("Hidden factor", "warn", penalty,
                    f"'{column}' explains much of the gap: {overall:.3g} shrinks to {adjusted:.3g}."),
            str(column), detail)


def _confounding_multi(frame, metric, group, groups):
    """Multi-group confounding check: inspect whether group ranking shifts inside strata."""
    data = frame.dropna(subset=[metric])
    overall_means = {g: float(data.loc[data[group] == g, metric].mean()) for g in groups}
    overall_spread = max(overall_means.values()) - min(overall_means.values())
    if overall_spread == 0:
        return _result("Hidden factor", "pass", 0, "No between-group gap to confound."), None, []

    best_col = None
    best_ratio = 1.0
    best_rows = []
    for column in data.columns.drop([metric, group]):
        values = data[column]
        if values.nunique() > MAX_LEVELS:
            if not pd.api.types.is_numeric_dtype(values):
                continue
            values = pd.qcut(values, 4, duplicates="drop")
        within_spreads, weights, rows = [], [], []
        for lvl, part in data.groupby(values, observed=True):
            means = {}
            counts = {}
            for g in groups:
                sub = part.loc[part[group] == g, metric]
                if len(sub) >= MIN_CELL:
                    means[g] = float(sub.mean())
                    counts[g] = int(len(sub))
            if len(means) >= 2:
                within_spreads.append(max(means.values()) - min(means.values()))
                weights.append(sum(counts.values()))
                rows.append({"level": str(lvl), "means": {g: clean_float(v, 3) for g, v in means.items()}, "counts": counts})
        if len(within_spreads) >= 2 and sum(weights) >= 0.8 * len(data):
            adj_spread = float(np.average(within_spreads, weights=weights))
            ratio = adj_spread / overall_spread
            if ratio < 0.55 and ratio < best_ratio:
                best_ratio = ratio
                best_col = str(column)
                best_rows = rows
    if best_col is None:
        return _result("Hidden factor", "pass", 0, "No other column strongly alters the multi-group spread."), None, []
    return (_result("Hidden factor", "warn", 25,
                    f"'{best_col}' explains much of the multi-group difference (spread shrinks to {best_ratio:.0%})."),
            best_col, best_rows)


def _group_distributions(a_vals, b_vals, bins=14):
    combined = np.concatenate([a_vals, b_vals])
    vmin, vmax = float(combined.min()), float(combined.max())
    if vmin == vmax:
        edges = np.array([vmin - 0.5, vmax + 0.5])
    else:
        n_bins = min(bins, max(5, int(np.sqrt(len(combined) / 2))))
        edges = np.linspace(vmin, vmax, n_bins + 1)
    ca, _ = np.histogram(a_vals, bins=edges)
    cb, _ = np.histogram(b_vals, bins=edges)
    da = ca / max(len(a_vals), 1)
    db = cb / max(len(b_vals), 1)
    ranges = [[round(float(edges[i]), 4), round(float(edges[i + 1]), 4)] for i in range(len(ca))]
    return {
        "ranges": ranges,
        "a_counts": [int(v) for v in ca],
        "b_counts": [int(v) for v in cb],
        "a_density": [round(float(v), 4) for v in da],
        "b_density": [round(float(v), 4) for v in db],
    }


def _covariate_chi_square(frame, metric, group):
    results = []
    for col in frame.columns.drop([metric, group]):
        s = frame[col].dropna()
        if 2 <= s.nunique() <= MAX_LEVELS:
            try:
                res = chi_square_test(frame, group, col, n_boot=0)
                results.append({
                    "column": str(col),
                    "chi2": res["chi2"],
                    "p_value": res["p_value"],
                    "dof": res["dof"],
                    "cramers_v": res["cramers_v"],
                    "imbalanced": bool(res["p_value"] is not None and res["p_value"] < 0.05),
                })
            except ValueError:
                continue
    if results:
        adj = _fdr_adjust([r["p_value"] for r in results])
        for row, p_fdr in zip(results, adj):
            row["p_fdr"] = p_fdr
            row["imbalanced_fdr"] = bool(p_fdr is not None and p_fdr < 0.05)
    return results


def _validate_multi_group(frame, metric, group, groups):
    """Multi-group (3+) validation: Welch/Alexander-Govern ANOVA, Kruskal-Wallis, and Holm post-hoc."""
    series_list = [frame.loc[frame[group] == g, metric].dropna() for g in groups]
    if any(len(s) == 0 for s in series_list):
        raise ValueError("One or more selected groups have no usable values.")
    arrays = [s.to_numpy(dtype=float) for s in series_list]
    if any(len(s) < 2 for s in series_list) or all(s.std() == 0 for s in series_list):
        raise ValueError("Each group needs at least 2 rows and variation to run ANOVA.")

    ag = stats.alexandergovern(*arrays)
    p_anova = float(ag.pvalue)
    f_stat, p_f = stats.f_oneway(*arrays)
    kw_stat, p_kw = stats.kruskal(*arrays)

    all_vals = np.concatenate(arrays)
    grand_mean = float(all_vals.mean())
    ss_between = sum(len(arr) * ((float(arr.mean()) - grand_mean) ** 2) for arr in arrays)
    ss_total = float(np.sum((all_vals - grand_mean) ** 2))
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
    n_total = len(all_vals)
    k = len(arrays)
    eps_sq = float((kw_stat - k + 1) / (n_total - k)) if n_total > k else 0.0
    eps_sq = max(0.0, eps_sq)

    # Bootstrap CI for eta-squared
    rng = np.random.default_rng(42)
    n_boot = 600 if n_total <= 5000 else 300
    boot_etas = []
    for _ in range(n_boot):
        boot_arrs = [arr[rng.integers(0, len(arr), size=len(arr))] for arr in arrays]
        b_all = np.concatenate(boot_arrs)
        gm = b_all.mean()
        ssb = sum(len(a) * ((a.mean() - gm) ** 2) for a in boot_arrs)
        sst = np.sum((b_all - gm) ** 2)
        if sst > 0:
            boot_etas.append(float(ssb / sst))
    eta_ci = ([clean_float(np.quantile(boot_etas, 0.025), 3), clean_float(np.quantile(boot_etas, 0.975), 3)]
              if len(boot_etas) >= 20 else [None, None])

    if p_anova >= 0.05:
        sig_chk = _result("Significance", "fail", 35,
                          f"Welch/Alexander-Govern ANOVA p = {p_anova:.3g}, eta^2 = {eta_sq:.3f}. Group differences could be chance.")
    elif eta_sq < 0.01:
        sig_chk = _result("Significance", "warn", 15,
                          f"Welch ANOVA p = {p_anova:.3g}, but eta^2 = {eta_sq:.3f} (very small effect).")
    else:
        sig_chk = _result("Significance", "pass", 0,
                          f"Welch ANOVA p = {p_anova:.3g}, eta^2 = {eta_sq:.3f} (95% CI [{eta_ci[0]}, {eta_ci[1]}]).")

    # Pairwise post-hoc with Holm-Bonferroni correction
    pairs_raw = []
    for (i, j) in combinations(range(len(groups)), 2):
        a_s, b_s = series_list[i], series_list[j]
        res = stats.ttest_ind(a_s, b_s, equal_var=False)
        ci = res.confidence_interval(confidence_level=0.95)
        pooled = np.sqrt(((len(a_s) - 1) * a_s.var() + (len(b_s) - 1) * b_s.var()) / (len(a_s) + len(b_s) - 2))
        d_val = float((a_s.mean() - b_s.mean()) / pooled) if pooled > 0 else 0.0
        pairs_raw.append({
            "group_a": groups[i],
            "group_b": groups[j],
            "diff_mean": clean_float(a_s.mean() - b_s.mean(), 4),
            "diff_ci_95": [clean_float(ci.low, 4), clean_float(ci.high, 4)],
            "cohens_d": clean_float(d_val, 3),
            "p_raw": clean_float(float(res.pvalue), 6),
        })
    holm_ps = _holm_adjust([p["p_raw"] for p in pairs_raw])
    for row, ph in zip(pairs_raw, holm_ps):
        row["p_holm"] = ph
        row["significant_holm"] = bool(ph is not None and ph < 0.05)

    conf_chk, conf_col, conf_rows = _confounding_multi(frame, metric, group, groups)
    results = [_sample_size_multi(series_list), missing_data(frame, metric, group, groups),
               sig_chk, _outliers_multi(series_list), conf_chk]
    score = max(0, 100 - sum(r["penalty"] for r in results))
    verdict = "Trustworthy" if score >= 80 else "Use with caution" if score >= 55 else "Do not trust yet"
    summary = (f"Compared {len(groups)} groups on {metric} (ANOVA p = {p_anova:.3g}, eta^2 = {eta_sq:.2f}). "
               f"Trust score {score}/100: {verdict.lower()}.")

    group_stats_list = []
    boxplots = []
    for g, s, arr in zip(groups, series_list, arrays):
        group_stats_list.append({
            "label": g,
            "n": int(len(s)),
            "mean": clean_float(s.mean(), 4),
            "std": clean_float(s.std(ddof=1), 4),
            "mean_ci_95": _mean_ci(s),
            "median": clean_float(s.median(), 4),
            "median_ci_95": _bootstrap_single_median_ci(arr),
            "q25": clean_float(s.quantile(0.25), 4),
            "q75": clean_float(s.quantile(0.75), 4),
        })
        boxplots.append({"label": g, "box": _boxplot_stats(arr)})

    return {
        "mode": "multi_group",
        "score": score,
        "verdict": verdict,
        "summary": summary,
        "metric": str(metric),
        "group": str(group),
        "groups": groups,
        "p_value": clean_float(p_anova, 8),
        "effect_size": clean_float(eta_sq, 4),
        "effect_size_name": "eta_squared",
        "effect_size_ci_95": eta_ci,
        "anova": {
            "alexander_govern_stat": clean_float(ag.statistic, 4),
            "welch_p_value": clean_float(p_anova, 8),
            "f_statistic": clean_float(f_stat, 4),
            "f_p_value": clean_float(p_f, 8),
            "eta_squared": clean_float(eta_sq, 4),
            "eta_squared_ci_95": eta_ci,
        },
        "kruskal_wallis": {
            "h_statistic": clean_float(kw_stat, 4),
            "p_value": clean_float(p_kw, 8),
            "epsilon_squared": clean_float(eps_sq, 4),
            "interpretation": ("Group medians differ significantly (Kruskal-Wallis p < 0.05)."
                               if p_kw < 0.05 else "No significant rank shift across groups (p >= 0.05)."),
        },
        "pairwise_posthoc": pairs_raw,
        "checks": results,
        "group_stats_list": group_stats_list,
        "chi_square_covariates": _covariate_chi_square(frame, metric, group),
        "confounder_column": conf_col,
        "confounder_multi_breakdown": conf_rows,
        "datetime_warning": _datetime_independence_note(frame, metric),
        "charts": {"multi_boxplots": boxplots},
    }


def validate(frame, metric, group, groups, group_mode="exact"):
    """Run validation checks comparing 2 or more groups on a numeric metric."""
    if metric == group:
        raise ValueError("Metric and group column must be different.")
    if metric not in frame.columns:
        raise ValueError(f"Metric column '{metric}' not found.")
    if not pd.api.types.is_numeric_dtype(frame[metric]) or pd.api.types.is_bool_dtype(frame[metric]):
        raise ValueError(f"'{metric}' is not numeric.")

    frame = prepare_group_column(frame, group, group_mode=group_mode)
    if groups is None or groups == ["__ALL__"]:
        clean_groups = [str(g) for g in frame[group].dropna().value_counts().head(10).index]
    else:
        clean_groups = list(dict.fromkeys(str(g) for g in groups if str(g) != ""))
    if len(clean_groups) < 2:
        raise ValueError("Pick at least two different groups.")
    if len(clean_groups) > 12:
        raise ValueError("Select at most 12 groups at once.")

    frame = frame[frame[group].isin(clean_groups).fillna(False)]
    frame[metric] = frame[metric].astype(float).replace([np.inf, -np.inf], np.nan)

    if len(clean_groups) >= 3:
        return _validate_multi_group(frame, metric, group, clean_groups)

    g1, g2 = clean_groups
    a = frame.loc[frame[group] == g1, metric].dropna()
    b = frame.loc[frame[group] == g2, metric].dropna()
    if len(a) == 0 or len(b) == 0:
        raise ValueError("One of the groups has no usable values.")

    test, p, d, diff_ci, d_ci = significance(a, b)
    conf_result, conf_col, conf_breakdown = confounding(frame, metric, group, [g1, g2])
    results = [sample_size(a, b), missing_data(frame, metric, group, [g1, g2]), test,
               outliers(a, b), conf_result]
    score = max(0, 100 - sum(r["penalty"] for r in results))
    verdict = "Trustworthy" if score >= 80 else "Use with caution" if score >= 55 else "Do not trust yet"
    summary = (f"Average {metric} is {a.mean():.4g} for {g1} and {b.mean():.4g} for {g2}. "
               f"Trust score {score}/100: {verdict.lower()}.")

    a_arr, b_arr = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    boot = _bootstrap_cis(a_arr, b_arr)
    mw = mann_whitney_test(a, b)
    cov_chi = _covariate_chi_square(frame, metric, group)

    group_stats = {
        "a": {
            "label": g1,
            "n": int(len(a)),
            "mean": clean_float(a.mean(), 4),
            "std": clean_float(a.std(ddof=1) if len(a) > 1 else 0.0, 4),
            "mean_ci_95": _mean_ci(a),
            "median": clean_float(a.median(), 4),
            "median_ci_95": boot["a_median_ci_95"],
            "q25": clean_float(a.quantile(0.25), 4),
            "q75": clean_float(a.quantile(0.75), 4),
        },
        "b": {
            "label": g2,
            "n": int(len(b)),
            "mean": clean_float(b.mean(), 4),
            "std": clean_float(b.std(ddof=1) if len(b) > 1 else 0.0, 4),
            "mean_ci_95": _mean_ci(b),
            "median": clean_float(b.median(), 4),
            "median_ci_95": boot["b_median_ci_95"],
            "q25": clean_float(b.quantile(0.25), 4),
            "q75": clean_float(b.quantile(0.75), 4),
        },
    }

    return {
        "mode": "two_group",
        "score": score,
        "verdict": verdict,
        "summary": summary,
        "metric": str(metric),
        "group": str(group),
        "groups": [g1, g2],
        "p_value": clean_float(p, 8),
        "effect_size": clean_float(d, 4),
        "effect_size_name": "cohens_d",
        "diff_mean": clean_float(a.mean() - b.mean(), 4),
        "diff_ci_95": diff_ci,
        "effect_size_ci_95": d_ci,
        "checks": results,
        "group_stats": group_stats,
        "mann_whitney": mw,
        "bootstrap": boot,
        "chi_square_covariates": cov_chi,
        "confounder_column": conf_col,
        "confounder_breakdown": conf_breakdown,
        "datetime_warning": _datetime_independence_note(frame, metric),
        "charts": {
            "distributions": _group_distributions(a_arr, b_arr),
            "boxplots": {
                "a": _boxplot_stats(a_arr),
                "b": _boxplot_stats(b_arr),
            },
        },
    }


def validate_proportions(frame, metric, group, groups, positive_label=None, group_mode="exact"):
    """Validate conversion / binary rate differences across 2 or more groups."""
    if metric == group:
        raise ValueError("Target metric and group column must be different.")
    df = prepare_group_column(frame, group, group_mode=group_mode)
    if groups is None or groups == ["__ALL__"]:
        clean_groups = [str(g) for g in df[group].dropna().value_counts().head(10).index]
    else:
        clean_groups = list(dict.fromkeys(str(g) for g in groups if str(g) != ""))
    if len(clean_groups) < 2:
        raise ValueError("Pick at least two different groups.")
    df = df[df[group].isin(clean_groups).fillna(False)].copy()

    non_null = df[metric].dropna()
    uniq = sorted(non_null.astype(str).unique().tolist())
    if len(uniq) != 2:
        raise ValueError(f"'{metric}' must have exactly 2 distinct non-null values for proportion testing (found {len(uniq)}).")

    pos = str(positive_label) if positive_label is not None and str(positive_label) in uniq else (
        "1" if "1" in uniq else "True" if "True" in uniq else "true" if "true" in uniq else
        "yes" if "yes" in uniq else uniq[-1]
    )
    df["_is_pos"] = df[metric].map(lambda v: np.nan if pd.isna(v) else (1.0 if str(v) == pos else 0.0))

    group_rates = []
    counts_table = []
    for g in clean_groups:
        sub = df.loc[df[group] == g, "_is_pos"].dropna()
        n = int(len(sub))
        if n == 0:
            raise ValueError(f"Group '{g}' has no valid observations.")
        succ = int(sub.sum())
        rate = succ / n
        group_rates.append({
            "label": g,
            "n": n,
            "successes": succ,
            "rate": clean_float(rate, 4),
            "rate_ci_95": _wilson_ci(succ, n),
        })
        counts_table.append([succ, n - succ])

    chi2, p_val, dof, _ = stats.chi2_contingency(counts_table, correction=False)
    n_tot = sum(r["n"] for r in group_rates)
    cramers_v = float(np.sqrt(chi2 / max(n_tot, 1)))

    # Checks
    min_n = min(r["n"] for r in group_rates)
    sz_chk = (_result("Sample size", "fail", 35, f"Smallest group has only {min_n} rows.") if min_n < 10
              else _result("Sample size", "warn", 15, f"Smallest group has {min_n} rows (under 30).") if min_n < 30
              else _result("Sample size", "pass", 0, f"Smallest group has {min_n} rows."))
    miss_chk = missing_data(df, "_is_pos", group, clean_groups)
    sig_chk = (_result("Significance", "fail", 35, f"Chi-square p = {p_val:.3g}, Cramer's V = {cramers_v:.3f}. Rate difference could be chance.")
               if p_val >= 0.05
               else _result("Significance", "warn", 15, f"Chi-square p = {p_val:.3g}, but effect size is tiny (V = {cramers_v:.3f}).")
               if cramers_v < 0.05
               else _result("Significance", "pass", 0, f"Chi-square p = {p_val:.3g}, Cramer's V = {cramers_v:.3f}."))

    # Confounding on binary 0/1 outcome
    if len(clean_groups) == 2:
        conf_chk, conf_col, conf_rows = confounding(df.drop(columns=[metric]).rename(columns={"_is_pos": metric}), metric, group, clean_groups)
    else:
        conf_chk, conf_col, conf_rows = _confounding_multi(df.drop(columns=[metric]).rename(columns={"_is_pos": metric}), metric, group, clean_groups)

    checks = [sz_chk, miss_chk, sig_chk, conf_chk]
    score = max(0, 100 - sum(c["penalty"] for c in checks))
    verdict = "Trustworthy" if score >= 80 else "Use with caution" if score >= 55 else "Do not trust yet"

    two_group_extra = None
    if len(group_rates) == 2:
        r1, r2 = group_rates[0], group_rates[1]
        p1, p2 = r1["rate"], r2["rate"]
        diff = p1 - p2
        se_diff = np.sqrt((p1 * (1 - p1)) / r1["n"] + (p2 * (1 - p2)) / r2["n"])
        diff_ci = [clean_float(diff - 1.96 * se_diff, 4), clean_float(diff + 1.96 * se_diff, 4)]
        rel_lift = ((p1 - p2) / p2 * 100.0) if p2 > 0 else None
        a_c, b_c = r1["successes"], r1["n"] - r1["successes"]
        c_c, d_c = r2["successes"], r2["n"] - r2["successes"]
        odds_ratio = ((a_c + 0.5) * (d_c + 0.5)) / ((b_c + 0.5) * (c_c + 0.5))
        two_group_extra = {
            "rate_diff": clean_float(diff, 4),
            "rate_diff_ci_95": diff_ci,
            "relative_lift_pct": clean_float(rel_lift, 2),
            "odds_ratio": clean_float(odds_ratio, 3),
        }

    summary = (f"Positive rate ('{metric}' = '{pos}') ranges from {min(r['rate'] for r in group_rates):.1%} "
               f"to {max(r['rate'] for r in group_rates):.1%}. Trust score {score}/100: {verdict.lower()}.")

    return {
        "mode": "proportions",
        "score": score,
        "verdict": verdict,
        "summary": summary,
        "metric": str(metric),
        "positive_label": pos,
        "group": str(group),
        "groups": clean_groups,
        "p_value": clean_float(p_val, 8),
        "chi2": clean_float(chi2, 4),
        "dof": int(dof),
        "effect_size": clean_float(cramers_v, 4),
        "effect_size_name": "cramers_v",
        "group_rates": group_rates,
        "two_group_metrics": two_group_extra,
        "checks": checks,
        "confounder_column": conf_col,
        "confounder_breakdown": conf_rows if len(clean_groups) == 2 else [],
        "confounder_multi_breakdown": conf_rows if len(clean_groups) > 2 else [],
    }


def validate_paired(frame, col_a, col_b):
    """Compare two paired numeric columns on the same rows (e.g. before vs after)."""
    if col_a == col_b:
        raise ValueError("Pick two different numeric columns for paired comparison.")
    if col_a not in frame.columns or col_b not in frame.columns:
        raise ValueError("Selected column not found in dataset.")
    if not pd.api.types.is_numeric_dtype(frame[col_a]) or not pd.api.types.is_numeric_dtype(frame[col_b]):
        raise ValueError("Both paired columns must be numeric.")

    pair_df = frame[[col_a, col_b]].astype(float).replace([np.inf, -np.inf], np.nan)
    missing_pairs = int(pair_df.isna().any(axis=1).sum())
    total_rows = len(pair_df)
    clean_df = pair_df.dropna()
    n = int(len(clean_df))
    if n < 3:
        raise ValueError("Need at least 3 complete paired rows.")

    a_arr = clean_df[col_a].to_numpy(dtype=float)
    b_arr = clean_df[col_b].to_numpy(dtype=float)
    diffs = a_arr - b_arr
    mean_diff = float(diffs.mean())
    std_diff = float(diffs.std(ddof=1))

    if std_diff == 0:
        p_t, dz, diff_ci = 1.0, 0.0, [clean_float(mean_diff, 4), clean_float(mean_diff, 4)]
        p_wilcox = 1.0
        w_stat = 0.0
    else:
        t_res = stats.ttest_rel(a_arr, b_arr)
        p_t = float(t_res.pvalue)
        ci = t_res.confidence_interval(confidence_level=0.95)
        diff_ci = [clean_float(ci.low, 4), clean_float(ci.high, 4)]
        dz = float(mean_diff / std_diff)
        non_zero = diffs[diffs != 0]
        if len(non_zero) >= 1:
            w_res = stats.wilcoxon(non_zero)
            w_stat, p_wilcox = float(w_res.statistic), float(w_res.pvalue)
        else:
            w_stat, p_wilcox = 0.0, 1.0

    # Bootstrap CI on paired differences
    rng = np.random.default_rng(42)
    n_boot = 2000 if n <= 6000 else 1000
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diffs[idx]
    boot_mean_ci = [clean_float(np.quantile(boot_diffs.mean(axis=1), 0.025), 4),
                    clean_float(np.quantile(boot_diffs.mean(axis=1), 0.975), 4)]
    boot_med_ci = [clean_float(np.quantile(np.median(boot_diffs, axis=1), 0.025), 4),
                   clean_float(np.quantile(np.median(boot_diffs, axis=1), 0.975), 4)]

    # Checks
    sz_chk = (_result("Sample size", "fail", 35, f"Only {n} complete pairs.") if n < 10
              else _result("Sample size", "warn", 15, f"Only {n} complete pairs (under 30).") if n < 30
              else _result("Sample size", "pass", 0, f"{n} complete pairs."))
    miss_rate = missing_pairs / max(total_rows, 1)
    miss_chk = (_result("Missing data", "warn", 15, f"{miss_rate:.0%} of rows have missing values in the pair.")
                if miss_rate > 0.20 else _result("Missing data", "pass", 0, f"{miss_rate:.0%} incomplete pairs."))
    sig_chk = (_result("Significance", "fail", 35, f"Paired t-test p = {p_t:.3g}, dz = {dz:.2f}. Difference could be chance.")
               if p_t >= 0.05
               else _result("Significance", "warn", 15, f"Paired t-test p = {p_t:.3g}, but effect dz = {dz:.2f} is small.")
               if abs(dz) < 0.2
               else _result("Significance", "pass", 0, f"Paired t-test p = {p_t:.3g}, dz = {dz:.2f}, 95% CI [{diff_ci[0]}, {diff_ci[1]}]."))

    q1, q3 = np.quantile(diffs, [0.25, 0.75])
    iqr = q3 - q1
    inlier_diffs = diffs[(diffs >= q1 - 1.5 * iqr) & (diffs <= q3 + 1.5 * iqr)]
    removed = n - len(inlier_diffs)
    after_diff = float(inlier_diffs.mean()) if len(inlier_diffs) else mean_diff
    noise = 2 * (std_diff / np.sqrt(n)) if n > 0 else 0
    if abs(mean_diff) > 0 and (mean_diff * after_diff < 0 or abs(after_diff) < 0.5 * abs(mean_diff)) and abs(mean_diff - after_diff) > 0.5 * noise:
        out_chk = _result("Outliers", "fail", 30, f"Mean diff {mean_diff:.3g} shifts to {after_diff:.3g} after removing {removed} outlier pairs.")
    else:
        out_chk = _result("Outliers", "pass", 0, f"Mean diff {mean_diff:.3g} vs {after_diff:.3g} without {removed} outlier pairs.")

    checks = [sz_chk, miss_chk, sig_chk, out_chk]
    score = max(0, 100 - sum(c["penalty"] for c in checks))
    verdict = "Trustworthy" if score >= 80 else "Use with caution" if score >= 55 else "Do not trust yet"
    summary = f"Paired mean difference ({col_a} - {col_b}) is {mean_diff:.4g} (p = {p_t:.3g}). Trust score {score}/100: {verdict.lower()}."

    return {
        "mode": "paired",
        "score": score,
        "verdict": verdict,
        "summary": summary,
        "col_a": str(col_a),
        "col_b": str(col_b),
        "n_pairs": n,
        "p_value": clean_float(p_t, 8),
        "effect_size": clean_float(dz, 4),
        "effect_size_name": "cohens_dz",
        "mean_diff": clean_float(mean_diff, 4),
        "diff_ci_95": diff_ci,
        "median_diff": clean_float(np.median(diffs), 4),
        "wilcoxon": {"statistic": clean_float(w_stat, 2), "p_value": clean_float(p_wilcox, 8)},
        "bootstrap": {
            "n_resamples": int(n_boot),
            "mean_diff_ci_95": boot_mean_ci,
            "median_diff_ci_95": boot_med_ci,
        },
        "a_stats": {"label": str(col_a), "mean": clean_float(a_arr.mean(), 4), "mean_ci_95": _mean_ci(pd.Series(a_arr))},
        "b_stats": {"label": str(col_b), "mean": clean_float(b_arr.mean(), 4), "mean_ci_95": _mean_ci(pd.Series(b_arr))},
        "checks": checks,
        "diff_boxplot": _boxplot_stats(diffs),
    }
