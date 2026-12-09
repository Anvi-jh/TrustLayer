"""Dataset profiling, outlier analysis, distributions, and correlation matrices."""
import numpy as np
import pandas as pd

from .data_io import is_datetime_series, preview_rows


def clean_float(value, digits=None):
    """Convert numpy/pandas scalars to JSON-safe Python floats or None."""
    if value is None or pd.isna(value):
        return None
    val = float(value)
    if not np.isfinite(val):
        return None
    return round(val, digits) if digits is not None else val


def _is_numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _histogram(values, bins=14):
    if len(values) == 0:
        return {"counts": [], "edges": [], "ranges": []}
    vmin, vmax = float(values.min()), float(values.max())
    if vmin == vmax:
        return {
            "counts": [int(len(values))],
            "edges": [vmin - 0.5, vmax + 0.5],
            "ranges": [[round(vmin, 4), round(vmax, 4)]],
        }
    counts, edges = np.histogram(values, bins=min(bins, max(4, int(np.sqrt(len(values))))))
    ranges = [[round(float(edges[i]), 4), round(float(edges[i + 1]), 4)] for i in range(len(counts))]
    return {
        "counts": [int(c) for c in counts],
        "edges": [round(float(e), 4) for e in edges],
        "ranges": ranges,
    }


def _boxplot_stats(values):
    if len(values) == 0:
        return None
    q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    inliers = values[(values >= lower_fence) & (values <= upper_fence)]
    outlier_vals = values[(values < lower_fence) | (values > upper_fence)]
    whisker_low = float(inliers.min()) if len(inliers) else float(values.min())
    whisker_high = float(inliers.max()) if len(inliers) else float(values.max())
    sampled_outliers = outlier_vals
    if len(sampled_outliers) > 100:
        # Keep the most extreme points evenly so huge datasets stay responsive.
        idx = np.linspace(0, len(sampled_outliers) - 1, 100, dtype=int)
        sampled_outliers = np.sort(sampled_outliers)[idx]
    return {
        "min": clean_float(values.min(), 4),
        "q25": clean_float(q1, 4),
        "median": clean_float(med, 4),
        "q75": clean_float(q3, 4),
        "max": clean_float(values.max(), 4),
        "whisker_low": clean_float(whisker_low, 4),
        "whisker_high": clean_float(whisker_high, 4),
        "lower_fence": clean_float(lower_fence, 4),
        "upper_fence": clean_float(upper_fence, 4),
        "outliers": [clean_float(v, 4) for v in sampled_outliers],
    }


def profile_dataset(frame):
    """Compute dataset overview, column summaries, outlier stats, and correlations."""
    if frame is None or len(frame.columns) == 0:
        raise ValueError("Dataset has no columns.")

    n_rows, n_cols = int(len(frame)), int(len(frame.columns))
    total_cells = max(n_rows * n_cols, 1)
    missing_cells = int(frame.isna().sum().sum())
    missing_pct = round(100.0 * missing_cells / total_cells, 2)
    complete_rows = int(frame.dropna().shape[0]) if n_rows else 0
    complete_rows_pct = round(100.0 * complete_rows / max(n_rows, 1), 2)
    duplicate_rows = int(frame.duplicated().sum()) if n_rows else 0
    duplicate_pct = round(100.0 * duplicate_rows / max(n_rows, 1), 2)

    numeric_summary = []
    categorical_summary = []
    outlier_distribution = []
    outlier_row_mask = pd.Series(False, index=frame.index)
    numeric_cols = []

    for col in frame.columns:
        col_name = str(col)
        s = frame[col]
        col_missing = int(s.isna().sum())
        col_missing_pct = round(100.0 * col_missing / max(n_rows, 1), 2)
        non_null = s.dropna()
        n_valid = int(len(non_null))
        n_unique = int(non_null.nunique())

        if _is_numeric(s):
            numeric_cols.append(col)
            vals = non_null.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
            if len(vals):
                arr = vals.to_numpy(dtype=float)
                box = _boxplot_stats(arr)
                q1, med, q3 = np.quantile(arr, [0.25, 0.5, 0.75])
                iqr = float(q3 - q1)
                low_f, high_f = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
                col_outlier_mask = (s.astype(float) < low_f) | (s.astype(float) > high_f)
                col_outlier_mask = col_outlier_mask.fillna(False)
                outlier_row_mask = outlier_row_mask | col_outlier_mask
                outlier_count = int(col_outlier_mask.sum())
                outlier_pct = round(100.0 * outlier_count / max(len(arr), 1), 2)
                skew = clean_float(vals.skew(), 3) if len(vals) > 2 and vals.std() > 0 else 0.0
                summary_item = {
                    "column": col_name,
                    "count": n_valid,
                    "missing": col_missing,
                    "missing_pct": col_missing_pct,
                    "unique": n_unique,
                    "mean": clean_float(arr.mean(), 4),
                    "std": clean_float(arr.std(ddof=1) if len(arr) > 1 else 0.0, 4),
                    "min": clean_float(arr.min(), 4),
                    "q25": clean_float(q1, 4),
                    "median": clean_float(med, 4),
                    "q75": clean_float(q3, 4),
                    "max": clean_float(arr.max(), 4),
                    "iqr": clean_float(iqr, 4),
                    "lower_fence": clean_float(low_f, 4),
                    "upper_fence": clean_float(high_f, 4),
                    "outlier_count": outlier_count,
                    "outlier_pct": outlier_pct,
                    "skewness": skew,
                    "histogram": _histogram(arr),
                    "boxplot": box,
                }
            else:
                outlier_count, outlier_pct = 0, 0.0
                summary_item = {
                    "column": col_name,
                    "count": 0,
                    "missing": col_missing,
                    "missing_pct": col_missing_pct,
                    "unique": 0,
                    "mean": None,
                    "std": None,
                    "min": None,
                    "q25": None,
                    "median": None,
                    "q75": None,
                    "max": None,
                    "iqr": None,
                    "lower_fence": None,
                    "upper_fence": None,
                    "outlier_count": 0,
                    "outlier_pct": 0.0,
                    "skewness": None,
                    "histogram": {"counts": [], "edges": [], "ranges": []},
                    "boxplot": None,
                }
            numeric_summary.append(summary_item)
            outlier_distribution.append({
                "column": col_name,
                "outlier_count": outlier_count,
                "outlier_pct": outlier_pct,
                "lower_fence": summary_item["lower_fence"],
                "upper_fence": summary_item["upper_fence"],
            })
        else:
            vc = non_null.astype(str).value_counts()
            top_val = str(vc.index[0]) if len(vc) else None
            top_count = int(vc.iloc[0]) if len(vc) else 0
            top_pct = round(100.0 * top_count / max(n_valid, 1), 2) if n_valid else 0.0
            top_values = [
                {"value": str(k), "count": int(v), "pct": round(100.0 * int(v) / max(n_valid, 1), 2)}
                for k, v in vc.head(8).items()
            ]
            if len(vc) > 8:
                other_count = int(vc.iloc[8:].sum())
                top_values.append({
                    "value": f"Other ({len(vc) - 8} more)",
                    "count": other_count,
                    "pct": round(100.0 * other_count / max(n_valid, 1), 2),
                })
            categorical_summary.append({
                "column": col_name,
                "count": n_valid,
                "missing": col_missing,
                "missing_pct": col_missing_pct,
                "unique": n_unique,
                "top_value": top_val,
                "top_count": top_count,
                "top_pct": top_pct,
                "top_values": top_values,
            })

    outlier_distribution.sort(key=lambda item: item["outlier_pct"], reverse=True)
    rows_with_outliers = int(outlier_row_mask.sum()) if n_rows else 0

    corr_cols = [c for c in numeric_cols if frame[c].dropna().nunique() > 1][:12]
    correlation = {"columns": [str(c) for c in corr_cols], "pearson": [], "spearman": []}
    if len(corr_cols) >= 2:
        num_df = frame[corr_cols].astype(float).replace([np.inf, -np.inf], np.nan)
        p_mat = num_df.corr(method="pearson")
        s_mat = num_df.corr(method="spearman")
        correlation["pearson"] = [
            [clean_float(p_mat.iloc[i, j], 3) for j in range(len(corr_cols))]
            for i in range(len(corr_cols))
        ]
        correlation["spearman"] = [
            [clean_float(s_mat.iloc[i, j], 3) for j in range(len(corr_cols))]
            for i in range(len(corr_cols))
        ]

    missing_by_column = sorted(
        [
            {"column": item["column"], "missing": item["missing"], "missing_pct": item["missing_pct"]}
            for item in (numeric_summary + categorical_summary)
        ],
        key=lambda x: x["missing_pct"],
        reverse=True,
    )

    datetime_summary = []
    for col in frame.columns:
        s = frame[col]
        if is_datetime_series(s):
            parsed = pd.to_datetime(s, errors="coerce", format="mixed").dropna()
            if len(parsed):
                span_days = float((parsed.max() - parsed.min()).total_seconds() / 86400.0)
                datetime_summary.append({
                    "column": str(col),
                    "valid": int(len(parsed)),
                    "missing": int(s.isna().sum()),
                    "min_date": parsed.min().isoformat(),
                    "max_date": parsed.max().isoformat(),
                    "span_days": round(span_days, 2),
                })

    return {
        "overview": {
            "rows": n_rows,
            "columns": n_cols,
            "missing_cells": missing_cells,
            "total_cells": total_cells,
            "missing_pct": missing_pct,
            "complete_rows": complete_rows,
            "complete_rows_pct": complete_rows_pct,
            "duplicate_rows": duplicate_rows,
            "duplicate_pct": duplicate_pct,
            "numeric_columns": len(numeric_summary),
            "categorical_columns": len(categorical_summary),
            "datetime_columns": len(datetime_summary),
            "total_outliers": sum(item["outlier_count"] for item in outlier_distribution),
            "rows_with_outliers": rows_with_outliers,
            "rows_with_outliers_pct": round(100.0 * rows_with_outliers / max(n_rows, 1), 2),
        },
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "datetime_summary": datetime_summary,
        "outlier_distribution": outlier_distribution,
        "missing_by_column": missing_by_column,
        "correlation": correlation,
        "preview": preview_rows(frame, limit=20),
    }
