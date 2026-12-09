"""Multi-format dataset loading, upload-once LRU cache, cleaning, and schema helpers."""
import csv
import io
import json
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet", ".json"}
_CACHE_LOCK = threading.Lock()
_CACHE = OrderedDict()  # (identity, dataset_id) -> {"frame": df, "name": str, "bytes": int}
MAX_CACHED_DATASETS = 12
MAX_CACHE_BYTES = 450 * 1024 * 1024


def _clean_cell(val):
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if not np.isfinite(f) else round(f, 6)
    if isinstance(val, (pd.Timestamp,)):
        return val.isoformat()
    return str(val)


def is_datetime_series(series):
    """Heuristic check whether an object/string series represents dates/timestamps."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    sample = series.dropna().astype(str).head(40)
    if len(sample) < 3:
        return False
    # Require at least one separator typical of dates so plain words aren't misread.
    if not sample.str.contains(r"[-/:T]", regex=True).any():
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    except Exception:
        return False
    return float(parsed.notna().mean()) >= 0.80


def _read_csv_bytes(raw_bytes, sep=None):
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    last_err = None
    for enc in encodings:
        try:
            text = raw_bytes.decode(enc)
        except UnicodeDecodeError as err:
            last_err = err
            continue
        detected_sep = sep
        if detected_sep is None:
            sample = "\n".join(text.splitlines()[:10])
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                detected_sep = dialect.delimiter
            except csv.Error:
                detected_sep = ","
        try:
            df = pd.read_csv(io.StringIO(text), sep=detected_sep)
            if len(df.columns) >= 1:
                return df
        except Exception as err:
            last_err = err
    raise ValueError(f"Could not parse text/CSV file: {last_err}")


def load_uploaded_file(file_storage):
    """Read an uploaded Werkzeug FileStorage across CSV, TSV, Excel, Parquet, or JSON."""
    filename = file_storage.filename or "dataset.csv"
    ext = Path(filename).suffix.lower()
    raw = file_storage.read()
    if not raw:
        raise ValueError("Uploaded file is empty.")

    if ext in ("", ".csv", ".txt"):
        return _read_csv_bytes(raw), filename
    if ext == ".tsv":
        return _read_csv_bytes(raw, sep="\t"), filename
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(io.BytesIO(raw)), filename
    if ext == ".parquet":
        return pd.read_parquet(io.BytesIO(raw)), filename
    if ext == ".json":
        text = raw.decode("utf-8-sig", errors="replace").strip()
        try:
            return pd.read_json(io.StringIO(text)), filename
        except ValueError:
            return pd.read_json(io.StringIO(text), lines=True), filename
    raise ValueError(f"Unsupported file format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.")


def cache_dataset(identity, frame, name):
    """Store a DataFrame in the bounded LRU cache and return its dataset_id."""
    key_id = uuid.uuid4().hex[:12]
    est_bytes = int(frame.memory_usage(deep=True).sum()) if len(frame) else 0
    with _CACHE_LOCK:
        _CACHE[(identity, key_id)] = {"frame": frame, "name": name, "bytes": est_bytes}
        while len(_CACHE) > MAX_CACHED_DATASETS or sum(v["bytes"] for v in _CACHE.values()) > MAX_CACHE_BYTES:
            if len(_CACHE) <= 1:
                break
            _CACHE.popitem(last=False)
    return key_id


def get_cached_dataset(identity, dataset_id):
    """Fetch a cached DataFrame by identity + dataset_id."""
    with _CACHE_LOCK:
        item = _CACHE.get((identity, dataset_id))
        if item is None:
            return None, None
        _CACHE.move_to_end((identity, dataset_id))
        return item["frame"].copy(), item["name"]


def parse_cleaning_options(raw):
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def apply_cleaning(frame, options=None):
    """Apply optional user-configured cleaning transforms and return (df, actions_log)."""
    if not options:
        return frame, []
    df = frame.copy()
    actions = []

    drop_cols = [c for c in (options.get("drop_columns") or []) if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
        actions.append(f"Dropped {len(drop_cols)} column(s): {', '.join(map(str, drop_cols))}")

    if options.get("deduplicate"):
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed:
            actions.append(f"Removed {removed} duplicate row(s)")

    if options.get("dropna"):
        before = len(df)
        df = df.dropna()
        removed = before - len(df)
        if removed:
            actions.append(f"Removed {removed} row(s) with missing values")

    outlier_mode = options.get("outlier_mode") or "none"
    if outlier_mode in ("winsorize", "iqr_trim"):
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
        if outlier_mode == "winsorize":
            clipped_cols = 0
            for c in num_cols:
                s = df[c].astype(float)
                valid = s.dropna()
                if len(valid) < 4:
                    continue
                q1, q3 = valid.quantile([0.25, 0.75])
                iqr = q3 - q1
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                if ((valid < low) | (valid > high)).any():
                    df[c] = s.clip(lower=low, upper=high)
                    clipped_cols += 1
            if clipped_cols:
                actions.append(f"Winsorized 1.5xIQR outliers in {clipped_cols} numeric column(s)")
        elif outlier_mode == "iqr_trim":
            mask = pd.Series(True, index=df.index)
            for c in num_cols:
                s = df[c].astype(float)
                valid = s.dropna()
                if len(valid) < 4:
                    continue
                q1, q3 = valid.quantile([0.25, 0.75])
                iqr = q3 - q1
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                mask &= s.isna() | ((s >= low) & (s <= high))
            removed = int((~mask).sum())
            if removed:
                df = df[mask]
                actions.append(f"Trimmed {removed} outlier row(s) outside 1.5xIQR")

    if len(df) == 0:
        raise ValueError("No rows remain after applying cleaning filters.")
    if len(df.columns) == 0:
        raise ValueError("No columns remain after dropping columns.")
    return df, actions


def describe_columns(frame):
    """Describe column types, unique values, and grouping capabilities."""
    cols = []
    n_rows = max(len(frame), 1)
    for c in frame.columns:
        s = frame[c]
        is_num = bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))
        is_dt = is_datetime_series(s)
        n_uniq = int(s.dropna().nunique())
        is_binary = (n_uniq == 2)
        if n_uniq <= 30:
            vals = sorted(map(str, s.dropna().unique()))
        else:
            # Provide top 10 values for high-cardinality columns so they remain inspectable.
            vals = [str(v) for v in s.dropna().astype(str).value_counts().head(10).index]
        cols.append({
            "name": str(c),
            "numeric": is_num,
            "binary": is_binary,
            "datetime": is_dt,
            "unique_count": n_uniq,
            "missing_pct": round(100.0 * int(s.isna().sum()) / n_rows, 2),
            "values": vals,
            "high_cardinality": n_uniq > 30,
        })
    return cols


def preview_rows(frame, limit=25):
    """Return a JSON-safe preview of the top rows of a DataFrame."""
    head = frame.head(limit)
    return {
        "columns": [str(c) for c in head.columns],
        "rows": [[_clean_cell(v) for v in row] for row in head.itertuples(index=False, name=None)],
        "shown": int(len(head)),
        "total_rows": int(len(frame)),
    }
