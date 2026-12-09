"""Predict a chosen column, compare against a naive baseline, explain what matters."""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    get_scorer,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .data_io import is_datetime_series
from .profile import clean_float

MAX_ROWS = 20000
SUSPICIOUS_NAME_RE = re.compile(
    r"(target|label|answer|leak|outcome|future|copy|ground_truth|actual|pred|result)",
    re.IGNORECASE,
)


def _prepare(numeric, categorical):
    return ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("code", OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False))]),
         categorical),
    ])


def _prepare_features(data, target, exclude_columns=None):
    excluded = {str(c) for c in (exclude_columns or [])}
    X = data.drop(columns=[target]).copy()
    notes, numeric, categorical = [], [], []
    for col in X.columns:
        if str(col) in excluded:
            notes.append(f"Excluded '{col}' by user for leakage investigation.")
            continue
        s = X[col]
        if s.nunique() <= 1:
            notes.append(f"Dropped '{col}': constant or empty.")
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            if pd.api.types.is_integer_dtype(s) and s.nunique() == len(s):
                notes.append(f"Dropped '{col}': looks like an ID.")
            else:
                numeric.append(col)
        elif is_datetime_series(s):
            parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            X[f"{col}_year"] = parsed.dt.year.astype(float)
            X[f"{col}_month"] = parsed.dt.month.astype(float)
            X[f"{col}_dayofweek"] = parsed.dt.day_of_week.astype(float)
            for dc in (f"{col}_year", f"{col}_month", f"{col}_dayofweek"):
                if X[dc].nunique() > 1:
                    numeric.append(dc)
            notes.append(f"Extracted year, month, and day-of-week features from datetime column '{col}'.")
        elif s.nunique() > 0.5 * len(s):
            notes.append(f"Dropped '{col}': almost every value is unique.")
        else:
            X[col] = s.astype(object).where(s.notna(), np.nan).map(
                lambda v: v if pd.isna(v) else str(v))
            categorical.append(col)
    if not numeric + categorical:
        raise ValueError("No usable feature columns.")
    return X[numeric + categorical], numeric, categorical, notes


def _analyze_feature_relationship(X_train, X_test, y_train, y_test, col, is_numeric_col, task, metric_name, single_cv, single_test):
    """Build detailed evidence explaining why a feature strongly predicts or leaks the target."""
    s_train = X_train[col]
    evidence = [f"Single-column model scores {single_cv:.3f} ({metric_name.replace('_', ' ')}) on 3-fold CV and {single_test:.3f} on test data."]
    sample_mappings = []
    scatter_points = []
    pearson_r = None
    purity = None

    if SUSPICIOUS_NAME_RE.search(str(col)):
        evidence.append(f"Column name '{col}' matches a target/leakage naming pattern.")

    # Direct exact match check
    try:
        exact_rate = float((s_train.astype(str) == y_train.astype(str)).mean())
        if exact_rate > 0.90:
            evidence.append(f"Matches the target value identically on {exact_rate:.0%} of training rows.")
    except Exception:
        pass

    if is_numeric_col and task == "regression":
        pair = pd.DataFrame({"f": pd.to_numeric(s_train, errors="coerce"),
                             "y": pd.to_numeric(y_train, errors="coerce")}).dropna()
        if len(pair) > 2 and pair["f"].std() > 0 and pair["y"].std() > 0:
            pearson_r = clean_float(pair["f"].corr(pair["y"]), 4)
            if pearson_r is not None and abs(pearson_r) > 0.85:
                evidence.append(f"Near-linear relationship with target (Pearson r = {pearson_r:.3f}).")
        test_pair = pd.DataFrame({"f": pd.to_numeric(X_test[col], errors="coerce"),
                                  "y": pd.to_numeric(y_test, errors="coerce")}).dropna()
        if len(test_pair) > 200:
            test_pair = test_pair.sample(200, random_state=0)
        scatter_points = [{"x": clean_float(r.f, 4), "y": clean_float(r.y, 4)}
                          for r in test_pair.itertuples(index=False)]
    elif task == "classification":
        if is_numeric_col:
            # Summarize mean/median per target class
            df_tmp = pd.DataFrame({"f": pd.to_numeric(s_train, errors="coerce"), "y": y_train.astype(str)}).dropna()
            for cls_name, grp in df_tmp.groupby("y"):
                sample_mappings.append({
                    "feature_value": f"Target = {cls_name}",
                    "target_summary": f"mean {grp['f'].mean():.3g}, range [{grp['f'].min():.3g}, {grp['f'].max():.3g}]",
                    "count": int(len(grp)),
                })
        else:
            df_tmp = pd.DataFrame({"f": s_train.fillna("<missing>").astype(str), "y": y_train.astype(str)})
            grouped = df_tmp.groupby("f")["y"]
            pure_rows = sum(grp.value_counts().iloc[0] for _, grp in grouped)
            purity = clean_float(pure_rows / max(len(df_tmp), 1), 4)
            if purity is not None and purity > 0.95:
                evidence.append(f"Deterministic mapping: knowing '{col}' alone identifies the target class for {purity:.1%} of rows.")
            top_vals = df_tmp["f"].value_counts().head(6).index
            for fv in top_vals:
                vc = df_tmp.loc[df_tmp["f"] == fv, "y"].value_counts()
                top_cls = str(vc.index[0])
                share = float(vc.iloc[0] / vc.sum())
                sample_mappings.append({
                    "feature_value": str(fv),
                    "target_summary": f"{top_cls} ({share:.0%})",
                    "count": int(vc.sum()),
                })
    else:
        # Categorical feature predicting numeric target
        df_tmp = pd.DataFrame({"f": s_train.fillna("<missing>").astype(str),
                               "y": pd.to_numeric(y_train, errors="coerce")}).dropna()
        for fv in df_tmp["f"].value_counts().head(6).index:
            vals = df_tmp.loc[df_tmp["f"] == fv, "y"]
            sample_mappings.append({
                "feature_value": str(fv),
                "target_summary": f"mean {vals.mean():.3g} (std {vals.std(ddof=1) if len(vals) > 1 else 0:.3g})",
                "count": int(len(vals)),
            })

    reason = (
        f"'{col}' alone achieves {single_cv:.3f} {metric_name.replace('_', ' ')} on 3-fold CV. "
        + ("It almost deterministically reveals the target."
           if (purity or 0) > 0.95 or (pearson_r is not None and abs(pearson_r) > 0.95)
           else "A single feature predicting above 0.98 usually indicates target leakage or a post-outcome column.")
    )

    return {
        "feature": str(col),
        "single_feature_cv": clean_float(single_cv, 4),
        "single_feature_test": clean_float(single_test, 4),
        "metric": metric_name,
        "severity": "high" if single_cv >= 0.99 else "moderate",
        "reason": reason,
        "evidence": evidence,
        "pearson_r": pearson_r,
        "mapping_purity": purity,
        "missing_rate": clean_float(s_train.isna().mean(), 4),
        "unique_count": int(s_train.nunique()),
        "sample_mappings": sample_mappings,
        "scatter_points": scatter_points,
    }


def _prepare_target_and_split(frame, target, exclude_columns=None):
    data = frame.dropna(subset=[target]).replace([np.inf, -np.inf], np.nan)
    if len(data) < 50:
        raise ValueError("Need at least 50 rows with a known target.")
    extra_notes = []
    if len(data) > MAX_ROWS:
        extra_notes.append(f"Sampled {MAX_ROWS:,} of {len(data):,} rows for ML training.")
        data = data.sample(MAX_ROWS, random_state=0)
    y = data[target]
    is_number = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    task = "regression" if is_number and y.nunique() > 10 else "classification"
    if task == "classification":
        y = y.astype(str)
        if y.nunique() < 2 or y.nunique() > 20 or y.value_counts().min() < 10:
            raise ValueError("Target needs 2 to 20 classes with at least 10 rows each.")

    X, numeric, categorical, notes = _prepare_features(data, target, exclude_columns=exclude_columns)
    notes = extra_notes + notes
    strata = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=strata)
    return data, X, numeric, categorical, notes, task, X_train, X_test, y_train, y_test


def investigate_feature(frame, target, feature, exclude_columns=None):
    """Deep inspection of how a single feature relates to the target."""
    if str(feature) == str(target):
        raise ValueError("Cannot investigate the target against itself.")
    if feature not in frame.columns:
        raise ValueError(f"Column '{feature}' not found.")
    _, X, numeric, _, _, task, X_train, X_test, y_train, y_test = _prepare_target_and_split(
        frame, target, exclude_columns=exclude_columns)
    if feature not in X.columns:
        raise ValueError(f"Column '{feature}' was excluded or dropped as unusable.")

    if task == "classification":
        metric_name = "balanced_accuracy"
        stump = DecisionTreeClassifier(max_depth=5, random_state=0)
    else:
        metric_name = "r2"
        stump = DecisionTreeRegressor(max_depth=8, random_state=0)

    is_num = feature in numeric
    parts = ([feature], []) if is_num else ([], [feature])
    alone = Pipeline([("prep", _prepare(*parts)), ("model", stump)])
    single_cv = float(cross_val_score(alone, X_train[[feature]], y_train, cv=3, scoring=metric_name).mean())
    alone.fit(X_train[[feature]], y_train)
    single_test = float(get_scorer(metric_name)(alone, X_test[[feature]], y_test))
    detail = _analyze_feature_relationship(
        X_train, X_test, y_train, y_test, feature, is_num, task, metric_name, single_cv, single_test)
    detail["flagged_as_leak"] = bool(single_cv > 0.98)
    detail["task"] = task
    return detail


def predict(frame, target, exclude_columns=None):
    _, X, numeric, categorical, notes, task, X_train, X_test, y_train, y_test = _prepare_target_and_split(
        frame, target, exclude_columns=exclude_columns)

    if task == "classification":
        metric_name = "balanced_accuracy"
        models = {"Baseline": DummyClassifier(strategy="most_frequent"),
                  "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
                  "Random forest": RandomForestClassifier(100, random_state=0, class_weight="balanced",
                                                          min_samples_leaf=3),
                  "Gradient boosting": HistGradientBoostingClassifier(max_iter=120, random_state=0)}
        stump = DecisionTreeClassifier(max_depth=5, random_state=0)
    else:
        metric_name = "r2"
        models = {"Baseline": DummyRegressor(),
                  "Ridge regression": Ridge(),
                  "Random forest": RandomForestRegressor(100, random_state=0, min_samples_leaf=3),
                  "Gradient boosting": HistGradientBoostingRegressor(max_iter=120, random_state=0)}
        stump = DecisionTreeRegressor(max_depth=8, random_state=0)

    # Leakage screen: one column that predicts the target almost perfectly is suspicious.
    leaks = []
    leak_details = []
    scorer = get_scorer(metric_name)
    for col in X.columns:
        is_num = col in numeric
        parts = ([col], []) if is_num else ([], [col])
        alone = Pipeline([("prep", _prepare(*parts)), ("model", stump)])
        single_cv = float(cross_val_score(alone, X_train[[col]], y_train, cv=3, scoring=metric_name).mean())
        if single_cv > 0.98:
            leaks.append(col)
            alone.fit(X_train[[col]], y_train)
            single_test = float(scorer(alone, X_test[[col]], y_test))
            leak_details.append(
                _analyze_feature_relationship(
                    X_train, X_test, y_train, y_test, col, is_num, task, metric_name, single_cv, single_test
                )
            )

    pipes = {name: Pipeline([("prep", _prepare(numeric, categorical)), ("model", m)])
             for name, m in models.items()}
    # The model is chosen on training data only; the test set is used once, at the end.
    cv = {name: clean_float(cross_val_score(p, X_train, y_train, cv=5, scoring=metric_name).mean(), 4)
          for name, p in pipes.items()}
    best = max((n for n in cv if n != "Baseline"), key=cv.get)

    model_comparison = []
    fitted_pipes = {}
    cls_labels = sorted(pd.concat([y_train, y_test]).astype(str).unique().tolist()) if task == "classification" else []
    for name, pipe in pipes.items():
        fitted = pipe.fit(X_train, y_train)
        fitted_pipes[name] = fitted
        preds = fitted.predict(X_test)
        row = {
            "model": name,
            "cv_score": cv[name],
            "test_score": clean_float(scorer(fitted, X_test, y_test), 4),
            "is_selected": name == best,
        }
        if task == "classification":
            row["accuracy"] = clean_float(accuracy_score(y_test, preds), 4)
            row["balanced_accuracy"] = clean_float(balanced_accuracy_score(y_test, preds), 4)
            row["f1_macro"] = clean_float(f1_score(y_test, preds, average="macro", zero_division=0), 4)
            if len(cls_labels) == 2 and hasattr(fitted, "predict_proba"):
                try:
                    pos_idx = list(fitted.classes_).index(cls_labels[1])
                    probs = fitted.predict_proba(X_test)[:, pos_idx]
                    row["roc_auc"] = clean_float(roc_auc_score((y_test == cls_labels[1]).astype(int), probs), 4)
                except Exception:
                    row["roc_auc"] = None
        else:
            row["r2"] = clean_float(r2_score(y_test, preds), 4)
            row["rmse"] = clean_float(root_mean_squared_error(y_test, preds), 4)
            row["mae"] = clean_float(mean_absolute_error(y_test, preds), 4)
        model_comparison.append(row)

    model = fitted_pipes[best]
    y_pred = model.predict(X_test)
    score = float(scorer(model, X_test, y_test))
    base = float(scorer(fitted_pipes["Baseline"], X_test, y_test))

    imp = permutation_importance(model, X_test, y_test, scoring=metric_name,
                                 n_repeats=5, random_state=0)
    ranked = sorted(
        zip(X.columns, imp.importances_mean, imp.importances_std),
        key=lambda t: -t[1],
    )[:12]

    confusion_payload = None
    cls_report_rows = None
    actual_vs_predicted = None
    residuals_points = None
    regression_metrics = None
    roc_curve_payload = None

    if task == "classification":
        labels = cls_labels
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        confusion_payload = {
            "labels": [str(l) for l in labels],
            "matrix": [[int(v) for v in row] for row in cm],
        }
        rep = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
        cls_report_rows = []
        for lbl in labels:
            entry = rep.get(str(lbl), {})
            cls_report_rows.append({
                "label": str(lbl),
                "precision": clean_float(entry.get("precision"), 4),
                "recall": clean_float(entry.get("recall"), 4),
                "f1": clean_float(entry.get("f1-score"), 4),
                "support": int(entry.get("support", 0)),
            })
        best_auc = None
        if len(labels) == 2 and hasattr(model, "predict_proba"):
            try:
                pos_idx = list(model.classes_).index(labels[1])
                probs = model.predict_proba(X_test)[:, pos_idx]
                y_bin = (y_test == labels[1]).astype(int)
                best_auc = clean_float(roc_auc_score(y_bin, probs), 4)
                fpr, tpr, _ = roc_curve(y_bin, probs)
                idx_roc = np.linspace(0, len(fpr) - 1, min(60, len(fpr)), dtype=int)
                roc_curve_payload = {
                    "positive_label": str(labels[1]),
                    "auc": best_auc,
                    "points": [{"fpr": clean_float(fpr[i], 4), "tpr": clean_float(tpr[i], 4)} for i in idx_roc],
                }
            except Exception:
                pass
        cls_summary = {
            "accuracy": clean_float(rep.get("accuracy"), 4),
            "balanced_accuracy": clean_float(balanced_accuracy_score(y_test, y_pred), 4),
            "macro_f1": clean_float(rep.get("macro avg", {}).get("f1-score"), 4),
            "weighted_f1": clean_float(rep.get("weighted avg", {}).get("f1-score"), 4),
            "roc_auc": best_auc,
        }
    else:
        cls_summary = None
        y_true_arr = y_test.to_numpy(dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        residuals = y_true_arr - y_pred_arr
        indices = np.arange(len(y_true_arr))
        if len(indices) > 250:
            rng = np.random.default_rng(0)
            indices = np.sort(rng.choice(indices, size=250, replace=False))
        actual_vs_predicted = [
            {"actual": clean_float(y_true_arr[i], 4), "predicted": clean_float(y_pred_arr[i], 4)}
            for i in indices
        ]
        residuals_points = [
            {"predicted": clean_float(y_pred_arr[i], 4), "residual": clean_float(residuals[i], 4)}
            for i in indices
        ]
        regression_metrics = {
            "r2": clean_float(r2_score(y_true_arr, y_pred_arr), 4),
            "rmse": clean_float(root_mean_squared_error(y_true_arr, y_pred_arr), 4),
            "mae": clean_float(mean_absolute_error(y_true_arr, y_pred_arr), 4),
            "residual_mean": clean_float(residuals.mean(), 4),
            "residual_std": clean_float(residuals.std(ddof=1) if len(residuals) > 1 else 0.0, 4),
        }

    useful = score - base > 0.05
    summary = (f"{best} scores {score:.2f} ({metric_name.replace('_', ' ')}) on unseen data, "
               f"against {base:.2f} for a naive baseline. ")
    if leaks:
        summary += f"Warning: possible data leakage from {', '.join(leaks)}; do not trust this score."
    elif not useful:
        summary += "That is barely better than guessing, so these columns do not predict the target well."

    return {
        "target": str(target),
        "task": task,
        "metric": metric_name,
        "model": best,
        "score": clean_float(score, 4),
        "baseline": clean_float(base, 4),
        "cv_scores": cv,
        "model_comparison": model_comparison,
        "importance": [{"feature": str(f), "value": clean_float(v, 4), "std": clean_float(s, 4)}
                       for f, v, s in ranked],
        "leaks": [str(c) for c in leaks],
        "leak_details": leak_details,
        "excluded_columns": [str(c) for c in (exclude_columns or [])],
        "used_features": [str(c) for c in X.columns],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "confusion_matrix": confusion_payload,
        "classification_report": cls_report_rows,
        "classification_summary": cls_summary,
        "roc_curve": roc_curve_payload,
        "actual_vs_predicted": actual_vs_predicted,
        "residuals": residuals_points,
        "regression_metrics": regression_metrics,
        "notes": notes,
        "summary": summary,
    }
