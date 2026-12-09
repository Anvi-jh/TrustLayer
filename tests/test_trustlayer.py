import io
import json

import numpy as np
import pandas as pd
import pytest

from tests import benchmark
from trustlayer.checks import chi_square_test, validate, validate_paired, validate_proportions
from trustlayer.data_io import apply_cleaning
from trustlayer.predict import investigate_feature, predict
from trustlayer.profile import profile_dataset
from trustlayer.report import build_report_pdf
from trustlayer.standalone import create_app


def test_simpson_is_caught():
    data = benchmark.simpson(np.random.default_rng(1))
    result = validate(data, "value", "group", ["A", "B"])
    assert "Simpson" in result["checks"][-1]["message"]
    assert result["score"] < 80
    assert result["confounder_column"] == "segment"
    assert len(result["confounder_breakdown"]) == 2


def test_clean_data_passes():
    data = benchmark.clean(np.random.default_rng(1))
    result = validate(data, "value", "group", ["A", "B"])
    assert result["score"] >= 80
    assert len(result["diff_ci_95"]) == 2
    assert len(result["effect_size_ci_95"]) == 2
    assert result["mann_whitney"]["p_value"] < 0.05
    assert len(result["bootstrap"]["mean_diff_ci_95"]) == 2
    assert len(result["bootstrap"]["median_diff_ci_95"]) == 2
    assert result["chi_square_covariates"][0]["p_fdr"] is not None


def test_bad_input():
    data = benchmark.clean(np.random.default_rng(1))
    with pytest.raises(ValueError):
        validate(data, "value", "group", ["A", "A"])
    with pytest.raises(ValueError):
        validate(data, "region", "group", ["A", "B"])


def test_multi_group_anova_and_posthoc():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "tier": np.repeat(["Free", "Pro", "Enterprise"], 60),
        "spend": np.concatenate([rng.normal(20, 4, 60), rng.normal(45, 5, 60), rng.normal(90, 8, 60)]),
    })
    res = validate(df, "spend", "tier", ["Free", "Pro", "Enterprise"])
    assert res["mode"] == "multi_group"
    assert res["anova"]["welch_p_value"] < 0.001
    assert res["kruskal_wallis"]["p_value"] < 0.001
    assert res["effect_size"] > 0.7
    assert len(res["pairwise_posthoc"]) == 3
    assert all(p["significant_holm"] for p in res["pairwise_posthoc"])
    assert res["score"] >= 80


def test_proportions_and_paired_and_auto_bin():
    rng = np.random.default_rng(11)
    ab = pd.DataFrame({
        "variant": np.repeat(["Control", "Treatment"], 150),
        "converted": np.concatenate([rng.binomial(1, 0.12, 150), rng.binomial(1, 0.28, 150)]),
    })
    prop_res = validate_proportions(ab, "converted", "variant", ["Treatment", "Control"], positive_label="1")
    assert prop_res["mode"] == "proportions"
    assert prop_res["p_value"] < 0.01
    assert prop_res["two_group_metrics"]["relative_lift_pct"] > 50

    before = rng.normal(100, 10, 60)
    after = before + rng.normal(8, 3, 60)
    paired_df = pd.DataFrame({"before": before, "after": after})
    paired_res = validate_paired(paired_df, "after", "before")
    assert paired_res["mode"] == "paired"
    assert paired_res["p_value"] < 0.001
    assert paired_res["wilcoxon"]["p_value"] < 0.001

    num_grp = pd.DataFrame({"age": rng.uniform(18, 70, 120), "spend": rng.normal(50, 10, 120)})
    binned = validate(num_grp, "spend", "age", ["__ALL__"], group_mode="auto_bin")
    assert binned["mode"] == "multi_group"
    assert len(binned["groups"]) == 4


def test_chi_square_test():
    data = benchmark.simpson(np.random.default_rng(1))
    res = chi_square_test(data, "group", "segment")
    assert res["p_value"] < 0.001
    assert res["cramers_v"] > 0.3
    assert len(res["observed"]) == 2
    assert len(res["expected"]) == 2


def test_profile_datetime_and_cleaning():
    data = benchmark.outlier(np.random.default_rng(1))
    data["event_date"] = pd.date_range("2026-01-01", periods=len(data), freq="D").astype(str)
    data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    data.loc[1, "value"] = np.nan
    prof = profile_dataset(data)
    assert prof["overview"]["rows"] == 201
    assert prof["overview"]["datetime_columns"] == 1
    assert len(prof["datetime_summary"]) == 1
    assert len(prof["preview"]["rows"]) == 20

    cleaned, actions = apply_cleaning(data, {"deduplicate": True, "dropna": True, "outlier_mode": "winsorize"})
    assert len(cleaned) == 199
    assert len(actions) >= 2


def _signal(n=400):
    rng = np.random.default_rng(0)
    x, noise = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame({
        "x": x,
        "noise": noise,
        "created_at": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
        "y": np.where(x + 0.4 * rng.normal(size=n) > 0, "yes", "no"),
    })


def _regression_signal(n=300):
    rng = np.random.default_rng(2)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 3.0 * x1 - 1.5 * x2 + rng.normal(scale=0.4, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_prediction_beats_baseline():
    result = predict(_signal(), "y")
    assert result["score"] > result["baseline"] + 0.2
    assert result["importance"][0]["feature"] == "x"
    assert result["leaks"] == []
    assert result["confusion_matrix"] is not None
    assert len(result["classification_report"]) == 2
    assert len(result["model_comparison"]) == 4
    assert result["roc_curve"] is not None
    assert result["classification_summary"]["roc_auc"] > 0.85


def test_regression_explainability():
    result = predict(_regression_signal(), "y")
    assert result["task"] == "regression"
    assert result["score"] > 0.8
    assert len(result["actual_vs_predicted"]) > 20
    assert len(result["residuals"]) > 20
    assert result["regression_metrics"]["rmse"] < 1.0
    assert len(result["model_comparison"]) == 4


def test_leak_is_flagged_explained_and_excludable():
    data = _signal()
    data["answer_copy"] = data["y"]
    flagged = predict(data, "y")
    assert "answer_copy" in flagged["leaks"]
    assert flagged["leak_details"][0]["feature"] == "answer_copy"
    assert flagged["leak_details"][0]["evidence"]

    inv = investigate_feature(data, "y", "answer_copy")
    assert inv["flagged_as_leak"] is True
    assert len(inv["sample_mappings"]) == 2

    clean = predict(data, "y", exclude_columns=["answer_copy"])
    assert clean["leaks"] == []
    assert "answer_copy" in clean["excluded_columns"]


def test_pdf_report_all_modes():
    data = benchmark.simpson(np.random.default_rng(1))
    prof = profile_dataset(data)
    val = validate(data, "value", "group", ["A", "B"])
    pred = predict(_signal(), "y")
    chi = chi_square_test(data, "group", "segment")
    pdf_bytes = build_report_pdf("campaign_orders.csv", prof, val, pred, chi)
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 2000

    # Also test multi-group PDF path
    rng = np.random.default_rng(3)
    mg = pd.DataFrame({"g": np.repeat(["A", "B", "C"], 30), "v": rng.normal(10, 2, 90)})
    mg_val = validate(mg, "v", "g", ["A", "B", "C"])
    assert build_report_pdf("multi.csv", None, mg_val, None, None).startswith(b"%PDF-")


def test_upload_cache_multiformat_and_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTLAYER_HISTORY_PATH", str(tmp_path / "history.json"))
    app = create_app()
    df = benchmark.clean(np.random.default_rng(1))
    semi_csv = df.to_csv(index=False, sep=";").encode()
    xlsx_buf = io.BytesIO()
    df.to_excel(xlsx_buf, index=False)
    xlsx_buf.seek(0)

    hdrs = {"X-TrustLayer": "1"}
    client = app.test_client()

    assert client.get("/").status_code == 200
    assert client.get("/api/trust/health", headers=hdrs).status_code == 200
    assert client.post("/api/trust/validate", data={"metric": "value", "group": "group", "a": "A", "b": "B"}).status_code == 403

    # Upload semicolon CSV once and reuse dataset_id across endpoints
    up = client.post("/api/trust/upload", headers=hdrs, data={"file": (io.BytesIO(semi_csv), "semi.csv")})
    assert up.status_code == 200
    did = up.json["dataset_id"]

    prof_res = client.post("/api/trust/profile", headers=hdrs, data={"dataset_id": did, "save_history": "1"})
    assert prof_res.status_code == 200 and prof_res.json["overview"]["rows"] == 400

    val_res = client.post("/api/trust/validate", headers=hdrs,
                          data={"dataset_id": did, "metric": "value", "group": "group", "a": "A", "b": "B"})
    assert val_res.status_code == 200 and val_res.json["score"] >= 80

    # Test Excel upload
    up_xlsx = client.post("/api/trust/upload", headers=hdrs, data={"file": (xlsx_buf, "book.xlsx")})
    assert up_xlsx.status_code == 200 and up_xlsx.json["row_count"] == 400

    chi_res = client.post("/api/trust/chisquare", headers=hdrs,
                          data={"dataset_id": did, "col_a": "group", "col_b": "region"})
    assert chi_res.status_code == 200 and "chi2" in chi_res.json

    hist_res = client.get("/api/trust/history", headers=hdrs)
    assert hist_res.status_code == 200 and len(hist_res.json) == 3

    pdf_res = client.post("/api/trust/report", headers=hdrs,
                          data=json.dumps({"dataset_name": "semi.csv", "profile": prof_res.json,
                                           "validation": val_res.json, "chisquare": chi_res.json}),
                          content_type="application/json")
    assert pdf_res.status_code == 200 and pdf_res.data.startswith(b"%PDF-")
