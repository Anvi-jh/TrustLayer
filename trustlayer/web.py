"""Flask routes that plug TrustLayer into Data Formulator or standalone hosting."""
import io
import json
from pathlib import Path

import pandas as pd
from flask import Blueprint, jsonify, request, send_file

from .checks import chi_square_test, validate, validate_paired, validate_proportions
from .data_io import (
    apply_cleaning,
    cache_dataset,
    describe_columns,
    get_cached_dataset,
    load_uploaded_file,
    parse_cleaning_options,
    preview_rows,
)
from .history import delete_history, get_history, list_history, save_history
from .predict import investigate_feature, predict
from .profile import profile_dataset
from .report import build_report_pdf

bp = Blueprint("trustlayer", __name__)
SAMPLE_CSV = Path(__file__).resolve().parent.parent / "sample_data" / "campaign_orders.csv"


@bp.before_request
def _same_site_only():
    # A custom header cannot be sent cross-site without a CORS preflight.
    if request.path.startswith("/api/trust/") and request.headers.get("X-TrustLayer") != "1":
        return jsonify(error="Forbidden"), 403


def _identity_key():
    return request.headers.get("X-Identity-Id") or "default"


def _manager():
    from data_formulator.auth.identity import get_identity_id
    from data_formulator.workspace_factory import get_workspace_manager
    identity = get_identity_id()
    return identity, get_workspace_manager(identity)


def _load_raw():
    """Load from server cache, uploaded file (CSV/TSV/Excel/Parquet/JSON), sample CSV, or DF table."""
    dataset_id = request.form.get("dataset_id")
    if dataset_id:
        cached, cached_name = get_cached_dataset(_identity_key(), dataset_id)
        if cached is not None:
            return cached, cached_name
        raise ValueError("Cached dataset session expired; please re-upload the file.")

    upload = request.files.get("file")
    if upload:
        return load_uploaded_file(upload)

    if request.form.get("sample") == "1":
        if not SAMPLE_CSV.exists():
            raise FileNotFoundError("Sample dataset not found.")
        return pd.read_csv(SAMPLE_CSV), "campaign_orders.csv (sample)"

    workspace_id, table = request.form.get("workspace"), request.form.get("table")
    if not workspace_id or not table:
        raise ValueError("Choose a file, load the sample dataset, or pick a saved table.")
    try:
        identity, manager = _manager()
    except ImportError as exc:
        raise ValueError("Data Formulator workspace storage is not available in standalone mode.") from exc
    if not manager.workspace_exists(workspace_id):
        raise ValueError("Selected Data Formulator workspace was not found.")
    return manager.open_workspace(workspace_id, identity).read_data_as_df(table), f"Saved table: {table}"


def _load():
    frame, label = _load_raw()
    cleaning = parse_cleaning_options(request.form.get("cleaning"))
    cleaned, _ = apply_cleaning(frame, cleaning)
    return cleaned


def _dataset_label():
    dataset_id = request.form.get("dataset_id")
    if dataset_id:
        _, cached_name = get_cached_dataset(_identity_key(), dataset_id)
        if cached_name:
            return cached_name
    upload = request.files.get("file")
    if upload and upload.filename:
        return upload.filename
    if request.form.get("sample") == "1":
        return "campaign_orders.csv (sample)"
    table = request.form.get("table")
    if table:
        return f"Saved table: {table}"
    return "Uploaded dataset"


def _parse_json_list(raw):
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if str(x) != ""]
    except json.JSONDecodeError:
        pass
    return [part.strip() for part in raw.split(",") if part.strip()]


def _run(action):
    try:
        return jsonify(action())
    except (ValueError, KeyError, FileNotFoundError) as error:
        return jsonify(error=str(error)), 400


@bp.get("/trust")
def page():
    return send_file(Path(__file__).with_name("page.html"))


@bp.get("/api/trust/health")
def health():
    return jsonify({"status": "ok"})


@bp.get("/api/trust/tables")
def tables():
    def action():
        try:
            identity, manager = _manager()
        except ImportError:
            return []
        found = []
        for item in manager.list_workspaces():
            ws_id = item["id"]
            workspace = manager.open_workspace(ws_id, identity)
            for name in workspace.list_tables():
                found.append({"workspace": ws_id, "table": name,
                              "label": f"{item.get('display_name') or ws_id} / {name}"})
        return found
    return _run(action)


@bp.post("/api/trust/upload")
def upload_and_cache():
    def action():
        frame, name = _load_raw()
        dataset_id = cache_dataset(_identity_key(), frame, name)
        return {
            "dataset_id": dataset_id,
            "dataset_name": name,
            "row_count": int(len(frame)),
            "col_count": int(len(frame.columns)),
            "columns": describe_columns(frame),
            "preview": preview_rows(frame, limit=25),
        }
    return _run(action)


@bp.post("/api/trust/columns")
def columns():
    def action():
        return describe_columns(_load())
    return _run(action)


@bp.post("/api/trust/preview")
def preview():
    def action():
        frame, _ = _load_raw()
        cleaning = parse_cleaning_options(request.form.get("cleaning"))
        cleaned, actions = apply_cleaning(frame, cleaning)
        return {
            "columns": describe_columns(cleaned),
            "preview": preview_rows(cleaned, limit=25),
            "cleaning_actions": actions,
        }
    return _run(action)


@bp.post("/api/trust/profile")
def run_profile():
    def action():
        frame, label = _load_raw()
        cleaning = parse_cleaning_options(request.form.get("cleaning"))
        cleaned, actions = apply_cleaning(frame, cleaning)
        result = profile_dataset(cleaned)
        result["cleaning_actions"] = actions
        if request.form.get("save_history") == "1":
            ov = result["overview"]
            save_history(
                _identity_key(),
                "profile",
                label,
                f"Data Profile ({ov['rows']:,} rows x {ov['columns']} cols)",
                f"Missing {ov['missing_pct']}% · Duplicates {ov['duplicate_rows']} · Outliers {ov['total_outliers']}",
                result,
            )
        return result
    return _run(action)


@bp.post("/api/trust/validate")
def run_validate():
    def action():
        form = request.form
        frame = _load()
        mode = form.get("mode", "groups")
        group_mode = form.get("group_mode", "exact")

        if mode == "paired":
            result = validate_paired(frame, form["col_a"], form["col_b"])
            title = f"Paired: {form['col_a']} vs {form['col_b']}"
        else:
            groups = _parse_json_list(form.get("groups", ""))
            if not groups and form.get("a") is not None and form.get("b") is not None:
                groups = [form["a"], form["b"]]
            if mode == "proportions":
                result = validate_proportions(
                    frame, form["metric"], form["group"], groups,
                    positive_label=form.get("positive_label") or None,
                    group_mode=group_mode,
                )
                title = f"Rates: {form['metric']} by {form['group']} ({len(result['groups'])} groups)"
            else:
                result = validate(frame, form["metric"], form["group"], groups, group_mode=group_mode)
                title = f"{form['metric']} by {form['group']} ({' vs '.join(result['groups'][:3])}{'...' if len(result['groups']) > 3 else ''})"

        saved = save_history(
            _identity_key(),
            "validate",
            _dataset_label(),
            title,
            f"Trust Score {result['score']}/100 · {result['verdict']}",
            result,
        )
        result["history_id"] = saved["id"]
        return result
    return _run(action)


@bp.post("/api/trust/validate_paired")
def run_validate_paired():
    def action():
        form = request.form
        result = validate_paired(_load(), form["col_a"], form["col_b"])
        saved = save_history(
            _identity_key(),
            "validate",
            _dataset_label(),
            f"Paired: {form['col_a']} vs {form['col_b']}",
            f"Trust Score {result['score']}/100 · {result['verdict']}",
            result,
        )
        result["history_id"] = saved["id"]
        return result
    return _run(action)


@bp.post("/api/trust/chisquare")
def run_chisquare():
    def action():
        form = request.form
        collapse = form.get("collapse_top_n") == "1"
        result = chi_square_test(_load(), form["col_a"], form["col_b"], collapse_top_n=collapse)
        saved = save_history(
            _identity_key(),
            "chisquare",
            _dataset_label(),
            f"Chi-square: {form['col_a']} vs {form['col_b']}",
            f"chi2 = {result['chi2']}, p = {result['p_value']}, Cramer's V = {result['cramers_v']}",
            result,
        )
        result["history_id"] = saved["id"]
        return result
    return _run(action)


@bp.post("/api/trust/predict")
def run_predict():
    def action():
        target = request.form["target"]
        exclude = _parse_json_list(request.form.get("exclude", ""))
        result = predict(_load(), target, exclude_columns=exclude)
        suffix = f" (excluded {len(exclude)})" if exclude else ""
        saved = save_history(
            _identity_key(),
            "predict",
            _dataset_label(),
            f"Predict: {target}{suffix}",
            f"{result['model']} · {result['metric']} = {result['score']} (baseline {result['baseline']})",
            result,
        )
        result["history_id"] = saved["id"]
        return result
    return _run(action)


@bp.post("/api/trust/investigate")
def run_investigate():
    def action():
        form = request.form
        return investigate_feature(
            _load(), form["target"], form["feature"],
            exclude_columns=_parse_json_list(form.get("exclude", "")),
        )
    return _run(action)


@bp.post("/api/trust/report")
def run_report():
    try:
        data = request.get_json(silent=True) or {}
        pdf_bytes = build_report_pdf(
            dataset_name=data.get("dataset_name") or "Uploaded dataset",
            profile=data.get("profile"),
            validation=data.get("validation"),
            prediction=data.get("prediction"),
            chisquare=data.get("chisquare"),
        )
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name="trustlayer-report.pdf",
        )
    except Exception as error:
        return jsonify(error=str(error)), 400


@bp.get("/api/trust/history")
def get_history_list():
    return jsonify(list_history(_identity_key()))


@bp.get("/api/trust/history/<entry_id>")
def get_history_item(entry_id):
    item = get_history(_identity_key(), entry_id)
    if item is None:
        return jsonify(error="History entry not found."), 404
    return jsonify(item)


@bp.delete("/api/trust/history/<entry_id>")
def remove_history_item(entry_id):
    delete_history(_identity_key(), entry_id)
    return jsonify({"deleted": entry_id})


@bp.delete("/api/trust/history")
def clear_history():
    delete_history(_identity_key(), None)
    return jsonify({"cleared": True})
