"""Generate a styled PDF analysis report using fpdf2."""
from datetime import datetime, timezone

from fpdf import FPDF

# Silo-inspired palette (RGB)
PINE = (5, 45, 35)       # #052D23
FOREST = (10, 60, 35)    # #0A3C23
LIME = (230, 255, 85)    # #E6FF55
INK = (24, 32, 38)
MUTED = (72, 92, 82)
LIGHT_BG = (244, 248, 245)
BORDER = (212, 224, 217)
PASS_BG = (227, 245, 232)
WARN_BG = (255, 244, 214)
FAIL_BG = (253, 232, 232)
PASS_FG = (10, 60, 35)
WARN_FG = (130, 82, 0)
FAIL_FG = (165, 29, 29)


def _safe(text):
    """Ensure text renders cleanly with built-in Helvetica (Latin-1)."""
    if text is None:
        return "-"
    s = str(text)
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2212": "-",
        "\u00b1": "+/-",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2192": "->",
        "\u2022": "*",
        "\u03c7": "chi",
        "\u00b2": "^2",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def _fmt(val, digits=3):
    if val is None:
        return "-"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if abs(val) >= 1000 or (0 < abs(val) < 0.001):
            return f"{val:.3g}"
        return f"{val:.{digits}f}".rstrip("0").rstrip(".") if "." in f"{val:.{digits}f}" else f"{val:.{digits}f}"
    return _safe(val)


class _TrustPDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_fill_color(*PINE)
        self.rect(0, 0, self.w, 12, "F")
        self.set_xy(14, 3)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*LIME)
        self.cell(60, 6, "TRUSTLAYER")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "", 8)
        self.cell(0, 6, "Statistical & ML Validation Report", align="R")
        self.ln(12)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 8, f"TrustLayer Validation Report  |  Page {self.page_no()}", align="C")


def _section_title(pdf, title):
    if pdf.get_y() > pdf.h - 42:
        pdf.add_page()
    pdf.ln(3)
    pdf.set_fill_color(*LIME)
    pdf.rect(14, pdf.get_y() + 1, 3.5, 6.5, "F")
    pdf.set_x(20)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*PINE)
    pdf.cell(0, 8, _safe(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*BORDER)
    pdf.line(14, pdf.get_y(), pdf.w - 14, pdf.get_y())
    pdf.ln(3)


def _kpi_row(pdf, items):
    """Draw up to 4 dark Forest-Green KPI cards with Lime numbers."""
    usable = pdf.w - 28
    gap = 4
    w = (usable - gap * (len(items) - 1)) / len(items)
    y = pdf.get_y()
    h = 20
    for idx, (label, value, sub) in enumerate(items):
        x = 14 + idx * (w + gap)
        pdf.set_fill_color(*FOREST)
        pdf.rect(x, y, w, h, "F")
        pdf.set_xy(x + 3, y + 2.5)
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(210, 228, 218)
        pdf.cell(w - 6, 4, _safe(label), new_x="LMARGIN", new_y="NEXT")
        pdf.set_x(x + 3)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(*LIME)
        pdf.cell(w - 6, 7, _safe(value), new_x="LMARGIN", new_y="NEXT")
        if sub:
            pdf.set_x(x + 3)
            pdf.set_font("Helvetica", "", 7)
            pdf.set_text_color(235, 245, 240)
            pdf.cell(w - 6, 4, _safe(sub[:34]))
    pdf.set_y(y + h + 4)


def _table(pdf, headers, rows, col_widths, align=None):
    align = align or ["L"] * len(headers)
    pdf.set_fill_color(*PINE)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 8.5)
    for h, w, al in zip(headers, col_widths, align):
        pdf.cell(w, 7, _safe(h), border=0, fill=True, align=al)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8.2)
    for idx, row in enumerate(rows):
        if pdf.get_y() > pdf.h - 22:
            pdf.add_page()
            pdf.set_fill_color(*PINE)
            pdf.set_text_color(255, 255, 255)
            pdf.set_font("Helvetica", "B", 8.5)
            for h, w, al in zip(headers, col_widths, align):
                pdf.cell(w, 7, _safe(h), border=0, fill=True, align=al)
            pdf.ln()
            pdf.set_font("Helvetica", "", 8.2)
        bg = LIGHT_BG if idx % 2 == 1 else (255, 255, 255)
        pdf.set_fill_color(*bg)
        pdf.set_text_color(*INK)
        for val, w, al in zip(row, col_widths, align):
            txt = _safe(val)
            if len(txt) > int(w * 0.55) and w < 60:
                txt = txt[:max(4, int(w * 0.52))] + ".."
            pdf.cell(w, 6.2, txt, border="B", fill=True, align=al)
        pdf.ln()
    pdf.ln(2)


def _collect_warnings_and_recommendations(profile, validation, prediction):
    warnings = []
    recs = []

    if profile:
        ov = profile.get("overview", {})
        if ov.get("missing_pct", 0) > 10:
            warnings.append(f"Dataset has {ov['missing_pct']}% missing cells overall.")
            recs.append("Audit missing-data mechanisms before modeling; consider targeted imputation or missingness indicators.")
        if ov.get("duplicate_rows", 0) > 0:
            warnings.append(f"Found {ov['duplicate_rows']} exact duplicate rows ({ov.get('duplicate_pct', 0)}%).")
            recs.append("Verify whether duplicate rows represent repeated events or ingestion duplicates and deduplicate if unintended.")
        high_out = [o for o in profile.get("outlier_distribution", []) if o.get("outlier_pct", 0) >= 5]
        if high_out:
            cols_txt = ", ".join(f"{o['column']} ({o['outlier_pct']}%)" for o in high_out[:4])
            warnings.append(f"Elevated outlier rate (>=5% by 1.5xIQR) in: {cols_txt}.")
            recs.append("Inspect extreme values in high-outlier columns and prefer robust statistics (medians, Mann-Whitney U).")

    if validation:
        for chk in validation.get("checks", []):
            if chk.get("status") in ("warn", "fail"):
                warnings.append(f"[{chk['status'].upper()}] {chk['check']}: {chk['message']}")
                cname = chk.get("check", "")
                if cname == "Sample size":
                    recs.append("Collect more observations per group (aim for >= 30 per group) before making decisions.")
                elif cname == "Missing data":
                    recs.append("Compare missingness reasons across groups; unequal missingness can introduce survivorship/selection bias.")
                elif cname == "Outliers":
                    recs.append("Re-run comparison after winsorizing or inspecting outliers; do not rely solely on unadjusted means.")
                elif cname == "Hidden factor":
                    recs.append(f"Stratify or regress controlling for '{validation.get('confounder_column')}' because subgroup effects differ from the aggregate.")
                elif cname == "Significance":
                    recs.append("Treat the observed group difference as inconclusive or practically small; avoid claiming a strong effect.")
        mw = validation.get("mann_whitney") or {}
        p_t = validation.get("p_value")
        p_mw = mw.get("p_value")
        if p_t is not None and p_mw is not None and (p_t < 0.05) != (p_mw < 0.05):
            warnings.append(f"Parametric Welch t-test (p={p_t:.3g}) and non-parametric Mann-Whitney U (p={p_mw:.3g}) disagree.")
            recs.append("Because parametric and rank-based tests disagree, inspect skewness and outliers carefully.")

    if prediction:
        if prediction.get("leaks"):
            warnings.append(f"Potential data leakage detected in: {', '.join(prediction['leaks'])}.")
            recs.append(f"Exclude leaking column(s) ({', '.join(prediction['leaks'])}) and re-train to verify true out-of-sample performance.")
        if prediction.get("score") is not None and prediction.get("baseline") is not None:
            if prediction["score"] - prediction["baseline"] <= 0.05:
                warnings.append("Best ML model barely beats the naive baseline (+0.05 or less).")
                recs.append("Engineer stronger domain features or gather additional predictors before deploying an ML model.")
        for note in prediction.get("notes", [])[:5]:
            warnings.append(f"Feature preprocessing note: {note}")

    if not warnings:
        warnings.append("No major statistical, data-quality, or leakage warnings were triggered.")
    if not recs:
        recs.append("Checks passed cleanly. Continue monitoring data drift and subgroup balance on incoming data.")
    return warnings, list(dict.fromkeys(recs))


def build_report_pdf(dataset_name="Uploaded dataset", profile=None, validation=None, prediction=None, chisquare=None):
    """Render a multi-section PDF report and return raw bytes."""
    pdf = _TrustPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Hero Header Banner (Silo Theme)
    pdf.set_fill_color(*PINE)
    pdf.rect(0, 0, pdf.w, 38, "F")
    pdf.set_fill_color(*LIME)
    pdf.rect(0, 38, pdf.w, 3, "F")

    pdf.set_xy(14, 9)
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*LIME)
    pdf.cell(0, 9, "TrustLayer", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 6, "Automated Data Quality, Statistical Validation & ML Explainability Report",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(200, 224, 212)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.cell(0, 5, _safe(f"Dataset: {dataset_name}   |   Generated: {stamp}"))
    pdf.set_y(46)

    # 1. Dataset Summary
    _section_title(pdf, "1. Dataset Summary")
    if profile:
        ov = profile.get("overview", {})
        _kpi_row(pdf, [
            ("ROWS & COLUMNS", f"{ov.get('rows', 0):,} x {ov.get('columns', 0)}",
             f"{ov.get('numeric_columns', 0)} numeric, {ov.get('categorical_columns', 0)} categorical"),
            ("MISSING VALUES", f"{ov.get('missing_pct', 0)}%",
             f"{ov.get('missing_cells', 0):,} of {ov.get('total_cells', 0):,} cells"),
            ("DUPLICATE ROWS", f"{ov.get('duplicate_rows', 0):,}",
             f"{ov.get('duplicate_pct', 0)}% of rows"),
            ("OUTLIER CELLS", f"{ov.get('total_outliers', 0):,}",
             f"{ov.get('rows_with_outliers_pct', 0)}% of rows affected"),
        ])

        num_cols = profile.get("numeric_summary", [])
        if num_cols:
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_text_color(*FOREST)
            pdf.cell(0, 6, "Numeric Column Summary", new_x="LMARGIN", new_y="NEXT")
            rows = [
                [c["column"], _fmt(c["count"], 0), f"{c['missing_pct']}%", _fmt(c["mean"], 2),
                 _fmt(c["std"], 2), _fmt(c["median"], 2), f"{c['outlier_count']} ({c['outlier_pct']}%)"]
                for c in num_cols[:12]
            ]
            _table(pdf, ["Column", "Valid", "Missing", "Mean", "Std", "Median", "Outliers (IQR)"],
                   rows, [42, 16, 18, 22, 22, 22, 40], ["L", "R", "R", "R", "R", "R", "R"])

        cat_cols = profile.get("categorical_summary", [])
        if cat_cols:
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_text_color(*FOREST)
            pdf.cell(0, 6, "Categorical Column Summary", new_x="LMARGIN", new_y="NEXT")
            rows = [
                [c["column"], _fmt(c["count"], 0), f"{c['missing_pct']}%", _fmt(c["unique"], 0),
                 _safe(c.get("top_value")), f"{c.get('top_pct', 0)}%"]
                for c in cat_cols[:12]
            ]
            _table(pdf, ["Column", "Valid", "Missing", "Unique", "Top Value", "Top Share"],
                   rows, [44, 18, 20, 18, 56, 26], ["L", "R", "R", "R", "L", "R"])
    else:
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(0, 5.5, "Dataset profile was not included in this export.")

    # 2. Trust Score
    _section_title(pdf, "2. Trust Score & Validation Checks")
    if validation:
        score = validation.get("score", 0)
        verdict = validation.get("verdict", "")
        mode = validation.get("mode", "two_group")
        if mode == "multi_group":
            comp_label = f"{len(validation.get('groups', []))} Groups"
            stat_lbl = "ANOVA P-VALUE"
            eff_lbl = f"eta^2 = {_fmt(validation.get('effect_size'), 3)}"
            fourth = ("KRUSKAL P-VALUE", _fmt((validation.get("kruskal_wallis") or {}).get("p_value"), 4),
                      f"eps^2 = {_fmt((validation.get('kruskal_wallis') or {}).get('epsilon_squared'), 3)}")
        elif mode == "proportions":
            comp_label = f"{len(validation.get('groups', []))} Groups"
            stat_lbl = "CHI2 P-VALUE"
            eff_lbl = f"Cramer's V = {_fmt(validation.get('effect_size'), 3)}"
            fourth = ("POSITIVE CLASS", _safe(validation.get("positive_label")), f"Metric: {validation.get('metric', '')}")
        elif mode == "paired":
            comp_label = f"{validation.get('col_a', 'A')} vs {validation.get('col_b', 'B')}"
            stat_lbl = "PAIRED T P-VALUE"
            eff_lbl = f"Cohen's dz = {_fmt(validation.get('effect_size'), 2)}"
            fourth = ("PAIRED MEAN DIFF", _fmt(validation.get("mean_diff"), 3),
                      f"95% CI [{_fmt((validation.get('diff_ci_95') or [None, None])[0], 2)}, {_fmt((validation.get('diff_ci_95') or [None, None])[1], 2)}]")
        else:
            comp_label = f"{validation.get('groups', ['A', 'B'])[0]} vs {validation.get('groups', ['A', 'B'])[1]}"
            stat_lbl = "WELCH P-VALUE"
            eff_lbl = f"Cohen's d = {_fmt(validation.get('effect_size'), 2)}"
            fourth = ("MEAN DIFFERENCE", _fmt(validation.get("diff_mean"), 3),
                      f"95% CI [{_fmt((validation.get('diff_ci_95') or [None, None])[0], 2)}, {_fmt((validation.get('diff_ci_95') or [None, None])[1], 2)}]")

        _kpi_row(pdf, [
            ("TRUST SCORE", f"{score} / 100", verdict),
            ("COMPARISON", comp_label, f"Target: {validation.get('metric', validation.get('col_a', ''))}"),
            (stat_lbl, _fmt(validation.get("p_value"), 4), eff_lbl),
            fourth,
        ])
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*INK)
        pdf.multi_cell(0, 5.5, _safe(validation.get("summary", "")))
        pdf.ln(2)

        for chk in validation.get("checks", []):
            st = chk.get("status", "pass").upper()
            bg, fg = (PASS_BG, PASS_FG) if st == "PASS" else (WARN_BG, WARN_FG) if st == "WARN" else (FAIL_BG, FAIL_FG)
            if pdf.get_y() > pdf.h - 22:
                pdf.add_page()
            y = pdf.get_y()
            pdf.set_fill_color(*bg)
            pdf.rect(14, y, 18, 6.5, "F")
            pdf.set_xy(14, y + 0.5)
            pdf.set_font("Helvetica", "B", 8)
            pdf.set_text_color(*fg)
            pdf.cell(18, 5.5, st, align="C")
            pdf.set_xy(34, y + 0.5)
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(*INK)
            pdf.cell(34, 5.5, _safe(chk.get("check")))
            pdf.set_font("Helvetica", "", 8.7)
            pdf.multi_cell(pdf.w - 82, 5.5, _safe(chk.get("message")))
            pdf.ln(1)
    else:
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(0, 5.5, "No group comparison check was run prior to exporting.")

    # 3. Statistical Results
    _section_title(pdf, "3. Statistical Results & Uncertainty")
    if validation:
        mode = validation.get("mode", "two_group")
        if mode == "multi_group":
            rows = []
            for grp in validation.get("group_stats_list", []):
                ci = grp.get("mean_ci_95") or [None, None]
                mci = grp.get("median_ci_95") or [None, None]
                rows.append([
                    grp.get("label", ""), _fmt(grp.get("n"), 0), _fmt(grp.get("mean"), 3),
                    f"[{_fmt(ci[0], 2)}, {_fmt(ci[1], 2)}]", _fmt(grp.get("median"), 3),
                    f"[{_fmt(mci[0], 2)}, {_fmt(mci[1], 2)}]",
                ])
            if rows:
                _table(pdf, ["Group", "N", "Mean", "Mean 95% CI", "Median", "Median 95% Boot CI"],
                       rows, [32, 16, 26, 40, 26, 42], ["L", "R", "R", "C", "R", "C"])
            ph = validation.get("pairwise_posthoc", [])
            if ph:
                ph_rows = [
                    [f"{p['group_a']} vs {p['group_b']}", _fmt(p["diff_mean"], 3),
                     f"[{_fmt(p['diff_ci_95'][0], 2)}, {_fmt(p['diff_ci_95'][1], 2)}]",
                     _fmt(p["cohens_d"], 2), _fmt(p["p_holm"], 4), "Yes" if p["significant_holm"] else "No"]
                    for p in ph[:15]
                ]
                _table(pdf, ["Pairwise Post-Hoc (Holm)", "Diff", "95% CI", "Cohen d", "Holm p", "Sig."],
                       ph_rows, [46, 24, 42, 22, 26, 22], ["L", "R", "C", "R", "R", "C"])
        elif mode == "proportions":
            rows = [
                [r["label"], _fmt(r["n"], 0), _fmt(r["successes"], 0), f"{r['rate']*100:.2f}%",
                 f"[{r['rate_ci_95'][0]*100:.1f}%, {r['rate_ci_95'][1]*100:.1f}%]"]
                for r in validation.get("group_rates", [])
            ]
            if rows:
                _table(pdf, ["Group", "Total", "Positives", "Rate", "Wilson 95% CI"],
                       rows, [42, 24, 26, 30, 60], ["L", "R", "R", "R", "C"])
        elif mode == "paired":
            boot = validation.get("bootstrap") or {}
            b_mean = boot.get("mean_diff_ci_95") or [None, None]
            b_med = boot.get("median_diff_ci_95") or [None, None]
            wx = validation.get("wilcoxon") or {}
            _table(pdf, ["Paired Test", "Statistic", "Confidence Interval"], [
                ["Paired t-test", f"p = {_fmt(validation.get('p_value'), 4)}, dz = {_fmt(validation.get('effect_size'), 3)}",
                 f"Mean diff = {_fmt(validation.get('mean_diff'), 3)}, 95% CI [{_fmt((validation.get('diff_ci_95') or [None, None])[0], 2)}, {_fmt((validation.get('diff_ci_95') or [None, None])[1], 2)}]"],
                ["Wilcoxon Signed-Rank", f"W = {_fmt(wx.get('statistic'), 1)}, p = {_fmt(wx.get('p_value'), 4)}",
                 f"Median diff = {_fmt(validation.get('median_diff'), 3)}"],
                [f"Bootstrap ({boot.get('n_resamples', 2000)}x)", f"Mean CI [{_fmt(b_mean[0], 2)}, {_fmt(b_mean[1], 2)}]",
                 f"Median CI [{_fmt(b_med[0], 2)}, {_fmt(b_med[1], 2)}]"],
            ], [46, 60, 76], ["L", "L", "L"])
        else:
            gs = validation.get("group_stats", {})
            a_s, b_s = gs.get("a", {}), gs.get("b", {})
            rows = []
            for grp in (a_s, b_s):
                if grp:
                    ci = grp.get("mean_ci_95") or [None, None]
                    mci = grp.get("median_ci_95") or [None, None]
                    rows.append([
                        grp.get("label", ""),
                        _fmt(grp.get("n"), 0),
                        _fmt(grp.get("mean"), 3),
                        f"[{_fmt(ci[0], 2)}, {_fmt(ci[1], 2)}]",
                        _fmt(grp.get("median"), 3),
                        f"[{_fmt(mci[0], 2)}, {_fmt(mci[1], 2)}]",
                    ])
            if rows:
                _table(pdf, ["Group", "N", "Mean", "Mean 95% CI", "Median", "Median 95% Boot CI"],
                       rows, [32, 16, 26, 40, 26, 42], ["L", "R", "R", "C", "R", "C"])

            mw = validation.get("mann_whitney") or {}
            boot = validation.get("bootstrap") or {}
            d_ci = validation.get("effect_size_ci_95") or [None, None]
            b_mean_ci = boot.get("mean_diff_ci_95") or [None, None]
            b_med_ci = boot.get("median_diff_ci_95") or [None, None]
            stat_rows = [
                ["Welch's t-test", f"p = {_fmt(validation.get('p_value'), 4)}",
                 f"Diff = {_fmt(validation.get('diff_mean'), 3)}, 95% CI [{_fmt((validation.get('diff_ci_95') or [None, None])[0], 2)}, {_fmt((validation.get('diff_ci_95') or [None, None])[1], 2)}]"],
                ["Cohen's d Effect Size", f"d = {_fmt(validation.get('effect_size'), 3)}",
                 f"95% CI [{_fmt(d_ci[0], 2)}, {_fmt(d_ci[1], 2)}]"],
                ["Mann-Whitney U", f"U = {_fmt(mw.get('u_statistic'), 1)}, p = {_fmt(mw.get('p_value'), 4)}",
                 f"Rank-biserial r = {_fmt(mw.get('rank_biserial'), 3)}, Median diff = {_fmt(mw.get('median_diff'), 3)}"],
                [f"Bootstrap ({boot.get('n_resamples', 2000)}x)",
                 f"Mean diff CI [{_fmt(b_mean_ci[0], 2)}, {_fmt(b_mean_ci[1], 2)}]",
                 f"Median diff CI [{_fmt(b_med_ci[0], 2)}, {_fmt(b_med_ci[1], 2)}]"],
            ]
            _table(pdf, ["Test / Method", "Key Statistic", "Confidence Interval / Detail"],
                   stat_rows, [44, 58, 80], ["L", "L", "L"])

        covs = validation.get("chi_square_covariates") or []
        if covs:
            cov_rows = [
                [c["column"], _fmt(c["chi2"], 2), _fmt(c["p_value"], 4), _fmt(c["cramers_v"], 3),
                 "Imbalanced (p<0.05)" if c["imbalanced"] else "Balanced"]
                for c in covs[:8]
            ]
            _table(pdf, ["Covariate vs Group (Chi-Square)", "Chi2", "p-value", "Cramer's V", "Status"],
                   cov_rows, [58, 22, 26, 28, 48], ["L", "R", "R", "R", "L"])

    if chisquare:
        _table(
            pdf,
            ["Chi-Square Test", "N", "Chi2", "dof", "p-value", "Cramer's V"],
            [[f"{chisquare['col_a']} x {chisquare['col_b']}", _fmt(chisquare["n"], 0),
              _fmt(chisquare["chi2"], 3), _fmt(chisquare["dof"], 0),
              _fmt(chisquare["p_value"], 4), _fmt(chisquare["cramers_v"], 3)]],
            [56, 18, 26, 16, 30, 36],
            ["L", "R", "R", "R", "R", "R"],
        )

    # 4. Warnings
    _section_title(pdf, "4. Warnings & Risk Signals")
    warnings, recs = _collect_warnings_and_recommendations(profile, validation, prediction)
    for w in warnings:
        pdf.set_font("Helvetica", "", 9.2)
        pdf.set_text_color(*INK)
        pdf.multi_cell(0, 5.2, _safe(f"* {w}"))
        pdf.ln(0.5)

    # 5. ML Model Performance
    _section_title(pdf, "5. ML Model Performance & Explainability")
    if prediction:
        _kpi_row(pdf, [
            ("TARGET & TASK", _safe(prediction.get("target")), prediction.get("task", "").title()),
            ("SELECTED MODEL", _safe(prediction.get("model")), f"Metric: {prediction.get('metric', '')}"),
            ("TEST SCORE", _fmt(prediction.get("score"), 3), f"Baseline: {_fmt(prediction.get('baseline'), 3)}"),
            ("LEAKAGE FLAGS", str(len(prediction.get("leaks", []))),
             ", ".join(prediction.get("leaks", [])) or "No leaks flagged"),
        ])
        pdf.set_font("Helvetica", "", 9.2)
        pdf.set_text_color(*INK)
        pdf.multi_cell(0, 5.3, _safe(prediction.get("summary", "")))
        pdf.ln(2)

        comp = prediction.get("model_comparison", [])
        if comp:
            if prediction.get("task") == "classification":
                rows = [
                    [("*" if c["is_selected"] else "") + c["model"], _fmt(c["cv_score"], 3),
                     _fmt(c["test_score"], 3), _fmt(c.get("accuracy"), 3), _fmt(c.get("f1_macro"), 3)]
                    for c in comp
                ]
                _table(pdf, ["Model (* selected)", "5-Fold CV", "Test Bal. Acc", "Accuracy", "Macro F1"],
                       rows, [56, 30, 34, 30, 32], ["L", "R", "R", "R", "R"])
            else:
                rows = [
                    [("*" if c["is_selected"] else "") + c["model"], _fmt(c["cv_score"], 3),
                     _fmt(c["test_score"], 3), _fmt(c.get("rmse"), 3), _fmt(c.get("mae"), 3)]
                    for c in comp
                ]
                _table(pdf, ["Model (* selected)", "5-Fold CV R2", "Test R2", "RMSE", "MAE"],
                       rows, [56, 30, 30, 33, 33], ["L", "R", "R", "R", "R"])

        imp = prediction.get("importance", [])
        if imp:
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_text_color(*FOREST)
            pdf.cell(0, 6, "Permutation Feature Importance", new_x="LMARGIN", new_y="NEXT")
            top_val = max([abs(i.get("value") or 0) for i in imp] + [1e-9])
            for item in imp[:10]:
                if pdf.get_y() > pdf.h - 18:
                    pdf.add_page()
                val = item.get("value") or 0.0
                y = pdf.get_y()
                pdf.set_font("Helvetica", "", 8.5)
                pdf.set_text_color(*INK)
                pdf.cell(52, 5.5, _safe(item["feature"])[:26])
                bar_w = max(1.0, (max(0.0, val) / top_val) * 95.0)
                pdf.set_fill_color(*FOREST)
                pdf.rect(68, y + 1.2, bar_w, 3.2, "F")
                pdf.set_xy(166, y)
                pdf.cell(28, 5.5, f"{val:.4f}", align="R", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

        cls_rep = prediction.get("classification_report")
        if cls_rep:
            rows = [
                [r["label"], _fmt(r["precision"], 3), _fmt(r["recall"], 3), _fmt(r["f1"], 3), _fmt(r["support"], 0)]
                for r in cls_rep[:12]
            ]
            _table(pdf, ["Class", "Precision", "Recall", "F1-Score", "Support"],
                   rows, [54, 32, 32, 32, 32], ["L", "R", "R", "R", "R"])

        for lk in prediction.get("leak_details", []):
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(*FAIL_FG)
            pdf.cell(0, 5.5, _safe(f"Leakage Investigation - {lk['feature']} (CV={lk['single_feature_cv']})"),
                     new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_text_color(*INK)
            pdf.multi_cell(0, 4.8, _safe(lk.get("reason", "")))
    else:
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*MUTED)
        pdf.multi_cell(0, 5.5, "No predictive ML model was trained prior to exporting.")

    # 6. Recommendations
    _section_title(pdf, "6. Actionable Recommendations")
    for idx, rec in enumerate(recs, start=1):
        pdf.set_font("Helvetica", "", 9.2)
        pdf.set_text_color(*INK)
        pdf.multi_cell(0, 5.2, _safe(f"{idx}. {rec}"))
        pdf.ln(0.5)

    return bytes(pdf.output())
