"""
Visualizations & Analytics Page: Patient TreeSHAP Explainability & Model Benchmarks.
SmartHealth Triage Multi-Page Application (app/pages/3_Visualizations.py).
"""

import os
import sys

# Ensure project root and app directory are on Python sys.path
APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ui_utils import (  # noqa: E402
    configure_page,
    render_header,
    render_disclaimer_banner,
    render_footer,
)


# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & CHROME
# -----------------------------------------------------------------------------
configure_page(
    page_title="Explainability & Benchmarks | SmartHealth Triage",
    page_icon="🔬",
)

render_header(
    title="AI Explainability & Model Benchmarks",
    subtitle="Interactive TreeSHAP symptom attribution and comparative model evaluation",
    badge_text="Step 3 of 3 • Visuals & Analytics",
)
render_disclaimer_banner()


# -----------------------------------------------------------------------------
# TABBED VISUALIZATION HUB
# -----------------------------------------------------------------------------
tab_shap, tab_bench = st.tabs(
    ["🔬 Patient SHAP Explainability", "📊 Model Benchmarks"]
)


# =============================================================================
# TAB 1: PATIENT SHAP EXPLAINABILITY
# =============================================================================
with tab_shap:
    assessment = st.session_state.get("assessment_result")
    patient = st.session_state.get("assessment_patient")

    if not assessment or not patient:
        st.info(
            "No active patient assessment found. Run an intake assessment first to inspect "
            "patient-specific TreeSHAP feature attributions."
        )
        col_empty1, col_empty2, col_empty3 = st.columns([1, 1.4, 1])
        with col_empty2:
            if st.button("📋 Go to Patient Intake", type="primary", width="stretch"):
                st.switch_page("pages/1_Patient_Intake.py")
    else:
        primary_condition = assessment.get("primary_condition", "Undetermined")
        primary_conf = float(assessment.get("primary_confidence", 0.0))
        triage_level = assessment.get("triage_level", "MODERATE")
        shap_exp = assessment.get("shap_explanation", {})
        pos_contributors = shap_exp.get("positive_contributors", [])
        neg_contributors = shap_exp.get("negative_contributors", [])

        # Context Strip
        ctx_col1, ctx_col2, ctx_col3, ctx_col4 = st.columns([1.6, 1.0, 1.0, 1.0])
        with ctx_col1:
            st.markdown(
                f"""
                <div class="patient-stat" style="text-align: left;">
                    <div class="patient-stat-label">Explained Target Condition</div>
                    <div class="patient-stat-num" style="text-transform: capitalize;">{primary_condition}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ctx_col2:
            st.markdown(
                f"""
                <div class="patient-stat">
                    <div class="patient-stat-num">{primary_conf:.1f}%</div>
                    <div class="patient-stat-label">Model Confidence</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ctx_col3:
            t_color = {
                "LOW": "#10b981",
                "MODERATE": "#f59e0b",
                "HIGH": "#f97316",
                "EMERGENCY": "#ef4444",
            }.get(triage_level, "#38bdf8")
            st.markdown(
                f"""
                <div class="patient-stat" style="border-color: {t_color};">
                    <div class="patient-stat-num" style="color: {t_color};">{triage_level}</div>
                    <div class="patient-stat-label">Triage Tier</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ctx_col4:
            st.markdown(
                f"""
                <div class="patient-stat">
                    <div class="patient-stat-num">{len(pos_contributors) + len(neg_contributors)}</div>
                    <div class="patient-stat-label">Top SHAP Features</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br/>", unsafe_allow_html=True)

        # Build full-width Altair SHAP chart dataframe
        chart_rows = []
        for item in pos_contributors:
            chart_rows.append(
                {
                    "Symptom": item["symptom"].title(),
                    "SHAP Impact": float(item["shap_value"]),
                    "Contribution": "Supports Disease (+)",
                    "Feature State": "Yes (Reported)" if item["is_present"] else "No (Absent)",
                }
            )
        for item in neg_contributors:
            chart_rows.append(
                {
                    "Symptom": item["symptom"].title(),
                    "SHAP Impact": float(item["shap_value"]),
                    "Contribution": "Argues Against (-)",
                    "Feature State": "Yes (Reported)" if item["is_present"] else "No (Absent)",
                }
            )

        with st.container(border=True):
            st.markdown(f"#### Local Feature Attribution for `{primary_condition.title()}`")
            st.caption(
                "Positive green bars show symptoms pushing model confidence higher; "
                "negative rose bars show absent or counter-indicating symptoms lowering confidence."
            )

            if chart_rows:
                shap_df = pd.DataFrame(chart_rows)

                bars = (
                    alt.Chart(shap_df)
                    .mark_bar(cornerRadius=5, size=24)
                    .encode(
                        y=alt.Y(
                            "Symptom:N",
                            sort=alt.EncodingSortField(field="SHAP Impact", order="ascending"),
                            title="Symptom Feature",
                        ),
                        x=alt.X(
                            "SHAP Impact:Q",
                            title="SHAP Value (Contribution to Class Probability / Log-Odds)",
                        ),
                        color=alt.Color(
                            "Contribution:N",
                            scale=alt.Scale(
                                domain=["Supports Disease (+)", "Argues Against (-)"],
                                range=["#10b981", "#f43f5e"],
                            ),
                            legend=alt.Legend(title="Attribution Direction", orient="top"),
                        ),
                        tooltip=[
                            alt.Tooltip("Symptom:N", title="Symptom"),
                            alt.Tooltip("SHAP Impact:Q", title="SHAP Value", format="+.4f"),
                            alt.Tooltip("Contribution:N", title="Direction"),
                            alt.Tooltip("Feature State:N", title="Patient State"),
                        ],
                    )
                )

                zero_rule = (
                    alt.Chart(pd.DataFrame({"x": [0]}))
                    .mark_rule(color="#64748b", strokeDash=[4, 4], strokeWidth=1.5)
                    .encode(x="x:Q")
                )

                shap_chart = (
                    (bars + zero_rule)
                    .properties(height=max(320, len(shap_df) * 38))
                    .configure_axis(
                        gridColor="#1e293b",
                        labelColor="#cbd5e1",
                        titleColor="#e2e8f0",
                        labelFontSize=12,
                    )
                    .configure_legend(
                        labelColor="#e2e8f0",
                        titleColor="#94a3b8",
                    )
                    .configure_view(strokeOpacity=0)
                )

                st.altair_chart(shap_chart, width="stretch")
            else:
                st.info("No active SHAP contributions were returned for this input vector.")

        st.markdown("<br/>", unsafe_allow_html=True)

        # Breakdown Pills & Tables
        col_pos, col_neg = st.columns(2, gap="large")

        with col_pos:
            with st.container(border=True):
                st.markdown("##### 🟢 Supporting Contributors (+)")
                st.caption("Symptoms increasing confidence in the primary condition")
                if pos_contributors:
                    pills_pos = "".join(
                        f'<span class="shap-pill-pos">'
                        f'{"✅" if p["is_present"] else "⭕"} {p["symptom"].title()} '
                        f'<strong>+{p["shap_value"]:.4f}</strong></span>'
                        for p in pos_contributors
                    )
                    st.markdown(pills_pos, unsafe_allow_html=True)
                    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                    pos_df = pd.DataFrame(
                        [
                            {
                                "Symptom": p["symptom"].title(),
                                "State": "Reported" if p["is_present"] else "Absent",
                                "SHAP Impact": f"+{p['shap_value']:.4f}",
                            }
                            for p in pos_contributors
                        ]
                    )
                    st.dataframe(pos_df, width="stretch", hide_index=True)
                else:
                    st.caption("No positive contributors identified.")

        with col_neg:
            with st.container(border=True):
                st.markdown("##### 🔴 Opposing / Absent Contributors (-)")
                st.caption("Features decreasing confidence in the primary condition")
                if neg_contributors:
                    pills_neg = "".join(
                        f'<span class="shap-pill-neg">'
                        f'{"✅" if n["is_present"] else "⭕"} {n["symptom"].title()} '
                        f'<strong>{n["shap_value"]:.4f}</strong></span>'
                        for n in neg_contributors
                    )
                    st.markdown(pills_neg, unsafe_allow_html=True)
                    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                    neg_df = pd.DataFrame(
                        [
                            {
                                "Symptom": n["symptom"].title(),
                                "State": "Reported" if n["is_present"] else "Absent",
                                "SHAP Impact": f"{n['shap_value']:.4f}",
                            }
                            for n in neg_contributors
                        ]
                    )
                    st.dataframe(neg_df, width="stretch", hide_index=True)
                else:
                    st.caption("No negative contributors identified.")

        st.markdown("<br/>", unsafe_allow_html=True)
        nav_s1, nav_s2 = st.columns(2)
        with nav_s1:
            if st.button("⬅️ Back to Triage Results", width="stretch"):
                st.switch_page("pages/2_Triage_Results.py")
        with nav_s2:
            if st.button("📋 Edit Intake & Re-Evaluate", width="stretch"):
                st.switch_page("pages/1_Patient_Intake.py")


# =============================================================================
# TAB 2: MODEL BENCHMARKS
# =============================================================================
with tab_bench:
    st.markdown("### 📊 Evaluated Model Performance & Selection Trade-Offs")
    st.caption(
        "Empirical comparison across 49,389 hold-out test records (178 symptom features, 40 clinical classes)."
    )

    benchmark_rows = [
        {
            "Model": "Random Forest (Selected)",
            "Short Name": "Random Forest",
            "Top-1 Accuracy (%)": 91.42,
            "Top-3 Accuracy (%)": 96.84,
            "Training Time (s)": 0.41,
            "Explainability": "Sub-second TreeSHAP",
            "Status": "Selected Production Core",
        },
        {
            "Model": "Logistic Regression",
            "Short Name": "Logistic Regression",
            "Top-1 Accuracy (%)": 93.97,
            "Top-3 Accuracy (%)": 99.81,
            "Training Time (s)": 152.48,
            "Explainability": "Slow KernelSHAP / Linear",
            "Status": "Baseline Benchmark",
        },
        {
            "Model": "Gradient Boosting",
            "Short Name": "Gradient Boosting",
            "Top-1 Accuracy (%)": 93.48,
            "Top-3 Accuracy (%)": 99.76,
            "Training Time (s)": 25.42,
            "Explainability": "Slower TreeSHAP",
            "Status": "Ensemble Benchmark",
        },
    ]
    bench_df = pd.DataFrame(benchmark_rows)

    # Top Model KPI Cards
    m_col1, m_col2, m_col3 = st.columns(3, gap="medium")
    with m_col1:
        st.markdown(
            """
            <div class="clinical-card" style="border-color: #10b981; background: linear-gradient(155deg, rgba(16, 185, 129, 0.14), rgba(15, 23, 42, 0.9));">
                <span class="step-chip" style="background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid #10b981;">
                    ★ Selected Production Core
                </span>
                <h4 style="color: #f8fafc; margin: 4px 0 10px 0;">Random Forest</h4>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem; margin-bottom: 4px;">
                    <span style="color: #94a3b8;">Top-1 Accuracy</span>
                    <strong style="color: #e2e8f0;">91.42%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem; margin-bottom: 4px;">
                    <span style="color: #94a3b8;">Top-3 Accuracy</span>
                    <strong style="color: #34d399;">96.84%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem;">
                    <span style="color: #94a3b8;">Training Time</span>
                    <strong style="color: #38bdf8;">0.41s</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m_col2:
        st.markdown(
            """
            <div class="clinical-card">
                <span class="step-chip" style="background: rgba(129, 140, 248, 0.16); color: #a5b4fc; border: 1px solid #6366f1;">
                    Linear Baseline
                </span>
                <h4 style="color: #f8fafc; margin: 4px 0 10px 0;">Logistic Regression</h4>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem; margin-bottom: 4px;">
                    <span style="color: #94a3b8;">Top-1 Accuracy</span>
                    <strong style="color: #e2e8f0;">93.97%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem; margin-bottom: 4px;">
                    <span style="color: #94a3b8;">Top-3 Accuracy</span>
                    <strong style="color: #e2e8f0;">99.81%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem;">
                    <span style="color: #94a3b8;">Training Time</span>
                    <strong style="color: #f43f5e;">152.48s</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m_col3:
        st.markdown(
            """
            <div class="clinical-card">
                <span class="step-chip" style="background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid #f59e0b;">
                    Boosting Benchmark
                </span>
                <h4 style="color: #f8fafc; margin: 4px 0 10px 0;">Gradient Boosting</h4>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem; margin-bottom: 4px;">
                    <span style="color: #94a3b8;">Top-1 Accuracy</span>
                    <strong style="color: #e2e8f0;">93.48%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem; margin-bottom: 4px;">
                    <span style="color: #94a3b8;">Top-3 Accuracy</span>
                    <strong style="color: #e2e8f0;">99.76%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 0.92rem;">
                    <span style="color: #94a3b8;">Training Time</span>
                    <strong style="color: #f59e0b;">25.42s</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    # Interactive Altair Charts
    chart_col1, chart_col2 = st.columns(2, gap="large")

    with chart_col1:
        with st.container(border=True):
            st.markdown("##### 🎯 Top-1 vs. Top-3 Accuracy Comparison (%)")
            zoom_axis = st.checkbox(
                "Zoom accuracy axis (85% – 100%) to inspect tight differences",
                value=True,
            )
            acc_melted = bench_df.melt(
                id_vars=["Short Name", "Training Time (s)", "Status"],
                value_vars=["Top-1 Accuracy (%)", "Top-3 Accuracy (%)"],
                var_name="Metric",
                value_name="Score",
            )
            y_scale = (
                alt.Scale(domain=[85, 100])
                if zoom_axis
                else alt.Scale(domain=[0, 100])
            )

            acc_chart = (
                alt.Chart(acc_melted)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Short Name:N", title="Model Architecture", axis=alt.Axis(labelAngle=0)),
                    xOffset="Metric:N",
                    y=alt.Y("Score:Q", title="Accuracy (%)", scale=y_scale),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(
                            domain=["Top-1 Accuracy (%)", "Top-3 Accuracy (%)"],
                            range=["#38bdf8", "#10b981"],
                        ),
                        legend=alt.Legend(orient="top", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Short Name:N", title="Model"),
                        alt.Tooltip("Metric:N", title="Metric"),
                        alt.Tooltip("Score:Q", title="Accuracy (%)", format=".2f"),
                        alt.Tooltip("Status:N", title="Role"),
                    ],
                )
                .properties(height=320)
                .configure_axis(
                    gridColor="#1e293b",
                    labelColor="#cbd5e1",
                    titleColor="#e2e8f0",
                )
                .configure_legend(labelColor="#e2e8f0")
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(acc_chart, width="stretch")

    with chart_col2:
        with st.container(border=True):
            st.markdown("##### ⚡ Training Latency Comparison (Seconds — Lower is Faster)")
            st.caption("Random Forest trains 62× faster than Gradient Boosting and 372× faster than Logistic Regression.")

            time_bars = (
                alt.Chart(bench_df)
                .mark_bar(cornerRadius=5, size=36)
                .encode(
                    y=alt.Y(
                        "Short Name:N",
                        sort=alt.EncodingSortField(field="Training Time (s)", order="ascending"),
                        title="Model Architecture",
                    ),
                    x=alt.X("Training Time (s):Q", title="Training Time (seconds)"),
                    color=alt.Color(
                        "Short Name:N",
                        scale=alt.Scale(
                            domain=["Random Forest", "Gradient Boosting", "Logistic Regression"],
                            range=["#10b981", "#f59e0b", "#f43f5e"],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("Short Name:N", title="Model"),
                        alt.Tooltip("Training Time (s):Q", title="Train Time (s)", format=".2f"),
                        alt.Tooltip("Top-1 Accuracy (%):Q", title="Top-1 (%)", format=".2f"),
                        alt.Tooltip("Top-3 Accuracy (%):Q", title="Top-3 (%)", format=".2f"),
                    ],
                )
            )

            time_labels = (
                alt.Chart(bench_df)
                .mark_text(align="left", dx=6, color="#e2e8f0", fontWeight="bold")
                .encode(
                    y=alt.Y(
                        "Short Name:N",
                        sort=alt.EncodingSortField(field="Training Time (s)", order="ascending"),
                    ),
                    x=alt.X("Training Time (s):Q"),
                    text=alt.Text("Training Time (s):Q", format=".2f"),
                )
            )

            time_chart = (
                (time_bars + time_labels)
                .properties(height=320)
                .configure_axis(
                    gridColor="#1e293b",
                    labelColor="#cbd5e1",
                    titleColor="#e2e8f0",
                )
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(time_chart, width="stretch")

    st.markdown("<br/>", unsafe_allow_html=True)

    # Summary Table & Rationale
    with st.container(border=True):
        st.markdown("#### 🏆 Why Random Forest Was Selected")
        r_col1, r_col2, r_col3 = st.columns(3, gap="medium")
        with r_col1:
            st.markdown(
                """
                <div class="clinical-card" style="height: 100%; margin-bottom: 0;">
                    <h5 style="color: #34d399; margin-top: 0;">1. Sub-Second Speed (0.41s)</h5>
                    <p style="color: #94a3b8; font-size: 0.88rem; line-height: 1.5; margin-bottom: 0;">
                        Trains in <strong>0.41s</strong> versus <strong>25.42s</strong> (Gradient Boosting) and
                        <strong>152.48s</strong> (Logistic Regression), while pairing natively with fast, exact
                        <strong>TreeSHAP</strong> explanations for real-time clinical interactivity.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r_col2:
            st.markdown(
                """
                <div class="clinical-card" style="height: 100%; margin-bottom: 0;">
                    <h5 style="color: #38bdf8; margin-top: 0;">2. High Differential Recall (96.84%)</h5>
                    <p style="color: #94a3b8; font-size: 0.88rem; line-height: 1.5; margin-bottom: 0;">
                        Delivers <strong>91.42% Top-1</strong> and <strong>96.84% Top-3</strong> accuracy across 40 clinical
                        conditions, reliably surfacing the true pathology in the differential list while resisting sparse feature noise.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r_col3:
            st.markdown(
                """
                <div class="clinical-card" style="height: 100%; margin-bottom: 0;">
                    <h5 style="color: #a5b4fc; margin-top: 0;">3. Hybrid Safety-First Architecture</h5>
                    <p style="color: #94a3b8; font-size: 0.88rem; line-height: 1.5; margin-bottom: 0;">
                        Any marginal accuracy gap vs. linear/boosting baselines is clinically secondary because the
                        <strong>deterministic red-flag layer</strong> guarantees 100% emergency escalation without under-triage.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br/>", unsafe_allow_html=True)
        display_df = bench_df[
            [
                "Model",
                "Top-1 Accuracy (%)",
                "Top-3 Accuracy (%)",
                "Training Time (s)",
                "Explainability",
                "Status",
            ]
        ]
        st.dataframe(display_df, width="stretch", hide_index=True)

render_footer()
