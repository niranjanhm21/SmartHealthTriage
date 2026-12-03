"""
SmartHealth Triage: Explainable Decision-Support & Risk Stratification Dashboard.
Home / Overview Entry Point (app/app.py).
"""

import os
import sys

# Ensure project root and app directory are on Python sys.path
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import streamlit as st  # noqa: E402

from ui_utils import (  # noqa: E402
    configure_page,
    render_header,
    render_disclaimer_banner,
    render_footer,
    load_symptom_vocabulary,
    load_red_flag_map,
)


# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & CHROME
# -----------------------------------------------------------------------------
configure_page(
    page_title="SmartHealth Triage | Clinical Decision-Support",
    page_icon="🩺",
)

render_header(
    title="SmartHealth Triage",
    subtitle="Explainable Decision-Support & Clinical Risk Stratification System",
)
render_disclaimer_banner()


# -----------------------------------------------------------------------------
# SYSTEM SNAPSHOT METRICS
# -----------------------------------------------------------------------------
symptom_count = len(load_symptom_vocabulary())
red_flag_count = len(load_red_flag_map())

kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)
with kpi_1:
    st.markdown(
        f"""
        <div class="patient-stat">
            <div class="patient-stat-num">{symptom_count}</div>
            <div class="patient-stat-label">Standardized Symptoms</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with kpi_2:
    st.markdown(
        """
        <div class="patient-stat">
            <div class="patient-stat-num">40</div>
            <div class="patient-stat-label">Clinical Conditions</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with kpi_3:
    st.markdown(
        f"""
        <div class="patient-stat" style="border-color: rgba(239, 68, 68, 0.5);">
            <div class="patient-stat-num" style="color: #f87171;">{red_flag_count}</div>
            <div class="patient-stat-label">Emergency Red Flags</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with kpi_4:
    st.markdown(
        """
        <div class="patient-stat" style="border-color: rgba(16, 185, 129, 0.45);">
            <div class="patient-stat-num" style="color: #34d399;">0.41s</div>
            <div class="patient-stat-label">TreeSHAP Latency</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br/>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# VISUAL 3-STEP CLINICAL WORKFLOW
# -----------------------------------------------------------------------------
st.markdown("### 🧭 How SmartHealth Triage Works")
st.caption("A hybrid three-stage pipeline coupling statistical inference with deterministic clinical safety rails.")

col_w1, col_w2, col_w3 = st.columns(3, gap="medium")

with col_w1:
    st.markdown(
        """
        <div class="workflow-card">
            <span class="step-chip" style="background: rgba(56, 189, 248, 0.14); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.35);">
                Step 1 • Intake
            </span>
            <h4 style="color: #f8fafc; margin: 4px 0 8px 0;">📋 Patient Intake & Vectorization</h4>
            <p style="color: #94a3b8; font-size: 0.9rem; line-height: 1.55; margin-bottom: 0;">
                Capture patient demographics, symptom duration, severity, and reported complaints from the
                <strong>178-feature clinical vocabulary</strong> alongside a dedicated emergency red-flag screen.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_w2:
    st.markdown(
        """
        <div class="workflow-card">
            <span class="step-chip" style="background: rgba(129, 140, 248, 0.14); color: #a5b4fc; border: 1px solid rgba(129, 140, 248, 0.35);">
                Step 2 • Safety + ML Triage
            </span>
            <h4 style="color: #f8fafc; margin: 4px 0 8px 0;">🛡️ Dual Decision & Override Engine</h4>
            <p style="color: #94a3b8; font-size: 0.9rem; line-height: 1.55; margin-bottom: 0;">
                Computes Top-3 probable conditions via the trained classifier while enforcing
                <strong>deterministic red-flag overrides</strong> that immediately escalate acute risks to EMERGENCY.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_w3:
    st.markdown(
        """
        <div class="workflow-card">
            <span class="step-chip" style="background: rgba(52, 211, 153, 0.14); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.35);">
                Step 3 • Explainability
            </span>
            <h4 style="color: #f8fafc; margin: 4px 0 8px 0;">🔬 TreeSHAP & Model Benchmarks</h4>
            <p style="color: #94a3b8; font-size: 0.9rem; line-height: 1.55; margin-bottom: 0;">
                Inspect local Shapley attributions showing which present or absent symptoms drove the match,
                and review comparative accuracy and latency benchmarks across evaluated models.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br/>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# PRIMARY CALL-TO-ACTION & QUICK NAVIGATION
# -----------------------------------------------------------------------------
cta_container = st.container(border=True)
with cta_container:
    col_cta_text, col_cta_btn = st.columns([2.2, 1.2], vertical_alignment="center")
    with col_cta_text:
        st.markdown("#### Ready to evaluate a patient presentation?")
        st.markdown(
            "Launch the structured intake form to select symptoms, load clinical presets, screen for "
            "emergency red flags, and generate an explainable triage assessment."
        )
    with col_cta_btn:
        if st.button(
            "🩺 Start Patient Assessment",
            type="primary",
            width="stretch",
        ):
            st.switch_page("pages/1_Patient_Intake.py")

    has_active_assessment = st.session_state.get("assessment_result") is not None
    nav_col1, nav_col2 = st.columns(2)
    with nav_col1:
        if has_active_assessment:
            if st.button("📊 View Current Triage Results", width="stretch"):
                st.switch_page("pages/2_Triage_Results.py")
        else:
            st.button(
                "📊 Triage Results (Run Assessment First)",
                disabled=True,
                width="stretch",
            )
    with nav_col2:
        if st.button("🔬 Explore Explainability & Model Benchmarks", width="stretch"):
            st.switch_page("pages/3_Visualizations.py")

st.markdown("<br/>", unsafe_allow_html=True)

with st.expander("🔍 Clinical Safety & System Architecture Overview"):
    st.markdown(
        """
        - **Hybrid Risk Stratification:** Combines a Scikit-Learn multi-class classifier (`models/best_model.joblib`) with a deterministic clinical safety layer (`src/safety_layer.py`).
        - **Zero Under-Triage Compromise:** Any detected emergency red flag immediately overrides ML probabilities to **EMERGENCY** priority with acute care routing.
        - **Transparent Local Explainability:** Uses exact **TreeSHAP** (`src/explainability.py`) to quantify positive (supporting) and negative (opposing) symptom contributions.
        - **Validated Benchmark Foundation:** Trained and evaluated on 246,945 patient encounters across 178 standardized symptom features and the top 40 clinical conditions.
        """
    )

render_footer()
