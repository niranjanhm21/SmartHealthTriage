"""
Patient Intake Page: Demographics, 178-Symptom Multi-Select, Context & Red-Flag Screen.
SmartHealth Triage Multi-Page Application (app/pages/1_Patient_Intake.py).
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

import streamlit as st  # noqa: E402

from src.inference import predict_triage_assessment  # noqa: E402
from ui_utils import (  # noqa: E402
    configure_page,
    render_header,
    render_disclaimer_banner,
    render_footer,
    load_symptom_vocabulary,
    apply_intake_preset,
    record_assessment_timestamp,
    CLINICAL_PRESETS,
    DURATION_OPTIONS,
    SEVERITY_OPTIONS,
    SEX_OPTIONS,
    RED_FLAG_OPTIONS,
)


# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & CHROME
# -----------------------------------------------------------------------------
configure_page(
    page_title="Patient Intake | SmartHealth Triage",
    page_icon="📋",
)

# Show any queued toast notification from preset/clear actions
if st.session_state.get("pending_toast"):
    st.toast(st.session_state.pop("pending_toast"))

render_header(
    title="Patient Clinical Intake",
    subtitle="Structured capture of patient demographics, 178 symptom indicators, and emergency red flags",
    badge_text="Step 1 of 3 • Clinical Intake",
)
render_disclaimer_banner()


# -----------------------------------------------------------------------------
# LOAD SYMPTOMS & HYDRATE WIDGET STATE FROM PERSISTENT INTAKE DATA
# -----------------------------------------------------------------------------
available_symptoms = load_symptom_vocabulary()
intake = st.session_state["intake_data"]

if "w_age" not in st.session_state:
    st.session_state["w_age"] = int(intake.get("age", 48))
if "w_sex" not in st.session_state or st.session_state["w_sex"] not in SEX_OPTIONS:
    st.session_state["w_sex"] = intake.get("sex", SEX_OPTIONS[0])
if "w_duration" not in st.session_state or st.session_state["w_duration"] not in DURATION_OPTIONS:
    st.session_state["w_duration"] = intake.get("duration", DURATION_OPTIONS[1])
if "w_severity" not in st.session_state or st.session_state["w_severity"] not in SEVERITY_OPTIONS:
    st.session_state["w_severity"] = intake.get("severity", SEVERITY_OPTIONS[1])
if "w_symptoms" not in st.session_state:
    st.session_state["w_symptoms"] = [
        s for s in intake.get("symptoms", []) if s in available_symptoms
    ]

for rf in RED_FLAG_OPTIONS:
    rf_widget_key = f"w_rf_{rf['id']}"
    if rf_widget_key not in st.session_state:
        st.session_state[rf_widget_key] = rf["id"] in intake.get("red_flags", [])


# -----------------------------------------------------------------------------
# 1. QUICK 1-CLICK CLINICAL DEMO PRESETS
# -----------------------------------------------------------------------------
with st.container(border=True):
    st.markdown("#### ⚡ Quick Clinical Demo Presets")
    st.caption("Populate realistic clinical vignettes in one click, or clear all fields.")

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    if p_col1.button(
        CLINICAL_PRESETS["chest_agony"]["label"],
        help=CLINICAL_PRESETS["chest_agony"]["help"],
        width="stretch",
    ):
        st.session_state["pending_toast"] = apply_intake_preset("chest_agony", available_symptoms)
        st.rerun()

    if p_col2.button(
        CLINICAL_PRESETS["pneumonia"]["label"],
        help=CLINICAL_PRESETS["pneumonia"]["help"],
        width="stretch",
    ):
        st.session_state["pending_toast"] = apply_intake_preset("pneumonia", available_symptoms)
        st.rerun()

    if p_col3.button(
        CLINICAL_PRESETS["mild_allergy"]["label"],
        help=CLINICAL_PRESETS["mild_allergy"]["help"],
        width="stretch",
    ):
        st.session_state["pending_toast"] = apply_intake_preset("mild_allergy", available_symptoms)
        st.rerun()

    if p_col4.button(
        "🔄 Reset Form",
        help="Clear all selected symptoms, red flags, and reset defaults",
        width="stretch",
    ):
        st.session_state["pending_toast"] = apply_intake_preset("reset", available_symptoms)
        st.rerun()

st.markdown("<br/>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. DEMOGRAPHICS, CONTEXT & SYMPTOM SELECTION
# -----------------------------------------------------------------------------
col_demo, col_sym = st.columns([1.0, 1.55], gap="large")

with col_demo:
    with st.container(border=True):
        st.markdown('<span class="section-header-pill">👤 Demographics & Context</span>', unsafe_allow_html=True)
        st.markdown("#### Patient Profile")

        age = st.slider(
            "Patient Age (Years)",
            min_value=1,
            max_value=100,
            step=1,
            key="w_age",
        )
        sex = st.radio(
            "Biological Sex",
            options=SEX_OPTIONS,
            horizontal=True,
            key="w_sex",
        )

        st.markdown("---")
        st.markdown("#### Temporal & Severity Context")
        duration = st.selectbox(
            "Symptom Duration",
            options=DURATION_OPTIONS,
            key="w_duration",
        )
        severity = st.selectbox(
            "Self-Reported Severity",
            options=SEVERITY_OPTIONS,
            key="w_severity",
        )

with col_sym:
    with st.container(border=True):
        hdr_left, hdr_right = st.columns([2.2, 1.0], vertical_alignment="center")
        with hdr_left:
            st.markdown(
                f'<span class="section-header-pill">🔍 Symptom Vector ({len(available_symptoms)} Features)</span>',
                unsafe_allow_html=True,
            )
            st.markdown("#### Reported Symptoms")
        with hdr_right:
            if st.button("🧹 Clear Symptoms", width="stretch", disabled=len(st.session_state["w_symptoms"]) == 0):
                st.session_state["w_symptoms"] = []
                st.session_state["intake_data"]["symptoms"] = []
                st.session_state["pending_toast"] = "Cleared selected symptoms."
                st.rerun()

        selected_symptoms = st.multiselect(
            "Search and select all symptoms reported by the patient:",
            options=available_symptoms,
            placeholder="Type to search from 178 standardized clinical symptoms...",
            help="Loaded dynamically from datasets/symptom_features.txt.",
            key="w_symptoms",
        )

        # Interactive symptom counter & chip preview
        sym_count = len(selected_symptoms)
        counter_color = "#38bdf8" if sym_count > 0 else "#94a3b8"
        st.markdown(
            f"""
            <div style="display: flex; align-items: center; justify-content: space-between; margin: 8px 0 6px 0;">
                <span style="font-size: 0.84rem; color: #94a3b8;">Active Clinical Indicators</span>
                <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; font-weight: 700; color: {counter_color}; background: rgba(15, 23, 42, 0.85); border: 1px solid #334155; padding: 3px 10px; border-radius: 9999px;">
                    {sym_count} / {len(available_symptoms)} selected
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if selected_symptoms:
            chips_html = "".join(
                f'<span class="symptom-chip">{sym}</span>' for sym in selected_symptoms
            )
            st.markdown(f'<div style="margin-top: 6px;">{chips_html}</div>', unsafe_allow_html=True)
        else:
            st.caption("No symptoms selected yet. Search above or load a clinical preset.")

st.markdown("<br/>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 3. HIGHLIGHTED EMERGENCY RED-FLAG CHECKLIST
# -----------------------------------------------------------------------------
with st.container(border=True):
    rf_hdr_left, rf_hdr_right = st.columns([3.0, 1.0], vertical_alignment="center")
    with rf_hdr_left:
        st.markdown(
            """
            <div class="red-flag-header-box">
                <div style="font-size: 1.05rem; font-weight: 800; color: #fecaca;">
                    🚨 Emergency Red-Flag Safety Screen (Deterministic Override)
                </div>
                <div style="font-size: 0.85rem; color: #fca5a5; margin-top: 4px;">
                    Checking any indicator below deterministically escalates the assessment to <strong>EMERGENCY</strong> priority,
                    overriding machine learning probability scores to prevent under-triage.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with rf_hdr_right:
        active_rf_preview = sum(
            1 for rf in RED_FLAG_OPTIONS if st.session_state.get(f"w_rf_{rf['id']}", False)
        )
        rf_badge_color = "#ef4444" if active_rf_preview > 0 else "#10b981"
        st.markdown(
            f"""
            <div class="patient-stat" style="border-color: {rf_badge_color}; margin-bottom: 8px;">
                <div class="patient-stat-num" style="color: {rf_badge_color};">{active_rf_preview}</div>
                <div class="patient-stat-label">Red Flags Checked</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Clear Red Flags", width="stretch", disabled=active_rf_preview == 0):
            for rf in RED_FLAG_OPTIONS:
                st.session_state[f"w_rf_{rf['id']}"] = False
            st.session_state["intake_data"]["red_flags"] = []
            st.session_state["pending_toast"] = "Cleared emergency red flags."
            st.rerun()

    rf_col1, rf_col2 = st.columns(2, gap="medium")
    selected_red_flags = []
    for idx, rf in enumerate(RED_FLAG_OPTIONS):
        target_col = rf_col1 if idx % 2 == 0 else rf_col2
        with target_col:
            checked = st.checkbox(
                rf["label"],
                key=f"w_rf_{rf['id']}",
                help=rf["description"],
            )
            st.caption(rf["description"])
            if checked:
                selected_red_flags.append(rf["id"])


# Synchronize persistent intake_data on every interaction
st.session_state["intake_data"] = {
    "age": age,
    "sex": sex,
    "symptoms": list(selected_symptoms),
    "duration": duration,
    "severity": severity,
    "red_flags": list(selected_red_flags),
}

st.markdown("<br/>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 4. RUN CLINICAL TRIAGE ASSESSMENT CTA
# -----------------------------------------------------------------------------
action_col1, action_col2 = st.columns([2.2, 1.0], vertical_alignment="center")
with action_col1:
    st.markdown(
        f"**Ready Summary:** Age **{age}** ({sex.split()[0]}) • "
        f"**{len(selected_symptoms)}** symptoms • **{len(selected_red_flags)}** red flags • "
        f"Duration: *{duration}* • Severity: *{severity}*"
    )
with action_col2:
    run_clicked = st.button(
        "🩺 Run Clinical Triage Assessment",
        type="primary",
        width="stretch",
    )

if run_clicked:
    if not selected_symptoms and not selected_red_flags:
        st.warning(
            "Please select at least one reported symptom or emergency red flag (or choose a Quick Preset above) before running the assessment."
        )
    else:
        with st.spinner("Executing ML inference, deterministic safety check, and TreeSHAP attribution..."):
            assessment = predict_triage_assessment(
                reported_symptoms=selected_symptoms,
                user_red_flags=selected_red_flags,
                top_k=3,
            )

        st.session_state["assessment_result"] = assessment
        st.session_state["assessment_patient"] = {
            "age": age,
            "sex": sex,
            "symptoms": list(selected_symptoms),
            "duration": duration,
            "severity": severity,
            "red_flags": list(selected_red_flags),
            "timestamp": record_assessment_timestamp(),
        }
        st.switch_page("pages/2_Triage_Results.py")

render_footer()
