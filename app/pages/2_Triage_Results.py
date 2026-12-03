"""
Triage Results Page: Risk Stratification, Safety Override Alerts & Differential Diagnosis.
SmartHealth Triage Multi-Page Application (app/pages/2_Triage_Results.py).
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

from ui_utils import (  # noqa: E402
    configure_page,
    render_header,
    render_disclaimer_banner,
    render_footer,
    reset_for_new_assessment,
)


# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & CHROME
# -----------------------------------------------------------------------------
configure_page(
    page_title="Triage Results | SmartHealth Triage",
    page_icon="📊",
)

render_header(
    title="Clinical Triage Assessment",
    subtitle="Risk stratification, deterministic safety status, and Top-3 differential probabilities",
    badge_text="Step 2 of 3 • Clinical Output",
)
render_disclaimer_banner()


# -----------------------------------------------------------------------------
# GRACEFUL FALLBACK WHEN NO ASSESSMENT HAS BEEN RUN YET
# -----------------------------------------------------------------------------
assessment = st.session_state.get("assessment_result")
patient = st.session_state.get("assessment_patient")

if not assessment or not patient:
    st.markdown(
        """
        <div class="empty-state-card">
            <div style="font-size: 2.2rem; margin-bottom: 10px;">🩺</div>
            <h3 style="color: #f8fafc; margin: 0 0 8px 0;">No Patient Assessment Loaded Yet</h3>
            <p style="color: #94a3b8; font-size: 0.95rem; max-width: 560px; margin: 0 auto;">
                Complete the structured clinical intake form (or load one of the 1-click clinical presets)
                to generate a triage urgency tier, Top-3 differential diagnosis, and TreeSHAP explainability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_fb1, col_fb2, col_fb3 = st.columns([1, 1.4, 1])
    with col_fb2:
        if st.button("📋 Go to Patient Intake", type="primary", width="stretch"):
            st.switch_page("pages/1_Patient_Intake.py")
        if st.button("🏠 Back to Home Overview", width="stretch"):
            st.switch_page("app.py")

    render_footer()
    st.stop()


# -----------------------------------------------------------------------------
# EXTRACT ASSESSMENT FIELDS SAFELY
# -----------------------------------------------------------------------------
triage_level = assessment.get("triage_level", "MODERATE")
safety_override = bool(assessment.get("safety_override", False))
primary_condition = assessment.get("primary_condition", "Undetermined")
primary_conf = float(assessment.get("primary_confidence", 0.0))
top_conditions = assessment.get("top_conditions", [])
red_flag_alerts = assessment.get("red_flag_alerts", [])
guidance = assessment.get("clinical_guidance", "")
disclaimer_text = assessment.get("clinical_disclaimer", "")

age = patient.get("age", "-")
sex = patient.get("sex", "Unspecified")
symptoms = patient.get("symptoms", [])
duration = patient.get("duration", "-")
severity = patient.get("severity", "-")
active_red_flags = patient.get("red_flags", [])
timestamp = patient.get("timestamp", "")


# -----------------------------------------------------------------------------
# 1. PATIENT SNAPSHOT BAR
# -----------------------------------------------------------------------------
st.markdown(f"### 📊 Patient Assessment Snapshot")
if timestamp:
    st.caption(f"Assessment generated at `{timestamp}` • Active binary indicators: **{assessment.get('active_features_count', len(symptoms))} / 178**")

col_p1, col_p2, col_p3, col_p4, col_p5 = st.columns(5)
with col_p1:
    st.markdown(
        f"""
        <div class="patient-stat">
            <div class="patient-stat-num">{age} <span style="font-size: 0.85rem; color: #94a3b8;">yrs</span></div>
            <div class="patient-stat-label">Patient Age</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_p2:
    st.markdown(
        f"""
        <div class="patient-stat">
            <div class="patient-stat-num">{str(sex).split()[0]}</div>
            <div class="patient-stat-label">Biological Sex</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_p3:
    st.markdown(
        f"""
        <div class="patient-stat">
            <div class="patient-stat-num">{len(symptoms)}</div>
            <div class="patient-stat-label">Symptoms Reported</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_p4:
    st.markdown(
        f"""
        <div class="patient-stat">
            <div class="patient-stat-num" style="font-size: 1.05rem;">{duration}</div>
            <div class="patient-stat-label">{str(severity).split()[0]} Severity</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_p5:
    rf_count = len(red_flag_alerts) if safety_override else len(active_red_flags)
    rf_color = "#ef4444" if rf_count > 0 else "#10b981"
    st.markdown(
        f"""
        <div class="patient-stat" style="border-color: {rf_color};">
            <div class="patient-stat-num" style="color: {rf_color};">{rf_count}</div>
            <div class="patient-stat-label">Red Flags Active</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br/>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. PULSING CRIMSON EMERGENCY OVERRIDE BANNER (IF TRIGGERED)
# -----------------------------------------------------------------------------
if safety_override:
    flags_html = "".join(f"<li><strong>{rf}</strong></li>" for rf in red_flag_alerts)
    st.markdown(
        f"""
        <div class="override-alert-box">
            <div class="override-title">
                <span>🚨</span> CLINICAL SAFETY OVERRIDE ACTIVATED (DETERMINISTIC RED-FLAG ENGINE)
            </div>
            <div style="font-size: 0.95rem; line-height: 1.5; color: #fee2e2;">
                <strong>Immediate Emergency Department Care Required.</strong>
                The patient intake triggered one or more acute clinical red flags. Regardless of the machine learning
                model's statistical probability distribution, this case has been deterministically escalated to
                <strong>EMERGENCY PRIORITY</strong> to prevent missed life-threatening presentations.
            </div>
            <div style="margin-top: 12px; font-size: 0.9rem; background: rgba(0, 0, 0, 0.28); padding: 12px 16px; border-radius: 8px;">
                <span style="color: #fca5a5; font-weight: 700;">Triggered Red-Flag Indicators:</span>
                <ul style="margin: 6px 0 0 0; padding-left: 20px; color: #ffffff;">
                    {flags_html}
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# 3. COLOR-CODED TRIAGE LEVEL CARD
# -----------------------------------------------------------------------------
badge_class = {
    "LOW": "triage-badge-low",
    "MODERATE": "triage-badge-moderate",
    "HIGH": "triage-badge-high",
    "EMERGENCY": "triage-badge-emergency",
}.get(triage_level, "triage-badge-moderate")

pill_class = {
    "LOW": "pill-low",
    "MODERATE": "pill-moderate",
    "HIGH": "pill-high",
    "EMERGENCY": "pill-emergency",
}.get(triage_level, "pill-moderate")

timeframe_text = {
    "LOW": "Routine Care • Outpatient or Self-Limiting Management",
    "MODERATE": "Evaluate within 48–72 Hours • Primary Care Clinic",
    "HIGH": "Evaluate within 12–24 Hours • Same-Day Urgent Care",
    "EMERGENCY": "IMMEDIATE Clinical Intervention • Call 108 / Emergency Room",
}.get(triage_level, "Clinical Evaluation Recommended")

safety_status_html = (
    '<strong style="color: #ef4444;">OVERRIDDEN BY RULE ENGINE</strong>'
    if safety_override
    else '<strong style="color: #10b981;">ML-DERIVED ALIGNMENT</strong>'
)

st.markdown(
    f"""
    <div class="triage-badge-container {badge_class}">
        <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;">
            <div style="display: flex; align-items: center; gap: 14px; flex-wrap: wrap;">
                <span class="triage-pill {pill_class}">TRIAGE LEVEL: {triage_level}</span>
                <span style="font-weight: 700; font-size: 1.12rem; color: #f8fafc;">{timeframe_text}</span>
            </div>
            <div style="font-size: 0.84rem; color: #94a3b8;">
                Safety Status: {safety_status_html}
            </div>
        </div>
        <div style="font-size: 0.95rem; color: #e2e8f0; margin-top: 6px; line-height: 1.55;">
            {guidance}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# 4. TOP-3 DIFFERENTIAL DIAGNOSIS & TAILORED CLINICAL GUIDANCE
# -----------------------------------------------------------------------------
col_diff, col_guide = st.columns([1.15, 1.0], gap="large")

with col_diff:
    st.markdown("#### 🎯 Top-3 Differential Diagnosis")
    st.caption("Scikit-Learn multi-class softmax probability distribution")

    rank_labels = ["Primary Diagnostic Match", "Secondary Differential", "Tertiary Differential"]
    rank_colors = ["#38bdf8", "#818cf8", "#94a3b8"]

    for i, cond_info in enumerate(top_conditions):
        c_name = cond_info["condition"]
        c_prob = float(cond_info["probability"])
        c_pct = float(cond_info["confidence_percent"])
        r_label = rank_labels[i] if i < len(rank_labels) else f"Rank #{i + 1}"
        r_color = rank_colors[i] if i < len(rank_colors) else "#94a3b8"

        st.markdown(
            f"""
            <div class="condition-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span style="font-size: 0.74rem; font-weight: 700; color: {r_color}; text-transform: uppercase; letter-spacing: 0.05em;">
                            #{i + 1} • {r_label}
                        </span>
                        <div class="condition-title">{c_name}</div>
                    </div>
                    <div style="text-align: right;">
                        <span style="font-size: 1.32rem; font-weight: 800; color: {r_color};">{c_pct:.1f}%</span>
                        <div style="font-size: 0.7rem; color: #94a3b8;">Probability</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(float(min(max(c_prob, 0.0), 1.0)))

with col_guide:
    st.markdown("#### 🩺 Tailored Next-Step Clinical Guidance")
    st.caption("Actionable care pathway synthesized from triage tier and intake context")

    recommended_setting = {
        "EMERGENCY": "Emergency Department / Call 108 Immediately",
        "HIGH": "Urgent Care Clinic (Within 12–24 Hours)",
        "MODERATE": "Primary Care Clinic (Within 48–72 Hours)",
        "LOW": "Supportive Home Care / Routine Primary Care Follow-Up",
    }.get(triage_level, "Primary Care Evaluation")

    escalation_note = (
        "Do not delay emergency transport or attempt to drive yourself."
        if triage_level == "EMERGENCY"
        else "Seek immediate emergency care if shortness of breath, chest tightness, confusion, or high fever develops."
    )

    st.markdown(
        f"""
        <div class="clinical-card" style="font-size: 0.92rem; line-height: 1.65;">
            <div style="margin-bottom: 10px;">
                <span style="color: #94a3b8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em;">Primary ML Match</span><br/>
                <strong style="color: #38bdf8; font-size: 1.08rem; text-transform: capitalize;">{primary_condition}</strong>
                <span style="color: #94a3b8;">({primary_conf:.1f}% confidence)</span>
            </div>
            <div style="margin-bottom: 10px;">
                <span style="color: #94a3b8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em;">Recommended Care Setting</span><br/>
                <strong style="color: #f8fafc;">{recommended_setting}</strong>
            </div>
            <div style="margin-bottom: 10px;">
                <span style="color: #94a3b8; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em;">Reported Context</span><br/>
                Age <strong>{age}</strong> ({sex}) • Duration: <strong>{duration}</strong> • Severity: <strong>{severity}</strong>
            </div>
            <div style="background: rgba(15, 23, 42, 0.75); border: 1px solid #334155; border-radius: 10px; padding: 10px 14px; margin-top: 8px; color: #cbd5e1;">
                <strong>Monitoring Advice:</strong> {escalation_note}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📋 View Reported Symptoms & Safety Audit Details"):
        if symptoms:
            chips_html = "".join(f'<span class="symptom-chip">{s}</span>' for s in symptoms)
            st.markdown(f"**Reported Symptoms ({len(symptoms)}):**<br/>{chips_html}", unsafe_allow_html=True)
        else:
            st.caption("No non-red-flag symptoms were selected; assessment driven by emergency red-flag checklist.")
        st.markdown("---")
        st.markdown(f"**Clinical Disclaimer:** {disclaimer_text}")

st.markdown("<br/>", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 5. NAVIGATION ACTION BAR
# -----------------------------------------------------------------------------
act_1, act_2, act_3 = st.columns([1.4, 1.0, 1.0])
with act_1:
    if st.button("🔬 Explore AI Explainability & Charts", type="primary", width="stretch"):
        st.switch_page("pages/3_Visualizations.py")
with act_2:
    if st.button("✏️ Modify Current Intake", width="stretch"):
        st.switch_page("pages/1_Patient_Intake.py")
with act_3:
    if st.button("🔄 Start New Assessment", width="stretch"):
        reset_for_new_assessment()
        st.switch_page("pages/1_Patient_Intake.py")

render_footer()
