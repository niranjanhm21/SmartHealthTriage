"""
Shared UI Utilities, Clinical Informatics Styling, and Session State Helpers.
SmartHealth Triage Multi-Page Application.
"""

import os
import sys
from datetime import datetime
from typing import Dict, List, Any

import streamlit as st

# Ensure both app/ and project root are resolvable regardless of working directory
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from src.inference import get_available_symptoms, get_emergency_red_flags  # noqa: E402


# -----------------------------------------------------------------------------
# CLINICAL CONSTANTS & PRESETS
# -----------------------------------------------------------------------------
DURATION_OPTIONS: List[str] = ["< 24 hours", "1 – 3 days", "4 – 7 days", "> 1 week"]
SEVERITY_OPTIONS: List[str] = [
    "Mild (Manageable)",
    "Moderate (Disruptive)",
    "Severe (Incapacitating)",
]
SEX_OPTIONS: List[str] = ["Male", "Female", "Other / Unspecified"]

RED_FLAG_OPTIONS: List[Dict[str, str]] = [
    {
        "id": "severe_chest_pain",
        "label": "Severe Crushing Chest Pain / Pressure",
        "description": "Pain radiating to jaw, neck, shoulder, or left arm (suspected ACS / acute MI).",
    },
    {
        "id": "difficulty_breathing",
        "label": "Severe Shortness of Breath at Rest",
        "description": "Respiratory exhaustion, inability to speak complete sentences, stridor.",
    },
    {
        "id": "hemoptysis",
        "label": "Coughing up Blood / Coffee-Ground Vomitus",
        "description": "Active pulmonary hemorrhage or acute upper GI bleeding.",
    },
    {
        "id": "sudden_paralysis",
        "label": "Sudden Weakness / Facial Droop / Paralysis",
        "description": "Acute focal neurological deficit or hemiparesis (suspected stroke / CVA).",
    },
    {
        "id": "loss_of_consciousness",
        "label": "Syncope / Sudden Fainting / Unresponsiveness",
        "description": "Transient loss of consciousness or acute stupor / mental confusion.",
    },
    {
        "id": "cyanosis",
        "label": "Cyanosis (Bluish Lips / Fingers / Face)",
        "description": "Severe arterial hypoxemia or peripheral hypoperfusion.",
    },
    {
        "id": "severe_abdominal_trauma",
        "label": "Rigid Board-Like Abdomen / Severe Agony",
        "description": "Acute peritonitis, ruptured viscus, or internal hemorrhage.",
    },
]

DEFAULT_INTAKE_STATE: Dict[str, Any] = {
    "age": 48,
    "sex": "Male",
    "symptoms": [],
    "duration": "1 – 3 days",
    "severity": "Moderate (Disruptive)",
    "red_flags": [],
}

CLINICAL_PRESETS: Dict[str, Dict[str, Any]] = {
    "chest_agony": {
        "label": "🫀 Chest Agony",
        "help": "Load acute cardiac presentation with severe chest pain red flag",
        "age": 62,
        "sex": "Male",
        "symptoms": [
            "sharp chest pain",
            "chest tightness",
            "palpitations",
            "shortness of breath",
            "sweating",
        ],
        "duration": "< 24 hours",
        "severity": "Severe (Incapacitating)",
        "red_flags": ["severe_chest_pain"],
    },
    "pneumonia": {
        "label": "🫁 Pneumonia",
        "help": "Load acute respiratory infection presentation",
        "age": 54,
        "sex": "Female",
        "symptoms": [
            "cough",
            "shortness of breath",
            "fever",
            "sharp chest pain",
            "chills",
        ],
        "duration": "4 – 7 days",
        "severity": "Moderate (Disruptive)",
        "red_flags": [],
    },
    "mild_allergy": {
        "label": "🤧 Mild Allergy",
        "help": "Load mild allergic rhinitis / conjunctivitis presentation",
        "age": 27,
        "sex": "Female",
        "symptoms": [
            "nasal congestion",
            "sneezing",
            "cough",
            "itchy eyes",
        ],
        "duration": "1 – 3 days",
        "severity": "Mild (Manageable)",
        "red_flags": [],
    },
}


# -----------------------------------------------------------------------------
# CACHED DATA LOADERS
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_symptom_vocabulary() -> List[str]:
    """Loads and sorts the 178 standardized symptom features from datasets/symptom_features.txt."""
    return sorted(get_available_symptoms())


@st.cache_data(show_spinner=False)
def load_red_flag_map() -> Dict[str, str]:
    """Loads standardized clinical red-flag definitions from the safety layer."""
    return get_emergency_red_flags()


# -----------------------------------------------------------------------------
# SESSION STATE MANAGEMENT
# -----------------------------------------------------------------------------
def init_session_state() -> None:
    """Initializes unified session state keys across all pages."""
    if "intake_data" not in st.session_state:
        st.session_state["intake_data"] = {
            "age": DEFAULT_INTAKE_STATE["age"],
            "sex": DEFAULT_INTAKE_STATE["sex"],
            "symptoms": [],
            "duration": DEFAULT_INTAKE_STATE["duration"],
            "severity": DEFAULT_INTAKE_STATE["severity"],
            "red_flags": [],
        }

    if "assessment_result" not in st.session_state:
        st.session_state["assessment_result"] = None

    if "assessment_patient" not in st.session_state:
        st.session_state["assessment_patient"] = None


def apply_intake_preset(preset_key: str, available_symptoms: List[str]) -> str:
    """Applies a named clinical preset (or 'reset') to persistent intake_data and widget state."""
    if preset_key == "reset":
        new_data = {
            "age": DEFAULT_INTAKE_STATE["age"],
            "sex": DEFAULT_INTAKE_STATE["sex"],
            "symptoms": [],
            "duration": DEFAULT_INTAKE_STATE["duration"],
            "severity": DEFAULT_INTAKE_STATE["severity"],
            "red_flags": [],
        }
        toast_msg = "Clinical intake form reset."
    else:
        preset = CLINICAL_PRESETS[preset_key]
        valid_symptoms = [s for s in preset["symptoms"] if s in available_symptoms]
        new_data = {
            "age": preset["age"],
            "sex": preset["sex"],
            "symptoms": valid_symptoms,
            "duration": preset["duration"],
            "severity": preset["severity"],
            "red_flags": list(preset["red_flags"]),
        }
        toast_msg = f"Loaded preset: {preset['label']}"

    st.session_state["intake_data"] = new_data

    # Synchronize intake widget keys before rerun
    st.session_state["w_age"] = new_data["age"]
    st.session_state["w_sex"] = new_data["sex"]
    st.session_state["w_symptoms"] = list(new_data["symptoms"])
    st.session_state["w_duration"] = new_data["duration"]
    st.session_state["w_severity"] = new_data["severity"]
    for rf in RED_FLAG_OPTIONS:
        st.session_state[f"w_rf_{rf['id']}"] = rf["id"] in new_data["red_flags"]

    return toast_msg


def reset_for_new_assessment() -> None:
    """Clears the active assessment and resets clinical intake for a fresh patient."""
    st.session_state["assessment_result"] = None
    st.session_state["assessment_patient"] = None
    available_symptoms = load_symptom_vocabulary()
    apply_intake_preset("reset", available_symptoms)


def record_assessment_timestamp() -> str:
    """Returns formatted local timestamp for clinical audit cards."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# -----------------------------------------------------------------------------
# DARK CLINICAL INFORMATICS CSS THEME
# -----------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Base dark informatics canvas */
.stApp {
    background: radial-gradient(circle at top right, rgba(30, 58, 138, 0.16), transparent 45%),
                radial-gradient(circle at top left, rgba(14, 165, 233, 0.08), transparent 40%),
                #0c1222;
    color: #e2e8f0;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: 1px solid #1e293b;
}

[data-testid="stSidebarNav"] a {
    border-radius: 10px;
    margin: 2px 6px;
    transition: background-color 0.18s ease, transform 0.18s ease;
}

[data-testid="stSidebarNav"] a:hover {
    background-color: rgba(56, 189, 248, 0.1);
}

/* Header Container */
.header-box {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.82) 100%);
    backdrop-filter: blur(10px);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 22px 28px;
    margin-bottom: 18px;
    box-shadow: 0 10px 28px -6px rgba(0, 0, 0, 0.35);
}

.header-title {
    font-size: 1.9rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    background: linear-gradient(120deg, #38bdf8, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    padding-bottom: 4px;
}

.header-subtitle {
    font-size: 0.95rem;
    color: #94a3b8;
    margin: 0;
}

.header-badge {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: #38bdf8;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 6px 12px;
    border-radius: 8px;
    display: inline-block;
}

/* Disclaimer Banner */
.disclaimer-banner {
    background: linear-gradient(90deg, rgba(234, 179, 8, 0.12) 0%, rgba(245, 158, 11, 0.07) 100%);
    border-left: 4px solid #f59e0b;
    border-top: 1px solid rgba(245, 158, 11, 0.25);
    border-right: 1px solid rgba(245, 158, 11, 0.25);
    border-bottom: 1px solid rgba(245, 158, 11, 0.25);
    border-radius: 10px;
    padding: 12px 18px;
    margin-bottom: 22px;
    font-size: 0.86rem;
    line-height: 1.5;
    color: #fef08a;
    display: flex;
    align-items: flex-start;
    gap: 12px;
}

/* Glassmorphic clinical cards */
.clinical-card {
    background: rgba(30, 41, 59, 0.72);
    backdrop-filter: blur(8px);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 16px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
    transition: border-color 0.2s ease, transform 0.2s ease;
}

.clinical-card:hover {
    border-color: #475569;
}

.workflow-card {
    background: linear-gradient(160deg, rgba(30, 41, 59, 0.85) 0%, rgba(15, 23, 42, 0.9) 100%);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 22px;
    height: 100%;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.22);
    transition: all 0.22s ease;
}

.workflow-card:hover {
    border-color: #38bdf8;
    transform: translateY(-2px);
}

.step-chip {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 9999px;
    display: inline-block;
    margin-bottom: 10px;
}

/* Section panel headers */
.section-header-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 4px 12px;
    border-radius: 9999px;
    margin-bottom: 8px;
}

/* Red Flag Highlight Panel */
.red-flag-header-box {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.35) 0%, rgba(153, 27, 27, 0.2) 100%);
    border: 1px solid rgba(239, 68, 68, 0.45);
    border-left: 4px solid #ef4444;
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
}

/* Triage Urgency Badges */
.triage-badge-container {
    padding: 22px 24px;
    border-radius: 16px;
    margin-bottom: 20px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.25);
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.triage-badge-low {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.1) 100%);
    border: 1px solid #10b981;
}

.triage-badge-moderate {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(217, 119, 6, 0.1) 100%);
    border: 1px solid #f59e0b;
}

.triage-badge-high {
    background: linear-gradient(135deg, rgba(249, 115, 22, 0.16) 0%, rgba(234, 88, 12, 0.1) 100%);
    border: 1px solid #f97316;
}

.triage-badge-emergency {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.26) 0%, rgba(185, 28, 28, 0.2) 100%);
    border: 2px solid #ef4444;
    animation: pulse-emergency 2s infinite;
}

@keyframes pulse-emergency {
    0% {
        box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.65);
    }
    70% {
        box-shadow: 0 0 0 16px rgba(239, 68, 68, 0);
    }
    100% {
        box-shadow: 0 0 0 0 rgba(239, 68, 68, 0);
    }
}

.triage-pill {
    display: inline-block;
    font-size: 0.85rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 6px 14px;
    border-radius: 9999px;
    width: fit-content;
}

.pill-low {
    background-color: #064e3b;
    color: #6ee7b7;
    border: 1px solid #10b981;
}

.pill-moderate {
    background-color: #451a03;
    color: #fcd34d;
    border: 1px solid #f59e0b;
}

.pill-high {
    background-color: #431407;
    color: #fdba74;
    border: 1px solid #f97316;
}

.pill-emergency {
    background-color: #7f1d1d;
    color: #fca5a5;
    border: 1px solid #ef4444;
}

/* Safety Override High-Visibility Alert */
.override-alert-box {
    background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%);
    border: 2px solid #ef4444;
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 20px;
    color: #ffffff;
    box-shadow: 0 10px 25px -5px rgba(239, 68, 68, 0.45);
    animation: pulse-emergency 2.2s infinite;
}

.override-title {
    font-size: 1.12rem;
    font-weight: 800;
    display: flex;
    align-items: center;
    gap: 10px;
    color: #fee2e2;
    margin-bottom: 8px;
}

/* Differential Condition Cards */
.condition-card {
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 15px 18px;
    margin-bottom: 8px;
    transition: all 0.2s ease;
}

.condition-card:hover {
    border-color: #38bdf8;
    background: rgba(30, 41, 59, 0.96);
    transform: translateY(-1px);
}

.condition-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #f8fafc;
    text-transform: capitalize;
}

/* Stat Tiles */
.patient-stat {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 14px 16px;
    text-align: center;
    transition: border-color 0.2s ease;
}

.patient-stat:hover {
    border-color: #475569;
}

.patient-stat-num {
    font-size: 1.25rem;
    font-weight: 800;
    color: #38bdf8;
}

.patient-stat-label {
    font-size: 0.72rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 2px;
}

/* Symptom & SHAP Pill Tags */
.symptom-chip {
    display: inline-block;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #bae6fd;
    font-size: 0.8rem;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 9999px;
    margin: 3px 4px 3px 0;
}

.shap-pill-pos {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #6ee7b7;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 9999px;
    margin: 3px 5px 3px 0;
}

.shap-pill-neg {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(244, 63, 94, 0.14);
    border: 1px solid rgba(244, 63, 94, 0.45);
    color: #fda4af;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 9999px;
    margin: 3px 5px 3px 0;
}

/* Empty State Card */
.empty-state-card {
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.75));
    border: 1px dashed #475569;
    border-radius: 16px;
    padding: 36px 28px;
    text-align: center;
    margin: 18px 0;
}

/* Custom scrollbars */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #0f172a;
}
::-webkit-scrollbar-thumb {
    background: #334155;
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: #475569;
}
</style>
"""


# -----------------------------------------------------------------------------
# SHARED PAGE CHROME & COMPONENTS
# -----------------------------------------------------------------------------
def configure_page(page_title: str, page_icon: str = "🩺") -> None:
    """Configures page metadata, injects unified CSS, initializes state, and renders sidebar."""
    st.set_page_config(
        page_title=page_title,
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()
    render_sidebar_branding()


def render_sidebar_branding() -> None:
    """Renders consistent Clinical Informatics branding and live assessment status in sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 6px 4px 12px 4px;">
                <div style="font-size: 1.2rem; font-weight: 800; background: linear-gradient(120deg, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                    🩺 SmartHealth Triage
                </div>
                <div style="font-size: 0.78rem; color: #94a3b8; margin-top: 2px;">
                    Explainable Clinical Decision-Support
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")

        assessment = st.session_state.get("assessment_result")
        patient = st.session_state.get("assessment_patient")

        if assessment and patient:
            triage_level = assessment.get("triage_level", "MODERATE")
            color_map = {
                "LOW": "#10b981",
                "MODERATE": "#f59e0b",
                "HIGH": "#f97316",
                "EMERGENCY": "#ef4444",
            }
            accent = color_map.get(triage_level, "#38bdf8")
            st.markdown(
                f"""
                <div style="background: rgba(15, 23, 42, 0.85); border: 1px solid {accent}; border-radius: 12px; padding: 12px 14px; margin-bottom: 12px;">
                    <div style="font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8;">
                        Active Patient Case
                    </div>
                    <div style="font-size: 0.98rem; font-weight: 800; color: {accent}; margin: 4px 0;">
                        TRIAGE: {triage_level}
                    </div>
                    <div style="font-size: 0.8rem; color: #e2e8f0; text-transform: capitalize;">
                        Match: <strong>{assessment.get('primary_condition', 'N/A')}</strong> ({assessment.get('primary_confidence', 0.0):.1f}%)
                    </div>
                    <div style="font-size: 0.74rem; color: #94a3b8; margin-top: 4px;">
                        {patient.get('age')} yrs • {patient.get('sex', '').split()[0]} • {len(patient.get('symptoms', []))} symptoms
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            intake = st.session_state.get("intake_data", {})
            sym_count = len(intake.get("symptoms", []))
            rf_count = len(intake.get("red_flags", []))
            st.markdown(
                f"""
                <div style="background: rgba(30, 41, 59, 0.55); border: 1px solid #334155; border-radius: 12px; padding: 12px 14px; margin-bottom: 12px;">
                    <div style="font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8;">
                        Session Status
                    </div>
                    <div style="font-size: 0.85rem; color: #cbd5e1; margin-top: 4px;">
                        No active assessment yet
                    </div>
                    <div style="font-size: 0.74rem; color: #94a3b8; margin-top: 4px;">
                        Draft: {sym_count} symptoms • {rf_count} red flags
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div style="background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.3); border-radius: 10px; padding: 10px 12px; font-size: 0.76rem; color: #fca5a5; line-height: 1.4;">
                <strong>Emergency Notice:</strong> For acute life-threatening symptoms, call <strong>108</strong> or visit the nearest Emergency Room immediately.
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_header(
    title: str,
    subtitle: str,
    badge_text: str = "Scikit-Learn • TreeSHAP • Safety Engine v1.0",
) -> None:
    """Renders the unified dark Clinical Informatics page header."""
    st.markdown(
        f"""
        <div class="header-box">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;">
                <div>
                    <h1 class="header-title">{title}</h1>
                    <p class="header-subtitle">{subtitle}</p>
                </div>
                <div style="text-align: right;">
                    <span class="header-badge">{badge_text}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner() -> None:
    """Renders the mandatory academic/medical disclaimer banner across all pages."""
    st.markdown(
        """
        <div class="disclaimer-banner">
            <div style="font-size: 1.35rem; line-height: 1;">⚠️</div>
            <div>
                <strong>Academic Research Prototype — Not a Definitive Clinical Diagnosis.</strong><br/>
                This artificial intelligence decision-support tool is developed for clinical triage demonstration and research benchmarking.
                It does not substitute formal medical evaluation, diagnostic testing, or clinical judgment by a licensed medical practitioner.
                <strong>If experiencing acute life-threatening symptoms, call emergency services (108) immediately.</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Renders the shared application footer."""
    st.markdown(
        "<hr style='border-color: #1e293b; margin-top: 36px;'/>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div style="text-align: center; color: #64748b; font-size: 0.8rem; padding-bottom: 18px;">
            SmartHealth Triage System • Advanced Medical Informatics & Explainable AI Research • Academic Prototype
        </div>
        """,
        unsafe_allow_html=True,
    )

