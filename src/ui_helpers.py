"""Shared Streamlit UI helpers, constants, and cached loaders for MindAtWork."""

import base64
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = DATA_DIR / "mindatwork.db"

DISCLAIMER = "Educational estimate, not a diagnosis. Speak to a qualified professional."
PRIMARY_COLOR = "#2E6F95"
SECONDARY_COLOR = "#7FA99B"
ACCENT_COLOR = "#C8553D"

COMPANY_SIZE_ORDER = [
    "1-5", "6-25", "26-100", "100-500", "500-1000", "More than 1000"
]
LEAVE_ORDER = [
    "Very easy", "Somewhat easy", "Don't know", "Somewhat difficult", "Very difficult"
]

FRIENDLY_LABELS = {
    "Age": "Age (years)",
    "Gender": "Gender",
    "Country": "Country",
    "self_employed": "Self-employed?",
    "family_history": "Family history of mental illness?",
    "no_employees": "Company size (employees)",
    "remote_work": "Works remotely (>=50%)?",
    "tech_company": "Tech company?",
    "benefits": "Employer provides mental health benefits?",
    "care_options": "Knows mental health care options?",
    "wellness_program": "Mental health in wellness program?",
    "seek_help": "Resources to seek help provided?",
    "anonymity": "Anonymity protected?",
    "leave": "Ease of taking mental health leave",
    "mental_health_consequence": "Discussing mental health has consequences?",
    "phys_health_consequence": "Discussing physical health has consequences?",
    "coworkers": "Willing to discuss with coworkers?",
    "supervisor": "Willing to discuss with supervisor?",
    "mental_health_interview": "Mention mental health in interview?",
    "phys_health_interview": "Mention physical health in interview?",
    "mental_vs_physical": "Employer takes mental = physical health?",
    "obs_consequence": "Observed negative consequence at work?",
    "work_interfere": "Work interference (excluded leakage col)",
}

CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.3rem; padding-bottom: 2.2rem; }
.disclaimer-box {
    background-color: #FEF3C7;
    color: #78350F;
    border-left: 5px solid #D97706;
    padding: 0.72rem 1rem;
    border-radius: 6px;
    font-weight: 600;
    margin: 0.5rem 0;
}
.metric-note { font-size: 0.82rem; opacity: 0.8; }
</style>
"""


def render_sidebar() -> None:
    """Render shared MindAtWork branding, dataset stats, and disclaimer in the sidebar."""
    with st.sidebar:
        st.title("🧠 MindAtWork")
        st.caption("Workplace Mental Health Analytics")
        st.markdown("---")
        clean_rows = len(load_clean_df()) if (DATA_DIR / "clean.csv").exists() else 0
        multi_rows = len(load_multiyear_df()) if (DATA_DIR / "osmi_multiyear_clean.csv").exists() else 0
        st.markdown(
            f"**Primary wave (2014):** {clean_rows:,} rows  \n"
            f"**Multi-year (2014–2020):** {multi_rows:,} rows"
        )
        st.markdown("---")
        st.markdown(f"<div class='disclaimer-box'>{DISCLAIMER}</div>", unsafe_allow_html=True)
        st.caption("Privacy: Nothing entered or uploaded in the Predict page is saved.")
        st.caption("Source: OSMI Mental Health in Tech Surveys (2014–2020).")


def setup_page(title: str, icon: str = "🧠") -> None:
    """Configure page styling; avoid duplicate set_page_config/sidebar under st.navigation."""
    if st.session_state.get("_mindatwork_routed"):
        # app.py already called st.set_page_config and render_sidebar
        return

    # Standalone fallback (e.g., if running a single page script directly in tests)
    st.set_page_config(
        page_title=f"{title} — MindAtWork",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_sidebar()


@st.cache_data
def load_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


@st.cache_data
def load_image_data_uri(path_str: str) -> str:
    """Read a PNG file and return a base64 data URI for reliable Streamlit Cloud rendering."""
    data = Path(path_str).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def show_figure(path: Path, caption: str | None = None) -> None:
    """Display a repo-relative PNG via st.image using an inline data URI.

    Avoids broken /media/ icons on Streamlit Cloud and surfaces a clear error
    instead of a silent broken icon if a file is ever missing.
    """
    if not path.is_file():
        st.error(f"Figure file not found: `{path.name}`")
        return
    st.image(load_image_data_uri(str(path)), caption=caption, width="stretch")


@st.cache_data
def load_json(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model_artifact(path_str: str) -> dict:
    return joblib.load(path_str)


def load_clean_df() -> pd.DataFrame:
    return load_csv(str(DATA_DIR / "clean.csv"))


def load_multiyear_df() -> pd.DataFrame:
    return load_csv(str(DATA_DIR / "osmi_multiyear_clean.csv"))


def build_baseline_row(clean_df: pd.DataFrame, categorical_cols: list[str]) -> dict:
    baseline = {"Age": int(clean_df["Age"].median())}
    for col in categorical_cols:
        baseline[col] = str(clean_df[col].mode().iloc[0])
    return baseline


def compute_local_factors(
    pipeline,
    user_row: dict,
    baseline_row: dict,
    feature_cols: list[str],
    top_n: int = 5,
) -> list[tuple[str, str, float]]:
    """Measure one-at-a-time feature shifts relative to a typical baseline."""
    base_prob = float(pipeline.predict_proba(pd.DataFrame([baseline_row])[feature_cols])[0, 1])
    impacts = []
    for col in feature_cols:
        if user_row[col] == baseline_row[col]:
            continue
        test_row = baseline_row.copy()
        test_row[col] = user_row[col]
        new_prob = float(pipeline.predict_proba(pd.DataFrame([test_row])[feature_cols])[0, 1])
        delta = (new_prob - base_prob) * 100
        if abs(delta) >= 0.3:
            impacts.append((col, str(user_row[col]), delta))
    impacts.sort(key=lambda x: abs(x[2]), reverse=True)
    return impacts[:top_n]
