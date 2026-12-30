"""Home / Overview page for MindAtWork."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.ui_helpers import (
    OUTPUTS_DIR,
    load_clean_df,
    load_json,
    setup_page,
    show_figure,
)

PAGE_FIGURES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"

setup_page("Overview", "🧠")

clean_df = load_clean_df()
clean_summary = load_json(str(OUTPUTS_DIR / "cleaning_summary.json"))
stats_df = pd.read_csv(OUTPUTS_DIR / "stats_results.csv")
model_results = load_json(str(OUTPUTS_DIR / "model_results.json"))
multi_summary = load_json(str(OUTPUTS_DIR / "multiyear_summary.json"))
cluster_summary = load_json(str(OUTPUTS_DIR / "cluster_summary.json"))

top_non_leak = stats_df[~stats_df["leakage_flag"]].iloc[0]
best_test = model_results["best_model_test_metrics"]
nav_pages = st.session_state.get("mindatwork_pages", {})


def _safe_page_link(key: str, label: str) -> None:
    """Link using registered StreamlitPage object (avoids legacy url_pathname KeyError)."""
    page_obj = nav_pages.get(key)
    if page_obj is not None:
        st.page_link(page_obj, label=label)
    else:
        st.caption(f"Use the sidebar to open **{label}**.")


st.title("MindAtWork: Workplace Mental Health Analytics")
st.markdown(
    "Exploring which workplace factors are **associated with** employees seeking mental health "
    "treatment across **6 real OSMI surveys (2014–2020)** — built for education, transparency, "
    "and evidence-backed workplace insight."
)

# Top KPI Row
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("2014 Clean Rows", f"{len(clean_df):,}", f"-{clean_summary['raw_rows'] - len(clean_df)} removed")
c2.metric("2014–2020 Total", f"{multi_summary['total_rows']:,}", f"{len(multi_summary['years'])} survey waves")
c3.metric("2014 Treatment Rate", f"{clean_summary['treatment_rate_pct']:.1f}%", f"{clean_summary['treatment_counts'].get('Yes', 0)} Yes")
c4.metric("Top Factor (V)", f"{top_non_leak['cramers_v']:.3f}", top_non_leak["feature"])
c5.metric("Winning Test AUC", f"{best_test['roc_auc']:.3f}", model_results["best_model_name"])

st.markdown("---")

# Navigation Cards (backed by st.Page objects registered in app.py)
st.subheader("Explore the App Pages")
n1, n2, n3, n4 = st.columns(4)
with n1:
    with st.container(border=True):
        st.markdown("### 📊 Explore Data")
        st.caption("Filter the 2014 survey and interact with Plotly charts & heatmaps.")
        _safe_page_link("explore", "Open Explore Data →")
with n2:
    with st.container(border=True):
        st.markdown("### 📐 Statistics & Tests")
        st.caption("Chi-square, Cramér's V, FDR/Bonferroni corrections, and Age tests.")
        _safe_page_link("stats", "Open Statistics →")
with n3:
    with st.container(border=True):
        st.markdown("### 🤖 ML Models")
        st.caption("5-fold CV, GridSearchCV tuning, ROC curves, and leakage demo.")
        _safe_page_link("models", "Open ML Models →")
with n4:
    with st.container(border=True):
        st.markdown("### 🔮 Predict")
        st.caption("Single-profile form, batch CSV upload, disclaimer & zero storage.")
        _safe_page_link("predict", "Open Predict →")

n5, n6, n7, n8 = st.columns(4)
with n5:
    with st.container(border=True):
        st.markdown("### 🧩 Workplace Clusters")
        st.caption(f"K-Means + PCA (k={cluster_summary['chosen_k']}, silhouette {cluster_summary['best_silhouette']:.3f}).")
        _safe_page_link("clusters", "Open Clusters →")
with n6:
    with st.container(border=True):
        st.markdown("### 📈 Multi-Year Trends")
        st.caption("Compare 6 real OSMI surveys (2014–2020, 4,374 clean rows).")
        _safe_page_link("multiyear", "Open Multi-Year Trends →")
with n7:
    with st.container(border=True):
        st.markdown("### 🗄️ Dataset Library")
        st.caption("Inspect all CSVs, SQLite tables, schemas, and download data.")
        _safe_page_link("library", "Open Dataset Library →")
with n8:
    with st.container(border=True):
        st.markdown("### 💡 Recommendations")
        st.caption("Rule-based employer actions, ethics, and study limitations.")
        _safe_page_link("recommendations", "Open Recommendations →")

st.markdown("---")

col_l, col_r = st.columns([1.15, 1])
with col_l:
    st.subheader("Before / After Cleaning Summary (Primary 2014 Survey)")
    clean_table = pd.DataFrame({
        "Metric": ["Rows", "Columns", "Missing cells", "Unique Gender labels", "Unique Countries", "Duplicates removed"],
        "Before": [
            clean_summary["raw_rows"],
            clean_summary["raw_cols"],
            clean_summary["raw_missing_total"],
            clean_summary["raw_unique_genders"],
            clean_summary["raw_unique_countries"],
            0,
        ],
        "After": [
            clean_summary["clean_rows"],
            clean_summary["clean_cols"],
            clean_summary["clean_missing_total"],
            len(clean_summary["gender_counts_clean"]),
            len(clean_summary["country_counts_clean"]),
            clean_summary["duplicates_removed_after_drop"],
        ],
    })
    st.dataframe(clean_table, hide_index=True, width="stretch")

with col_r:
    st.subheader("Datasets Included")
    wave_rows = [
        {
            "Year": r["year"],
            "Clean Rows": r["n_respondents"],
            "Treatment %": f"{r['treatment_rate_pct']:.1f}%",
            "US Share %": f"{r['us_share_pct']:.1f}%",
        }
        for r in multi_summary["by_year"]
    ]
    st.dataframe(pd.DataFrame(wave_rows), hide_index=True, width="stretch")

st.subheader("Key Highlights")
f1, f2, f3 = st.columns(3)
with f1:
    show_figure(PAGE_FIGURES_DIR / "01_target_balance.png", caption="2014 Target Balance (near 50/50 split)")
with f2:
    show_figure(PAGE_FIGURES_DIR / "04_family_history_treatment.png", caption="Strongest non-leakage association")
with f3:
    show_figure(PAGE_FIGURES_DIR / "18_multiyear_trends.png", caption="2014–2020 treatment & wave sizes")

with st.expander("Preview primary cleaned dataset (`data/clean.csv`, first 20 rows)"):
    st.dataframe(clean_df.head(20), width="stretch")
