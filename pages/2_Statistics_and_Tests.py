"""Page 2: Statistical hypothesis testing and effect sizes."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_helpers import OUTPUTS_DIR, PRIMARY_COLOR, load_json, setup_page, show_figure

PAGE_FIGURES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"

setup_page("Statistics & Tests", "📐")

stats_df = pd.read_csv(OUTPUTS_DIR / "stats_results.csv")
age_tests = load_json(str(OUTPUTS_DIR / "age_test_results.json"))

st.title("Statistical Analysis & Hypothesis Tests")
st.markdown(
    "- **Null hypothesis (H0):** The factor and `treatment` are independent.  \n"
    "- **Alternative hypothesis (H1):** The factor is **associated with** `treatment`.  \n"
    f"- **Multiple-testing correction:** Benjamini-Hochberg (FDR) and Bonferroni across {len(stats_df)} chi-square tests.  \n"
    "- **Language discipline:** Statistical significance means *associated with*, never *causes*."
)

non_leak_stats = stats_df[~stats_df["leakage_flag"]].sort_values("cramers_v", ascending=True)
fig_cv = px.bar(
    non_leak_stats,
    x="cramers_v",
    y="feature",
    color="significant_fdr_0_05",
    orientation="h",
    color_discrete_map={True: PRIMARY_COLOR, False: "#B0BEC5"},
    labels={"cramers_v": "Cramér's V (Effect Size)", "significant_fdr_0_05": "Sig. (FDR < 0.05)"},
    title="Association Strength with Treatment (Cramér's V — Excluding Leakage Column)",
)
fig_cv.update_layout(height=540, margin=dict(l=20, r=20, t=45, b=20))
st.plotly_chart(fig_cv, width="stretch")

st.subheader("Age vs Treatment Hypothesis Test")
ac1, ac2, ac3, ac4 = st.columns(4)
ac1.metric("Median Age (Yes vs No)", f"{age_tests['median_yes']:.0f} vs {age_tests['median_no']:.0f}")
ac2.metric("Mean Age (Yes vs No)", f"{age_tests['mean_yes']:.1f} vs {age_tests['mean_no']:.1f}")
ac3.metric("Mann-Whitney U p-value", f"{age_tests['mann_whitney_p']:.4f}")
ac4.metric("Welch's t-test p-value", f"{age_tests['welch_p']:.4f}")
st.info(f"{age_tests['interpretation']} Primary test: {age_tests['primary_test']}")

st.subheader("Full Chi-Square Results Table")
display_stats = stats_df.copy()
display_stats["p_value"] = display_stats["p_value"].map(lambda x: f"{x:.2e}")
display_stats["p_adj_fdr"] = display_stats["p_adj_fdr"].map(lambda x: f"{x:.2e}")
display_stats["p_adj_bonferroni"] = display_stats["p_adj_bonferroni"].map(lambda x: f"{x:.2e}")
st.dataframe(
    display_stats[[
        "feature", "chi2", "dof", "cramers_v", "effect_size",
        "p_value", "p_adj_fdr", "p_adj_bonferroni", "significant_fdr_0_05", "leakage_flag", "interpretation",
    ]],
    hide_index=True,
    width="stretch",
)

c_left, c_right = st.columns(2)
with c_left:
    st.subheader("Cramér's V Association Heatmap")
    show_figure(PAGE_FIGURES_DIR / "09_cramers_v_heatmap.png")
with c_right:
    st.subheader("Why `work_interfere` Causes Leakage")
    show_figure(PAGE_FIGURES_DIR / "10_work_interfere_treatment.png")
    st.caption(
        "`work_interfere` asks about interference *from a mental health condition*. "
        "Missing answers ('Unknown / N/A') strongly reveal who does not report a condition, "
        "so it is excluded from the main ML pipeline."
    )
