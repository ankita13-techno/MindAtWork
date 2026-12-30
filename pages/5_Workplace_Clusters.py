"""Page 5: Workplace support clustering with K-Means and PCA."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_helpers import OUTPUTS_DIR, load_json, setup_page, show_figure

PAGE_FIGURES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"

setup_page("Workplace Clusters", "🧩")

cluster_summary = load_json(str(OUTPUTS_DIR / "cluster_summary.json"))
cluster_df = pd.read_csv(OUTPUTS_DIR / "cluster_assignments.csv")

st.title("Workplace Support Clusters (K-Means + PCA)")
st.markdown(
    "Clustered using **only** the 8 workplace support questions: "
    + ", ".join(f"`{c}`" for c in cluster_summary["support_cols"]) + "."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Chosen k", cluster_summary["chosen_k"])
k2.metric("Best Silhouette", f"{cluster_summary['best_silhouette']:.3f}")
k3.metric("PCA 2D Variance", f"{cluster_summary['pca_total_variance_pct']:.1f}%")
k4.metric("Treatment Diff. p-value", f"{cluster_summary['treatment_p_value']:.2e}")

if cluster_summary["best_silhouette"] < 0.25:
    st.warning(f"**Honest separation note:** {cluster_summary['separation_note']}")
else:
    st.info(cluster_summary["separation_note"])

cl_left, cl_right = st.columns(2)
with cl_left:
    fig_pca = px.scatter(
        cluster_df,
        x="pca_1", y="pca_2", color="cluster_label",
        hover_data=["treatment", "benefits", "care_options", "anonymity", "leave", "no_employees"],
        opacity=0.72,
        title=f"PCA Projection of Clusters (k={cluster_summary['chosen_k']})",
        labels={
            "pca_1": f"PCA 1 ({cluster_summary['pca_variance_explained_pct'][0]:.1f}% var)",
            "pca_2": f"PCA 2 ({cluster_summary['pca_variance_explained_pct'][1]:.1f}% var)",
            "cluster_label": "Cluster",
        },
    )
    fig_pca.update_layout(height=420, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_pca, width="stretch")

with cl_right:
    prof_df = pd.DataFrame([
        {
            "Cluster": c["label"],
            "Count": c["count"],
            "Treatment Rate (%)": c["treatment_rate_pct"],
        }
        for c in cluster_summary["clusters"]
    ])
    fig_ct = px.bar(
        prof_df, x="Cluster", y="Treatment Rate (%)",
        text=prof_df.apply(lambda r: f"{r['Treatment Rate (%)']:.1f}% (n={r['Count']})", axis=1),
        color="Cluster",
        title="Treatment Rate Across Support Clusters",
    )
    fig_ct.update_traces(textposition="outside")
    fig_ct.update_yaxes(range=[0, 95])
    fig_ct.update_layout(height=420, showlegend=False, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_ct, width="stretch")

st.subheader("Plain-English Cluster Profiles")
for c in cluster_summary["clusters"]:
    with st.container(border=True):
        st.markdown(
            f"**{c['label']}** — **{c['count']}** respondents ({c['share_pct']}%) · "
            f"Treatment rate: **{c['treatment_rate_pct']}%**"
        )
        st.write(c["summary"])
        st.caption("Top distinguishing answers: " + " | ".join(c["top_traits"]))

with st.expander("View Elbow & Silhouette Selection Plot"):
    show_figure(PAGE_FIGURES_DIR / "15_kmeans_elbow_silhouette.png")
