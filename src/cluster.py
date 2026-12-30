"""Workplace support clustering for MindAtWork.

Uses ONLY the 8 workplace support questions:
  benefits, care_options, wellness_program, seek_help,
  anonymity, leave, coworkers, supervisor

Steps:
1. One-hot encode the 8 categorical support columns.
2. Evaluate k = 2..8 with elbow (inertia) and silhouette score.
3. Choose best k honestly by silhouette score and note if separation is weak.
4. Fit K-Means, project to 2D with PCA for visualization.
5. Describe each cluster in plain English from its most distinguishing answers.
6. Compare treatment rates across clusters using a chi-square test.
"""

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder

from src.load import PROJECT_ROOT, load_clean_data

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

SUPPORT_COLS = [
    "benefits",
    "care_options",
    "wellness_program",
    "seek_help",
    "anonymity",
    "leave",
    "coworkers",
    "supervisor",
]

CLUSTER_PIPELINE_PATH = MODELS_DIR / "cluster_pipeline.joblib"
CLUSTER_SUMMARY_PATH = OUTPUTS_DIR / "cluster_summary.json"
CLUSTER_ASSIGNMENTS_PATH = OUTPUTS_DIR / "cluster_assignments.csv"

RANDOM_STATE = 42


def describe_cluster(cluster_df: pd.DataFrame, full_df: pd.DataFrame, cid: int) -> dict:
    """Build a plain-English profile for a single cluster."""
    top_traits = []
    feature_modes = {}
    for col in SUPPORT_COLS:
        vc = cluster_df[col].value_counts(normalize=True)
        mode_val = vc.index[0]
        mode_pct = float(vc.iloc[0] * 100)
        global_pct = float((full_df[col] == mode_val).mean() * 100)
        diff = mode_pct - global_pct
        feature_modes[col] = {
            "top_answer": str(mode_val),
            "cluster_pct": round(mode_pct, 1),
            "overall_pct": round(global_pct, 1),
            "lift_pct_pts": round(diff, 1),
        }
        top_traits.append((abs(diff), diff, col, mode_val, mode_pct))

    # Pick top 3 most distinctive responses vs overall average
    top_traits.sort(reverse=True)
    highlights = []
    for _, diff, col, mode_val, mode_pct in top_traits[:3]:
        highlights.append(f"{col} = '{mode_val}' ({mode_pct:.0f}%)")

    # Simple readable nickname based on actual dominant response pattern
    yes_benefits = float((cluster_df["benefits"] == "Yes").mean())
    yes_care = float((cluster_df["care_options"] == "Yes").mean())
    yes_sup = float((cluster_df["supervisor"] == "Yes").mean())
    no_core = (
        float((cluster_df["benefits"] == "No").mean())
        + float((cluster_df["seek_help"] == "No").mean())
        + float((cluster_df["wellness_program"] == "No").mean())
    ) / 3.0
    dk_core = (
        float((cluster_df["benefits"] == "Don't know").mean())
        + float((cluster_df["seek_help"] == "Don't know").mean())
        + float((cluster_df["wellness_program"] == "Don't know").mean())
    ) / 3.0

    support_score = (
        yes_benefits
        + yes_care
        + float((cluster_df["wellness_program"] == "Yes").mean())
        + float((cluster_df["seek_help"] == "Yes").mean())
        + float((cluster_df["anonymity"] == "Yes").mean())
        + yes_sup
    ) / 6.0

    if support_score >= 0.45:
        label = f"Cluster {cid}: Strong Visible Support"
        summary = "Respondents commonly report clear benefits, care options, and seek-help resources."
    elif dk_core >= no_core:
        label = f"Cluster {cid}: Unsure / Low Awareness"
        summary = "Most respondents report 'Don't know' or 'Not sure' about benefits, help resources, and care options."
    else:
        label = f"Cluster {cid}: Limited Formal Support"
        summary = "Formal programs (benefits, wellness, seek-help) are predominantly reported as 'No'."

    treat_rate = float((cluster_df["treatment"] == "Yes").mean() * 100)
    return {
        "cluster_id": int(cid),
        "label": label,
        "count": int(len(cluster_df)),
        "share_pct": round(float(len(cluster_df) / len(full_df) * 100), 1),
        "treatment_rate_pct": round(treat_rate, 1),
        "support_score": round(support_score, 3),
        "summary": summary,
        "top_traits": highlights,
        "feature_modes": feature_modes,
    }


def run_clustering() -> dict:
    """Fit K-Means on the 8 workplace support columns and save charts + summary."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120

    df = load_clean_data()
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_encoded = encoder.fit_transform(df[SUPPORT_COLS])

    # Evaluate k = 2..8
    k_values = list(range(2, 9))
    inertias = []
    silhouettes = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_encoded)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_encoded, labels)))

    # Pick k with highest silhouette score (honest data-driven choice)
    best_idx = int(np.argmax(silhouettes))
    best_k = k_values[best_idx]
    best_sil = silhouettes[best_idx]

    if best_sil < 0.25:
        separation_note = (
            f"Separation is WEAK (silhouette = {best_sil:.3f} < 0.25). "
            "Survey answers blend together across workplaces rather than forming "
            "sharp, completely isolated groups. Treat clusters as broad tendencies, not strict labels."
        )
    elif best_sil < 0.50:
        separation_note = (
            f"Separation is MODERATE (silhouette = {best_sil:.3f}). "
            "Clusters capture meaningful broad patterns with some overlap between groups."
        )
    else:
        separation_note = f"Separation is STRONG (silhouette = {best_sil:.3f})."

    # Fit final K-Means and PCA
    kmeans = KMeans(n_clusters=best_k, n_init=30, random_state=RANDOM_STATE)
    cluster_labels = kmeans.fit_predict(X_encoded)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_encoded)
    var_explained = pca.explained_variance_ratio_ * 100

    # Assign and summarize clusters
    work_df = df.copy()
    work_df["cluster"] = cluster_labels
    work_df["pca_1"] = X_pca[:, 0]
    work_df["pca_2"] = X_pca[:, 1]

    profiles = [
        describe_cluster(work_df[work_df["cluster"] == c], work_df, c)
        for c in range(best_k)
    ]
    # Order profiles by support score (high -> low); keep clear labels from describe_cluster()
    profiles_sorted = sorted(profiles, key=lambda p: p["support_score"], reverse=True)

    label_map = {p["cluster_id"]: p["label"] for p in profiles}
    work_df["cluster_label"] = work_df["cluster"].map(label_map)

    # Compare treatment rates across clusters (chi-square)
    ct = pd.crosstab(work_df["cluster"], work_df["treatment"])
    chi2, p_val, dof, _ = chi2_contingency(ct)

    # Save assignment CSV for Plotly interactive scatter in app.py
    work_df[["cluster", "cluster_label", "pca_1", "pca_2", "treatment", "Gender", "Age", "Country", "no_employees"] + SUPPORT_COLS].to_csv(
        CLUSTER_ASSIGNMENTS_PATH, index=False
    )

    # Save fitted objects
    joblib.dump({"encoder": encoder, "kmeans": kmeans, "pca": pca, "support_cols": SUPPORT_COLS, "label_map": label_map},
                CLUSTER_PIPELINE_PATH)

    # Figure 15: Elbow & Silhouette
    p15 = FIGURES_DIR / "15_kmeans_elbow_silhouette.png"
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    axes[0].plot(k_values, inertias, "o-", color="#2E6F95", linewidth=2)
    axes[0].axvline(best_k, color="#C8553D", linestyle="--", label=f"Chosen k={best_k}")
    axes[0].set_title("Elbow Method (Inertia vs k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (within-cluster SSE)")
    axes[0].legend()

    axes[1].plot(k_values, silhouettes, "s-", color="#3D5A80", linewidth=2)
    axes[1].axvline(best_k, color="#C8553D", linestyle="--", label=f"Best k={best_k} ({best_sil:.3f})")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Mean Silhouette Score")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(p15, bbox_inches="tight")
    plt.close(fig)

    # Figure 16: PCA Cluster Scatter
    p16 = FIGURES_DIR / "16_clusters_pca.png"
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    palette = sns.color_palette("Set2", n_colors=best_k)
    for idx_c, p in enumerate(profiles_sorted):
        sub = work_df[work_df["cluster"] == p["cluster_id"]]
        ax.scatter(
            sub["pca_1"], sub["pca_2"],
            s=28, alpha=0.68, color=palette[idx_c], edgecolor="white", linewidth=0.3,
            label=f"{p['label']} (n={p['count']})",
        )
    ax.set_xlabel(f"PCA Component 1 ({var_explained[0]:.1f}% variance)")
    ax.set_ylabel(f"PCA Component 2 ({var_explained[1]:.1f}% variance)")
    ax.set_title(
        f"Workplace Support Clusters Projected with PCA (k={best_k}, silhouette={best_sil:.3f})",
        pad=12,
    )
    ax.legend(loc="best", fontsize=9)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p16, bbox_inches="tight")
    plt.close(fig)

    # Figure 17: Treatment Rates Across Clusters
    p17 = FIGURES_DIR / "17_cluster_treatment_rates.png"
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ordered_labels = [p["label"] for p in profiles_sorted]
    ordered_rates = [p["treatment_rate_pct"] for p in profiles_sorted]
    ordered_counts = [p["count"] for p in profiles_sorted]
    bars = ax.bar(ordered_labels, ordered_rates, color=palette, edgecolor="#334155", width=0.58)
    overall_rate = float((df["treatment"] == "Yes").mean() * 100)
    ax.axhline(overall_rate, color="#C8553D", linestyle="--", label=f"Overall avg ({overall_rate:.1f}%)")
    for bar, rate, cnt in zip(bars, ordered_rates, ordered_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 1.8, f"{rate:.1f}%\n(n={cnt})",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 95)
    ax.set_ylabel("Sought Treatment (%)")
    ax.set_title(f"Treatment Rate by Workplace Support Cluster (chi2={chi2:.2f}, p={p_val:.2e})", pad=12)
    ax.legend(loc="upper right")
    plt.xticks(rotation=12, ha="right")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p17, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "support_cols": SUPPORT_COLS,
        "k_values": k_values,
        "inertias": [round(x, 2) for x in inertias],
        "silhouettes": [round(x, 4) for x in silhouettes],
        "chosen_k": int(best_k),
        "best_silhouette": round(float(best_sil), 4),
        "separation_note": separation_note,
        "pca_variance_explained_pct": [round(float(x), 2) for x in var_explained],
        "pca_total_variance_pct": round(float(var_explained.sum()), 2),
        "treatment_chi2": round(float(chi2), 3),
        "treatment_p_value": float(p_val),
        "treatment_dof": int(dof),
        "clusters": profiles_sorted,
    }
    with open(CLUSTER_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 72)
    print("WORKPLACE SUPPORT CLUSTERING (K-MEANS + PCA)")
    print("=" * 72)
    print(f"Chosen k = {best_k} (highest silhouette = {best_sil:.4f})")
    print(f"PCA 2D variance explained: {var_explained.sum():.1f}% ({var_explained[0]:.1f}% + {var_explained[1]:.1f}%)")
    print(f"Honest separation note: {separation_note}\n")
    for p in profiles_sorted:
        print(f"  {p['label']} | n={p['count']} ({p['share_pct']}%) | treatment={p['treatment_rate_pct']}%")
        print(f"    {p['summary']}")
        print(f"    Top traits: {', '.join(p['top_traits'])}")
    print(f"\nTreatment rate difference across clusters: chi2={chi2:.2f}, p={p_val:.2e}")
    print("=" * 72)
    print(f"Saved: {CLUSTER_SUMMARY_PATH}")
    print(f"Saved figures: 15_kmeans_elbow_silhouette.png .. 17_cluster_treatment_rates.png")
    return summary


if __name__ == "__main__":
    run_clustering()
