"""Exploratory Data Analysis (EDA) charts for MindAtWork.

Generates 10 clean, clearly labelled figures in outputs/figures/:
  01_target_balance.png
  02_age_distribution.png
  03_gender_treatment.png
  04_family_history_treatment.png
  05_company_size_treatment.png
  06_benefits_treatment.png
  07_leave_difficulty_treatment.png
  08_remote_work_treatment.png
  09_cramers_v_heatmap.png
  10_work_interfere_treatment.png

Note: All language describes patterns as 'associated with', never 'causes'.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

from src.load import PROJECT_ROOT, load_clean_data

FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# Consistent calm, readable palette
COLOR_YES = "#2E6F95"
COLOR_NO = "#9DB4C0"
COLOR_ACCENT = "#3D5A80"
PALETTE_TREATMENT = {"Yes": COLOR_YES, "No": COLOR_NO}

COMPANY_SIZE_ORDER = [
    "1-5", "6-25", "26-100", "100-500", "500-1000", "More than 1000"
]
LEAVE_ORDER = [
    "Very easy", "Somewhat easy", "Don't know", "Somewhat difficult", "Very difficult"
]
WORK_INTERFERE_ORDER = [
    "Never", "Rarely", "Sometimes", "Often", "Unknown / N/A"
]


def setup_style() -> None:
    """Configure consistent Matplotlib / Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["figure.dpi"] = 120


def cramers_v_matrix(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute pairwise Cramér's V (bias-corrected) across categorical columns."""
    n_cols = len(columns)
    mat = pd.DataFrame(np.eye(n_cols), index=columns, columns=columns, dtype=float)
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            table = pd.crosstab(df[columns[i]], df[columns[j]])
            if table.shape[0] < 2 or table.shape[1] < 2:
                val = 0.0
            else:
                chi2, _, _, _ = chi2_contingency(table)
                n = table.sum().sum()
                min_dim = min(table.shape) - 1
                val = float(np.sqrt(max(chi2 / n, 0.0) / min_dim)) if min_dim > 0 else 0.0
            mat.iloc[i, j] = val
            mat.iloc[j, i] = val
    return mat


def plot_treatment_rate_bar(
    df: pd.DataFrame,
    col: str,
    title: str,
    xlabel: str,
    out_path: Path,
    order: list[str] | None = None,
    rotate: int = 0,
    subtitle: str | None = None,
) -> None:
    """Plot % seeking treatment by category with sample size labels."""
    stats = (
        df.groupby(col)["treatment"]
        .agg(
            count="size",
            yes_count=lambda s: (s == "Yes").sum(),
        )
    )
    stats["rate_pct"] = stats["yes_count"] / stats["count"] * 100
    if order:
        ordered = [o for o in order if o in stats.index]
        stats = stats.loc[ordered]
    else:
        stats = stats.sort_values("rate_pct", ascending=False)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.bar(stats.index.astype(str), stats["rate_pct"], color=COLOR_YES, width=0.62, edgecolor="#1F4E6A")
    overall_rate = (df["treatment"] == "Yes").mean() * 100
    ax.axhline(overall_rate, color="#C8553D", linestyle="--", linewidth=1.4, label=f"Overall avg ({overall_rate:.1f}%)")

    for bar, (_, row) in zip(bars, stats.iterrows()):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(h + 1.8, 102),
            f"{h:.1f}%\n(n={int(row['count'])})",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#1E293B",
        )

    ax.set_ylim(0, 108)
    ax.set_ylabel("Sought Mental Health Treatment (%)")
    ax.set_xlabel(xlabel)
    full_title = title if not subtitle else f"{title}\n{subtitle}"
    ax.set_title(full_title, pad=12)
    ax.legend(loc="upper right", frameon=True)
    if rotate:
        plt.xticks(rotation=rotate, ha="right")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_eda_charts() -> list[Path]:
    """Generate and save all 10 EDA figures."""
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_data()
    saved: list[Path] = []

    # 1. Target balance
    p1 = FIGURES_DIR / "01_target_balance.png"
    counts = df["treatment"].value_counts().reindex(["Yes", "No"])
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    bars = ax.bar(counts.index, counts.values, color=[COLOR_YES, COLOR_NO], width=0.52, edgecolor="#334155")
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.set_title("Target Balance: Have You Sought Treatment?", pad=12)
    ax.set_xlabel("Treatment Response")
    ax.set_ylabel("Number of Respondents")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Age distribution overall and by treatment
    p2 = FIGURES_DIR / "02_age_distribution.png"
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    sns.histplot(
        data=df, x="Age", hue="treatment", kde=True, bins=22,
        palette=PALETTE_TREATMENT, alpha=0.55, edgecolor="white", ax=ax,
        hue_order=["Yes", "No"],
    )
    ax.set_title("Age Distribution by Treatment Status (Ages 18–72)", pad=12)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Number of Respondents")
    ax.axvline(df["Age"].median(), color="#334155", linestyle="--", linewidth=1.2,
               label=f"Median age: {df['Age'].median():.0f}")
    ax.legend(title="Treatment")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Gender
    p3 = FIGURES_DIR / "03_gender_treatment.png"
    plot_treatment_rate_bar(
        df, "Gender", "Treatment Rate by Gender", "Gender (grouped from free text)",
        p3, order=["Female", "Male", "Other"]
    )
    saved.append(p3)

    # 4. Family history
    p4 = FIGURES_DIR / "04_family_history_treatment.png"
    plot_treatment_rate_bar(
        df, "family_history", "Treatment Rate by Family History of Mental Illness",
        "Family History", p4, order=["Yes", "No"]
    )
    saved.append(p4)

    # 5. Company size
    p5 = FIGURES_DIR / "05_company_size_treatment.png"
    plot_treatment_rate_bar(
        df, "no_employees", "Treatment Rate by Company Size",
        "Number of Employees", p5, order=COMPANY_SIZE_ORDER, rotate=15
    )
    saved.append(p5)

    # 6. Benefits
    p6 = FIGURES_DIR / "06_benefits_treatment.png"
    plot_treatment_rate_bar(
        df, "benefits", "Treatment Rate by Mental Health Benefits Availability",
        "Employer Provides Mental Health Benefits", p6, order=["Yes", "Don't know", "No"]
    )
    saved.append(p6)

    # 7. Leave difficulty
    p7 = FIGURES_DIR / "07_leave_difficulty_treatment.png"
    plot_treatment_rate_bar(
        df, "leave", "Treatment Rate by Ease of Taking Medical Leave",
        "Perceived Ease of Taking Mental Health Leave", p7, order=LEAVE_ORDER, rotate=18
    )
    saved.append(p7)

    # 8. Remote work
    p8 = FIGURES_DIR / "08_remote_work_treatment.png"
    plot_treatment_rate_bar(
        df, "remote_work", "Treatment Rate by Remote Work Status",
        "Works Remotely at Least 50% of the Time", p8, order=["Yes", "No"]
    )
    saved.append(p8)

    # 9. Cramér's V association heatmap
    p9 = FIGURES_DIR / "09_cramers_v_heatmap.png"
    heatmap_cols = [
        "treatment", "family_history", "Gender", "benefits", "care_options",
        "wellness_program", "seek_help", "anonymity", "leave",
        "mental_health_consequence", "coworkers", "supervisor",
        "obs_consequence", "remote_work", "no_employees",
    ]
    mat = cramers_v_matrix(df, heatmap_cols)
    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    sns.heatmap(
        mat, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=0.75,
        linewidths=0.4, square=True, cbar_kws={"label": "Cramér's V (0 = none, 1 = strong)"},
        annot_kws={"size": 8}, ax=ax,
    )
    ax.set_title("Cramér's V Association Heatmap (Key Survey Variables)", pad=14)
    plt.xticks(rotation=35, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    fig.savefig(p9, bbox_inches="tight")
    plt.close(fig)
    saved.append(p9)

    # 10. work_interfere (to show why it leaks the target)
    p10 = FIGURES_DIR / "10_work_interfere_treatment.png"
    plot_treatment_rate_bar(
        df, "work_interfere", "Treatment Rate by Reported Work Interference",
        "Work Interference (excluded from main ML model due to leakage)",
        p10, order=WORK_INTERFERE_ORDER, rotate=12,
        subtitle="Notice 'Unknown / N/A' has a very low rate — answers strongly reveal treatment status."
    )
    saved.append(p10)

    print(f"Generated {len(saved)} EDA charts in {FIGURES_DIR}:")
    for p in saved:
        print(f"  - {p.name}")
    return saved


if __name__ == "__main__":
    generate_all_eda_charts()
