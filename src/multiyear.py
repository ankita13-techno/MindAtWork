"""Multi-year OSMI Mental Health in Tech Survey harmonization (2014–2020).

Combines all six real OSMI survey CSVs in data/:
  - survey.csv      (2014)
  - survey_2016.csv (2016)
  - survey_2017.csv (2017)
  - survey_2018.csv (2018)
  - survey_2019.csv (2019)
  - survey_2020.csv (2020)

Outputs:
  - data/osmi_multiyear_clean.csv
  - SQLite table `survey_multiyear` in data/mindatwork.db
  - outputs/multiyear_summary.json
  - outputs/figures/18_multiyear_trends.png
  - outputs/figures/19_multiyear_benefits_gap.png

Note: Surveys evolved slightly across years (e.g., smaller waves in 2018–2020,
and 2016+ skip employer questions for self-employed respondents). All missing
employer items for self-employed respondents are labelled honestly as
'N/A (Self-employed)'.
"""

import json
import re
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.clean import MAX_AGE, MIN_AGE, normalize_gender
from src.load import DB_PATH, PROJECT_ROOT, load_clean_data

DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

MULTIYEAR_CSV_PATH = DATA_DIR / "osmi_multiyear_clean.csv"
MULTIYEAR_SUMMARY_PATH = OUTPUTS_DIR / "multiyear_summary.json"

CORE_COLS = [
    "year", "Age", "Gender", "Country", "self_employed", "family_history",
    "treatment", "no_employees", "tech_company", "benefits", "care_options",
    "wellness_program", "seek_help", "anonymity", "leave", "coworkers",
    "supervisor",
]


def _clean_header(col: str) -> str:
    """Strip HTML tags, asterisks, and non-breaking spaces from OSMI headers."""
    text = re.sub(r"<[^>]+>", "", str(col))
    return text.replace("\xa0", " ").replace("*", "").strip()


def _find_col(columns: list[str], pattern: str) -> str | None:
    for col in columns:
        if re.search(pattern, col, flags=re.IGNORECASE):
            return col
    return None


def _norm_bool_yn(val: object) -> str:
    """Normalize 1/0, True/False, Yes/No into 'Yes' / 'No' / 'Unknown'."""
    if pd.isna(val):
        return "Unknown"
    if isinstance(val, (bool, np.bool_)):
        return "Yes" if val else "No"
    text = str(val).strip().lower()
    if text in ("1", "1.0", "true", "yes"):
        return "Yes"
    if text in ("0", "0.0", "false", "no"):
        return "No"
    return "Unknown"


def _norm_choice(val: object, is_self_employed: bool = False) -> str:
    """Standardize categorical survey responses consistently."""
    if pd.isna(val):
        return "N/A (Self-employed)" if is_self_employed else "Unknown"
    text = str(val).strip()
    low = text.lower()
    if low in ("i don't know", "don't know"):
        return "Don't know"
    if low in ("i am not sure", "not sure"):
        return "Not sure"
    if low in ("not eligible for coverage / n/a", "not eligible for coverage / na"):
        return "Not eligible / N/A"
    if low in ("neither easy nor difficult",):
        return "Neutral"
    if low in ("difficult",):
        return "Very difficult"
    return text


def _norm_country(val: object) -> str:
    if pd.isna(val):
        return "Unknown"
    text = str(val).strip()
    if text == "United States of America":
        return "United States"
    return text


def _harmonize_2014() -> pd.DataFrame:
    df = load_clean_data().copy()
    df["year"] = 2014
    out = df[[c for c in CORE_COLS if c in df.columns]].copy()
    out["Country"] = out["Country"].map(_norm_country)
    return out


def _harmonize_wave(year: int, path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, na_values=["NA", "N/A", "na", ""])
    raw.columns = [_clean_header(c) for c in raw.columns]
    cols = raw.columns.tolist()

    col_map = {
        "Age": _find_col(cols, r"^What is your age\?"),
        "Gender": _find_col(cols, r"^What is your gender\?"),
        "Country": _find_col(cols, r"country do you live in\?"),
        "self_employed": _find_col(cols, r"^Are you self-employed\?"),
        "family_history": _find_col(cols, r"family history of mental illness"),
        "treatment": _find_col(cols, r"ever sought treatment"),
        "no_employees": _find_col(cols, r"^How many employees does your company"),
        "tech_company": _find_col(cols, r"^Is your employer primarily a tech company"),
        "benefits": _find_col(cols, r"^Does your employer provide mental health benefits"),
        "care_options": _find_col(cols, r"^Do you know the options for mental health care"),
        "wellness_program": _find_col(cols, r"formally discussed mental health"),
        "seek_help": _find_col(cols, r"^Does your employer offer resources to learn more"),
        "anonymity": _find_col(cols, r"^Is your anonymity protected"),
        "leave": _find_col(cols, r"medical leave from work"),
        "coworkers": _find_col(cols, r"discussing a mental health (disorder|issue) with your coworkers\?"),
        "supervisor": _find_col(cols, r"discussing a mental health (disorder|issue) with your direct supervisor"),
    }

    out = pd.DataFrame(index=raw.index)
    out["year"] = year
    out["Age"] = pd.to_numeric(raw[col_map["Age"]], errors="coerce") if col_map["Age"] else np.nan
    out["Gender"] = raw[col_map["Gender"]].apply(normalize_gender) if col_map["Gender"] else "Other"
    out["Country"] = raw[col_map["Country"]].apply(_norm_country) if col_map["Country"] else "Unknown"
    out["self_employed"] = raw[col_map["self_employed"]].apply(_norm_bool_yn) if col_map["self_employed"] else "Unknown"
    out["treatment"] = raw[col_map["treatment"]].apply(_norm_bool_yn) if col_map["treatment"] else "Unknown"
    out["family_history"] = raw[col_map["family_history"]].apply(_norm_choice) if col_map["family_history"] else "Unknown"
    out["tech_company"] = raw[col_map["tech_company"]].apply(_norm_bool_yn) if col_map["tech_company"] else "Unknown"

    se_flags = (out["self_employed"] == "Yes").tolist()
    for col in ["no_employees", "benefits", "care_options", "wellness_program",
                "seek_help", "anonymity", "leave", "coworkers", "supervisor"]:
        src_col = col_map[col]
        if src_col:
            out[col] = [_norm_choice(v, se) for v, se in zip(raw[src_col].tolist(), se_flags)]
        else:
            out[col] = "Unknown"

    # Keep valid working ages (18–72) and known treatment values
    out = out[out["Age"].between(MIN_AGE, MAX_AGE) & out["treatment"].isin(["Yes", "No"])].copy()
    out["Age"] = out["Age"].astype(int)
    return out


def _build_charts(df: pd.DataFrame, summary: dict) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    years = [str(r["year"]) for r in summary["by_year"]]
    treat_rates = [r["treatment_rate_pct"] for r in summary["by_year"]]
    fam_rates = [r["family_history_yes_pct"] for r in summary["by_year"]]
    ben_yes = [r["employed_benefits_yes_pct"] for r in summary["by_year"]]
    ben_dk = [r["employed_benefits_dk_pct"] for r in summary["by_year"]]
    care_yes = [r["employed_care_yes_pct"] for r in summary["by_year"]]
    counts = [r["n_respondents"] for r in summary["by_year"]]

    # Figure 18: Multi-year Treatment & Family History Trends + Sample Size
    p18 = FIGURES_DIR / "18_multiyear_trends.png"
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    axes[0].plot(years, treat_rates, "o-", color="#2E6F95", linewidth=2.3, markersize=7, label="Sought Treatment (%)")
    axes[0].plot(years, fam_rates, "s--", color="#C8553D", linewidth=1.8, markersize=6, label="Family History = Yes (%)")
    for x, y_val in zip(years, treat_rates):
        axes[0].text(x, y_val + 2.0, f"{y_val:.1f}%", ha="center", fontsize=8.5, color="#1F4E6A")
    axes[0].set_ylim(25, 80)
    axes[0].set_title("Treatment & Family History Rates (2014–2020)")
    axes[0].set_ylabel("Percentage of Respondents (%)")
    axes[0].legend(loc="lower right", fontsize=9)

    bars = axes[1].bar(years, counts, color="#7FA99B", edgecolor="#334155", width=0.58)
    for bar, cnt in zip(bars, counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, cnt + 25, f"{cnt:,}", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, max(counts) * 1.18)
    axes[1].set_title("Clean Sample Size per Survey Wave")
    axes[1].set_ylabel("Respondents (after age 18–72 filter)")
    sns.despine(ax=axes[0])
    sns.despine(ax=axes[1])
    plt.tight_layout()
    fig.savefig(p18, bbox_inches="tight")
    plt.close(fig)

    # Figure 19: Employed Respondents — Benefits & Care Options Awareness Over Time
    p19 = FIGURES_DIR / "19_multiyear_benefits_gap.png"
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    ax.plot(years, ben_yes, "o-", color="#2E6F95", linewidth=2.2, label="Benefits = Yes")
    ax.plot(years, care_yes, "s-", color="#7FA99B", linewidth=2.2, label="Knows Care Options = Yes")
    ax.plot(years, ben_dk, "^--", color="#D97706", linewidth=1.8, label="Benefits = Don't know")
    ax.set_ylim(10, 75)
    ax.set_ylabel("Share of Non-Self-Employed Respondents (%)")
    ax.set_xlabel("OSMI Survey Year")
    ax.set_title("Employer Mental Health Benefits & Care Awareness (2014–2020)", pad=12)
    ax.legend(loc="best")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p19, bbox_inches="tight")
    plt.close(fig)


def run_multiyear_pipeline() -> dict:
    """Harmonize all available OSMI waves, store in CSV + SQLite, and save summary + charts."""
    frames = [_harmonize_2014()]
    waves = [
        (2016, DATA_DIR / "survey_2016.csv"),
        (2017, DATA_DIR / "survey_2017.csv"),
        (2018, DATA_DIR / "survey_2018.csv"),
        (2019, DATA_DIR / "survey_2019.csv"),
        (2020, DATA_DIR / "survey_2020.csv"),
    ]
    for yr, path in waves:
        if path.exists():
            frames.append(_harmonize_wave(yr, path))

    combined = pd.concat(frames, ignore_index=True)

    # Keep top 10 countries overall; group smaller ones as 'Other' for clean charts
    top_countries = combined["Country"].value_counts().head(10).index.tolist()
    if "Other" not in top_countries:
        top_countries = [c for c in top_countries if c != "Unknown"][:9]
    combined["Country_Grouped"] = combined["Country"].where(combined["Country"].isin(top_countries), "Other")

    # Save CSV and SQLite table alongside 2014 survey_clean
    combined.to_csv(MULTIYEAR_CSV_PATH, index=False)
    with sqlite3.connect(DB_PATH) as conn:
        combined.to_sql("survey_multiyear", conn, if_exists="replace", index=False)

    # Year-by-year summary
    by_year = []
    for yr in sorted(combined["year"].unique()):
        sub = combined[combined["year"] == yr]
        emp = sub[sub["self_employed"] == "No"]
        by_year.append({
            "year": int(yr),
            "n_respondents": int(len(sub)),
            "n_employed": int(len(emp)),
            "median_age": round(float(sub["Age"].median()), 1),
            "treatment_rate_pct": round(float((sub["treatment"] == "Yes").mean() * 100), 1),
            "family_history_yes_pct": round(float((sub["family_history"] == "Yes").mean() * 100), 1),
            "employed_benefits_yes_pct": round(float((emp["benefits"] == "Yes").mean() * 100), 1),
            "employed_benefits_dk_pct": round(float((emp["benefits"] == "Don't know").mean() * 100), 1),
            "employed_care_yes_pct": round(float((emp["care_options"] == "Yes").mean() * 100), 1),
            "employed_anonymity_yes_pct": round(float((emp["anonymity"] == "Yes").mean() * 100), 1),
            "employed_anonymity_dk_pct": round(float((emp["anonymity"] == "Don't know").mean() * 100), 1),
            "employed_supervisor_yes_pct": round(float((emp["supervisor"] == "Yes").mean() * 100), 1),
            "employed_wellness_yes_pct": round(float((emp["wellness_program"] == "Yes").mean() * 100), 1),
            "us_share_pct": round(float((sub["Country"] == "United States").mean() * 100), 1),
        })

    summary = {
        "total_rows": int(len(combined)),
        "years": [int(y) for y in sorted(combined["year"].unique())],
        "overall_treatment_rate_pct": round(float((combined["treatment"] == "Yes").mean() * 100), 1),
        "by_year": by_year,
        "core_columns": CORE_COLS + ["Country_Grouped"],
        "notes": [
            "Combines real OSMI Mental Health in Tech Survey waves: 2014, 2016, 2017, 2018, 2019, and 2020.",
            "No 2015 OSMI survey exists publicly, so the timeline moves from 2014 to 2016.",
            "Sample sizes decline sharply in 2018–2020; interpret later percentages cautiously.",
            "Starting in 2016, self-employed respondents skipped employer questions (labelled 'N/A (Self-employed)').",
            "Question wording changed slightly across waves (e.g., 2016+ added 'Don't know' to family_history).",
        ],
    }
    with open(MULTIYEAR_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _build_charts(combined, summary)

    print("=" * 72)
    print("MULTI-YEAR OSMI HARMONIZATION COMPLETE (2014–2020)")
    print("=" * 72)
    print(f"Total clean harmonized rows: {summary['total_rows']:,} across {summary['years']}")
    print(f"{'Year':<6} {'Rows':>6} {'Employed':>9} {'Treat%':>8} {'FamHist%':>9} {'BenYes%':>8} {'BenDK%':>7} {'CareYes%':>9} {'US%':>6}")
    print("-" * 72)
    for r in by_year:
        print(
            f"{r['year']:<6} {r['n_respondents']:>6} {r['n_employed']:>9} "
            f"{r['treatment_rate_pct']:>7.1f}% {r['family_history_yes_pct']:>8.1f}% "
            f"{r['employed_benefits_yes_pct']:>7.1f}% {r['employed_benefits_dk_pct']:>6.1f}% "
            f"{r['employed_care_yes_pct']:>8.1f}% {r['us_share_pct']:>5.1f}%"
        )
    print("=" * 72)
    print(f"Saved: {MULTIYEAR_CSV_PATH}")
    print(f"Saved: SQLite table `survey_multiyear` in {DB_PATH}")
    print(f"Saved: {MULTIYEAR_SUMMARY_PATH}")
    print("Saved: outputs/figures/18_multiyear_trends.png, 19_multiyear_benefits_gap.png")
    return summary


if __name__ == "__main__":
    run_multiyear_pipeline()
