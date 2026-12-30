"""Statistical hypothesis testing for MindAtWork.

Performs:
- Chi-square tests of independence + Cramér's V effect size between
  `treatment` and every categorical feature.
- Multiple-testing correction: Benjamini-Hochberg (FDR) and Bonferroni.
- Both Mann-Whitney U test (non-parametric) and Welch's t-test for `Age`.

Note: Statistical significance shows what is *associated with* treatment,
never what *causes* treatment.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, false_discovery_control, mannwhitneyu, shapiro, ttest_ind

from src.load import PROJECT_ROOT, load_clean_data

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
STATS_CSV_PATH = OUTPUTS_DIR / "stats_results.csv"
AGE_TEST_JSON_PATH = OUTPUTS_DIR / "age_test_results.json"

ALPHA = 0.05


def effect_size_label(v: float) -> str:
    """Plain-English label for Cramér's V magnitude."""
    if v < 0.10:
        return "Negligible"
    if v < 0.20:
        return "Weak"
    if v < 0.30:
        return "Moderate"
    return "Strong"


def run_categorical_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Run chi-square + Cramér's V between treatment and each categorical column."""
    cat_cols = [c for c in df.columns if c not in ("treatment", "Age")]
    rows = []

    for col in cat_cols:
        table = pd.crosstab(df[col], df["treatment"])
        chi2, p_val, dof, _ = chi2_contingency(table)
        n = int(table.sum().sum())
        min_dim = min(table.shape) - 1
        cramers_v = float(np.sqrt(max(chi2 / n, 0.0) / min_dim)) if min_dim > 0 else 0.0

        # Flag work_interfere clearly as leakage-prone
        is_leakage = col == "work_interfere"
        rows.append({
            "feature": col,
            "test": "Chi-Square",
            "chi2": round(float(chi2), 3),
            "dof": int(dof),
            "p_value": float(p_val),
            "cramers_v": round(cramers_v, 4),
            "effect_size": effect_size_label(cramers_v),
            "leakage_flag": is_leakage,
        })

    results = pd.DataFrame(rows)
    # Multiple-testing corrections across all tests conducted
    p_vals = results["p_value"].to_numpy()
    results["p_adj_fdr"] = false_discovery_control(p_vals, method="bh")
    results["p_adj_bonferroni"] = np.minimum(p_vals * len(p_vals), 1.0)
    results["significant_fdr_0_05"] = results["p_adj_fdr"] < ALPHA
    results["significant_bonferroni_0_05"] = results["p_adj_bonferroni"] < ALPHA

    # Build one-line plain-English interpretations ("associated with", never "causes")
    interpretations = []
    for _, row in results.iterrows():
        feat = row["feature"]
        v = row["cramers_v"]
        eff = row["effect_size"].lower()
        if row["significant_fdr_0_05"]:
            msg = (
                f"{feat} is significantly associated with treatment "
                f"({eff} effect, Cramér's V={v:.3f}, FDR p={row['p_adj_fdr']:.2e})."
            )
            if row["leakage_flag"]:
                msg += " Note: excluded from main ML model due to target leakage."
        else:
            msg = (
                f"No statistically significant association found between {feat} "
                f"and treatment after FDR correction (p={row['p_adj_fdr']:.3f})."
            )
        interpretations.append(msg)

    results["interpretation"] = interpretations
    results = results.sort_values(
        by=["leakage_flag", "cramers_v"], ascending=[True, False]
    ).reset_index(drop=True)
    return results


def run_age_tests(df: pd.DataFrame) -> dict:
    """Compare Age between treatment='Yes' and treatment='No'."""
    age_yes = df.loc[df["treatment"] == "Yes", "Age"].to_numpy()
    age_no = df.loc[df["treatment"] == "No", "Age"].to_numpy()

    # Check normality using Shapiro-Wilk (sample up to 500 for readability)
    _, norm_p_yes = shapiro(age_yes[:500])
    _, norm_p_no = shapiro(age_no[:500])

    # Non-parametric Mann-Whitney U (primary, robust to right-skewed age)
    u_stat, mw_p = mannwhitneyu(age_yes, age_no, alternative="two-sided")
    # Parametric Welch's t-test (reported alongside for completeness)
    t_stat, t_p = ttest_ind(age_yes, age_no, equal_var=False)

    # Rank-biserial correlation as effect size for Mann-Whitney U
    n1, n2 = len(age_yes), len(age_no)
    rank_biserial = float(1 - (2 * u_stat) / (n1 * n2))

    sig = mw_p < ALPHA
    interpretation = (
        f"Age is significantly associated with treatment (Mann-Whitney p={mw_p:.4f}; "
        f"median Yes={np.median(age_yes):.0f} vs No={np.median(age_no):.0f})."
        if sig
        else f"Age is not strongly separated between groups at alpha=0.05 (Mann-Whitney p={mw_p:.4f}; "
             f"median Yes={np.median(age_yes):.0f} vs No={np.median(age_no):.0f})."
    )

    return {
        "n_yes": int(n1),
        "n_no": int(n2),
        "mean_yes": round(float(np.mean(age_yes)), 2),
        "mean_no": round(float(np.mean(age_no)), 2),
        "median_yes": round(float(np.median(age_yes)), 1),
        "median_no": round(float(np.median(age_no)), 1),
        "std_yes": round(float(np.std(age_yes, ddof=1)), 2),
        "std_no": round(float(np.std(age_no, ddof=1)), 2),
        "shapiro_p_yes": float(norm_p_yes),
        "shapiro_p_no": float(norm_p_no),
        "mann_whitney_u": round(float(u_stat), 2),
        "mann_whitney_p": float(mw_p),
        "rank_biserial_r": round(rank_biserial, 4),
        "welch_t": round(float(t_stat), 3),
        "welch_p": float(t_p),
        "significant_0_05": bool(sig),
        "h0": "The distribution of Age is the same for respondents who sought treatment and those who did not.",
        "h1": "The distribution of Age differs between respondents who sought treatment and those who did not.",
        "primary_test": "Mann-Whitney U (chosen because Age is right-skewed / non-normal by Shapiro-Wilk).",
        "interpretation": interpretation,
    }


def run_stats() -> tuple[pd.DataFrame, dict]:
    """Execute all hypothesis tests, print readable output, and save artifacts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_data()

    cat_results = run_categorical_tests(df)
    age_results = run_age_tests(df)

    cat_results.to_csv(STATS_CSV_PATH, index=False)
    with open(AGE_TEST_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(age_results, f, indent=2)

    print("=" * 78)
    print("HYPOTHESIS TESTING SUMMARY (MULTIPLE-TESTING CORRECTED)")
    print("=" * 78)
    print("Null hypothesis (H0): The factor and treatment status are independent.")
    print("Alt  hypothesis (H1): The factor is associated with treatment status.")
    print(f"Correction applied: Benjamini-Hochberg (FDR) & Bonferroni across {len(cat_results)} tests.")
    print("Language reminder: 'associated with', never 'causes'.\n")
    print(f"{'Feature':<28} {'Chi2':>8} {'V':>7} {'p_adj(FDR)':>12} {'Sig?':>6} {'Effect':<11}")
    print("-" * 78)
    for _, row in cat_results.iterrows():
        flag = " *" if row["leakage_flag"] else ""
        sig = "Yes" if row["significant_fdr_0_05"] else "No"
        print(
            f"{(row['feature'] + flag):<28} {row['chi2']:>8.2f} {row['cramers_v']:>7.3f} "
            f"{row['p_adj_fdr']:>12.2e} {sig:>6} {row['effect_size']:<11}"
        )
    print("(* = leakage-prone feature, excluded from main ML model)\n")
    print("AGE COMPARISON (Yes vs No):")
    print(f"  Mean   : Yes={age_results['mean_yes']} vs No={age_results['mean_no']}")
    print(f"  Median : Yes={age_results['median_yes']} vs No={age_results['median_no']}")
    print(f"  Shapiro-Wilk normality p: Yes={age_results['shapiro_p_yes']:.2e}, No={age_results['shapiro_p_no']:.2e}")
    print(f"  Mann-Whitney U={age_results['mann_whitney_u']}, p={age_results['mann_whitney_p']:.4f}")
    print(f"  Welch's t={age_results['welch_t']}, p={age_results['welch_p']:.4f}")
    print(f"  Meaning: {age_results['interpretation']}")
    print("=" * 78)
    print(f"Saved: {STATS_CSV_PATH}")
    print(f"Saved: {AGE_TEST_JSON_PATH}")
    return cat_results, age_results


if __name__ == "__main__":
    run_stats()
