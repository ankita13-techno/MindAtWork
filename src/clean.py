"""Data cleaning and SQLite storage pipeline for MindAtWork.

Steps performed (all logged in plain English and saved to JSON):
1. Load raw data/survey.csv and print inspection stats.
2. Drop Timestamp (metadata) and comments (87% missing free text).
3. Keep realistic working ages (18 to 72 inclusive).
4. Standardize free-text Gender entries into Male, Female, Other.
5. Fill missing self_employed with the mode and missing work_interfere
   with 'Unknown / N/A' (avoiding false assumptions).
6. Drop state (mostly missing, US-only) and group countries with < 10
   responses into 'Other'.
7. Remove exact duplicate rows if any appear after dropping Timestamp/comments.
8. Save data/clean.csv, SQLite table data/mindatwork.db -> survey_clean,
   and outputs/cleaning_summary.json.
"""

import json
import sqlite3
from pathlib import Path

import pandas as pd

from src.load import CLEAN_DATA_PATH, DB_PATH, PROJECT_ROOT, inspect_data, load_raw_data

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SUMMARY_PATH = OUTPUTS_DIR / "cleaning_summary.json"

MIN_AGE = 18
MAX_AGE = 72
MIN_COUNTRY_COUNT = 10

# Explicit lowercased sets for transparent, auditable gender grouping
MALE_VALUES = {
    "male", "m", "male-ish", "maile", "mal", "male (cis)", "make", "male ",
    "man", "msle", "mail", "malr", "cis man", "cis male",
}
FEMALE_VALUES = {
    "female", "f", "woman", "femake", "female ", "cis-female/femme",
    "female (cis)", "femail", "cis female", "trans-female", "female (trans)",
    "trans woman",
}


def normalize_gender(value: object) -> str:
    """Group free-text Gender entries into 'Male', 'Female', or 'Other'.

    Any unclear, non-binary, genderqueer, missing, or humorous entries are
    placed in 'Other' rather than discarded or guessed.
    """
    if pd.isna(value):
        return "Other"
    text = str(value).strip().lower()
    # Check both stripped and original lowercase (some values have trailing spaces)
    raw_lower = str(value).lower()
    if text in MALE_VALUES or raw_lower in MALE_VALUES:
        return "Male"
    if text in FEMALE_VALUES or raw_lower in FEMALE_VALUES:
        return "Female"
    return "Other"


def clean_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply all cleaning steps and return (cleaned_df, summary_dict)."""
    df = raw_df.copy()
    summary = {
        "raw_rows": int(raw_df.shape[0]),
        "raw_cols": int(raw_df.shape[1]),
        "raw_missing_total": int(raw_df.isna().sum().sum()),
        "raw_missing_by_col": {k: int(v) for k, v in raw_df.isna().sum().items() if v > 0},
        "raw_duplicates": int(raw_df.duplicated().sum()),
        "raw_unique_genders": int(raw_df["Gender"].nunique(dropna=True)),
        "raw_unique_countries": int(raw_df["Country"].nunique(dropna=True)),
    }

    # 1. Drop Timestamp and comments
    dropped_cols = [c for c in ["Timestamp", "comments"] if c in df.columns]
    df = df.drop(columns=dropped_cols)
    summary["dropped_initial_cols"] = dropped_cols

    # 2. Remove impossible ages (keep 18-72 inclusive)
    age_numeric = pd.to_numeric(df["Age"], errors="coerce")
    bad_age_mask = age_numeric.isna() | (age_numeric < MIN_AGE) | (age_numeric > MAX_AGE)
    removed_ages = df.loc[bad_age_mask, "Age"].tolist()
    df = df.loc[~bad_age_mask].copy()
    df["Age"] = age_numeric.loc[~bad_age_mask].astype(int)
    summary["rows_removed_bad_age"] = int(bad_age_mask.sum())
    summary["bad_ages_removed"] = [
        int(a) if pd.notna(a) and float(a).is_integer() else str(a)
        for a in sorted(removed_ages, key=lambda x: str(x))
    ]
    summary["age_min_clean"] = int(df["Age"].min())
    summary["age_max_clean"] = int(df["Age"].max())

    # 3. Standardize Gender into Male / Female / Other
    df["Gender"] = df["Gender"].apply(normalize_gender)
    summary["gender_counts_clean"] = {
        k: int(v) for k, v in df["Gender"].value_counts().items()
    }

    # 4. Fill missing self_employed (mode) and work_interfere (explicit unknown category)
    if "self_employed" in df.columns:
        self_emp_missing = int(df["self_employed"].isna().sum())
        modes = df["self_employed"].mode()
        self_emp_mode = str(modes.iloc[0]) if not modes.empty else "No"
        df["self_employed"] = df["self_employed"].fillna(self_emp_mode)
        summary["self_employed_missing_filled"] = self_emp_missing
        summary["self_employed_fill_value"] = self_emp_mode

    if "work_interfere" in df.columns:
        wi_missing = int(df["work_interfere"].isna().sum())
        df["work_interfere"] = df["work_interfere"].fillna("Unknown / N/A")
        summary["work_interfere_missing_filled"] = wi_missing
        summary["work_interfere_fill_value"] = "Unknown / N/A"

    # 5. Drop state (high missingness, US-only) and group rare countries (<10 rows)
    if "state" in df.columns:
        summary["state_missing_before_drop"] = int(df["state"].isna().sum())
        df = df.drop(columns=["state"])
        summary["dropped_state_col"] = True

    if "Country" in df.columns:
        country_counts = df["Country"].value_counts()
        rare_countries = country_counts[country_counts < MIN_COUNTRY_COUNT].index.tolist()
        df["Country"] = df["Country"].where(~df["Country"].isin(rare_countries), "Other")
        summary["rare_countries_grouped_count"] = len(rare_countries)
        summary["min_country_count_threshold"] = MIN_COUNTRY_COUNT
        summary["country_counts_clean"] = {
            k: int(v) for k, v in df["Country"].value_counts().items()
        }

    # 6. Check and drop exact duplicates (after removing Timestamp & comments)
    dup_after = int(df.duplicated().sum())
    if dup_after > 0:
        df = df.drop_duplicates().copy()
    summary["duplicates_removed_after_drop"] = dup_after

    # Final stats
    df = df.reset_index(drop=True)
    summary["clean_rows"] = int(df.shape[0])
    summary["clean_cols"] = int(df.shape[1])
    summary["clean_missing_total"] = int(df.isna().sum().sum())
    summary["clean_columns"] = df.columns.tolist()
    summary["treatment_counts"] = {
        k: int(v) for k, v in df["treatment"].value_counts().items()
    }
    summary["treatment_rate_pct"] = round(float((df["treatment"] == "Yes").mean() * 100), 2)

    return df, summary


def save_to_sqlite(df: pd.DataFrame, db_path: Path = DB_PATH, table_name: str = "survey_clean") -> None:
    """Write the cleaned DataFrame into a SQLite database table."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)


def print_summary(summary: dict) -> None:
    """Print a plain-English before/after cleaning report."""
    print("\n" + "=" * 65)
    print("BEFORE / AFTER CLEANING SUMMARY")
    print("=" * 65)
    print(f"Rows:          {summary['raw_rows']} -> {summary['clean_rows']} "
          f"(removed {summary['rows_removed_bad_age']} bad-age + "
          f"{summary['duplicates_removed_after_drop']} duplicate rows)")
    print(f"Columns:       {summary['raw_cols']} -> {summary['clean_cols']} "
          f"(dropped: Timestamp, comments, state)")
    print(f"Missing cells: {summary['raw_missing_total']} -> {summary['clean_missing_total']}")
    print(f"\nDecisions explained:")
    print(f"  - Timestamp & comments dropped: Timestamp is metadata; comments is "
          f"missing for {summary['raw_missing_by_col'].get('comments', 0)} rows.")
    print(f"  - Age filtered to {MIN_AGE}-{MAX_AGE}: removed {summary['rows_removed_bad_age']} "
          f"impossible values -> {summary['bad_ages_removed']}.")
    print(f"  - Gender grouped: {summary['raw_unique_genders']} free-text entries -> 3 groups "
          f"{summary['gender_counts_clean']}.")
    print(f"  - self_employed filled: {summary.get('self_employed_missing_filled', 0)} missing "
          f"values replaced with mode '{summary.get('self_employed_fill_value')}'.")
    print(f"  - work_interfere filled: {summary.get('work_interfere_missing_filled', 0)} missing "
          f"values replaced with 'Unknown / N/A' (kept honest; excluded from main ML model).")
    print(f"  - state dropped: {summary.get('state_missing_before_drop', 0)} missing values "
          f"(only collected for US respondents).")
    print(f"  - Country grouped: {summary.get('rare_countries_grouped_count', 0)} countries with "
          f"< {MIN_COUNTRY_COUNT} responses grouped into 'Other'.")
    print(f"  - Duplicates checked after dropping Timestamp/comments: "
          f"{summary['duplicates_removed_after_drop']} removed.")
    print(f"\nTarget balance (treatment): {summary['treatment_counts']} "
          f"({summary['treatment_rate_pct']}% Yes)")
    print("=" * 65)


def run_cleaning() -> tuple[pd.DataFrame, dict]:
    """Execute the full cleaning pipeline and save CSV, SQLite, and JSON summary."""
    raw_df = load_raw_data()
    inspect_data(raw_df, "BEFORE CLEANING (RAW DATA)")

    clean_df, summary = clean_dataframe(raw_df)
    inspect_data(clean_df, "AFTER CLEANING (CLEAN DATA)")

    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    clean_df.to_csv(CLEAN_DATA_PATH, index=False)
    save_to_sqlite(clean_df, DB_PATH, "survey_clean")
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_summary(summary)
    print(f"\nSaved: {CLEAN_DATA_PATH}")
    print(f"Saved: {DB_PATH} (table: survey_clean)")
    print(f"Saved: {SUMMARY_PATH}")
    return clean_df, summary


if __name__ == "__main__":
    run_cleaning()
