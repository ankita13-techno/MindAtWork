# MindAtWork: Workplace Mental Health Analytics

An educational Data Analytics & Machine Learning multi-page Streamlit project analysing which workplace factors are **associated with** employees seeking mental health treatment across **6 real OSMI surveys (2014–2020)**.

> **Disclaimer:** *Educational estimate, not a diagnosis. Speak to a qualified professional.*  
> All statistical findings describe **associations**, never **causation**. The dashboard does not store any data entered or uploaded by users.

## Datasets Included (`data/`)

| File | Description |
|---|---|
| `survey.csv` | Raw OSMI 2014 Mental Health in Tech Survey (primary Build Guide dataset, 1,259 rows) |
| `clean.csv` | Cleaned 2014 dataset (1,247 rows × 24 cols, 0 missing cells) |
| `survey_2016.csv` – `survey_2020.csv` | Additional raw OSMI survey waves (2016, 2017, 2018, 2019, 2020) |
| `osmi_multiyear_clean.csv` | Harmonized multi-year dataset across 2014–2020 (4,374 clean rows) |
| `mindatwork.db` | Local SQLite database containing `survey_clean` and `survey_multiyear` (gitignored; rebuilt by `src/clean.py` and `src/multiyear.py`) |

- **Primary Kaggle link:** https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey
- **OSMI 2016–2020 waves:** https://osmhhelp.org/research.html (via public GitHub mirrors)

## App Pages (Multi-Page Streamlit)

Launch with `streamlit run app.py`:

- **Home (`app.py` → `pages/0_Overview.py`)** — Multi-page router (`st.navigation` + `st.Page`), executive KPIs across 2014 and 2014–2020, page navigation cards, cleaning summary, highlight charts
- **1. Explore Data (`pages/1_Explore_Data.py`)** — Interactive filters, Plotly distributions, customizable cross-tab heatmap, CSV download
- **2. Statistics & Tests (`pages/2_Statistics_and_Tests.py`)** — Chi-square, Cramér's V, FDR/Bonferroni corrections, Age tests, leakage explanation
- **3. ML Models & Leakage (`pages/3_Models_and_Leakage.py`)** — 5-fold CV comparison, GridSearchCV tuning, confusion matrices, ROC curves, leakage inflation table
- **4. Predict (`pages/4_Predict.py`)** — Single-profile form (gauge + local contributing factors) & batch CSV upload with column checks, downloadable report, mandatory disclaimer
- **5. Workplace Clusters (`pages/5_Workplace_Clusters.py`)** — K-Means + PCA scatter, cluster profiles, treatment rates, honest weak-separation note
- **6. Multi-Year Trends (`pages/6_Multi_Year_Trends.py`)** — Year-by-year trends across OSMI 2014–2020 (treatment, benefits awareness, anonymity, country shifts, downloadable CSV)
- **7. Dataset Library (`pages/7_Dataset_Library.py`)** — Catalog & preview of all CSV files in `data/` plus read-only SQLite query viewer
- **8. Recommendations & Ethics (`pages/8_Recommendations_and_Ethics.py`)** — Rule-based employer suggestions, ethical rules, study limitations

## Setup & Installation

```bash
git clone <your-repo-url>
cd MindAtWork
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Quick launch (all pre-computed CSVs, models, and charts are included; run `clean` & `multiyear` to create the local SQLite database):

```bash
python3 -m src.clean && python3 -m src.multiyear
streamlit run app.py
```

## Full Run Order (Clean Rebuild)

```bash
python3 -m src.load       # Inspect raw 2014 survey.csv
python3 -m src.clean      # Clean 2014 data -> data/clean.csv & SQLite `survey_clean`
python3 -m src.multiyear  # Harmonize 2014–2020 -> osmi_multiyear_clean.csv & SQLite `survey_multiyear`
python3 -m src.eda        # Save 10 EDA charts in outputs/figures/
python3 -m src.stats      # Run hypothesis tests + FDR/Bonferroni correction
python3 -m src.train      # Compare 6 models, tune top 2, save best_model.joblib
python3 -m src.cluster    # Cluster 8 workplace support answers with K-Means/PCA
python3 generate_docs.py  # Build Documentation.docx using real results
streamlit run app.py      # Launch the 9-page interactive dashboard
```

## Key Verified Findings

- **2014 Cleaning:** `1,259 → 1,247` rows (8 bad ages + 4 post-drop duplicates removed), `1,892 → 0` missing cells; target balance `50.52%` Yes / `49.48%` No.
- **Top 2014 non-leakage associations (Cramér's V, FDR-corrected):** `family_history` (0.373), `care_options` (0.273), `benefits` (0.226), `Gender` (0.198), `Country` (0.160), `leave` (0.154).
- **Winning ML model (excluding `work_interfere`):** Tuned **SVM** — CV ROC-AUC `0.7846`, Test ROC-AUC `0.7651`, Test Accuracy `0.7120`, Test F1 `0.7073`. Including `work_interfere` inflated Test ROC-AUC by **`+0.1242`** (`0.8893`).
- **Workplace clusters:** `k = 3`, silhouette `0.146` (weak separation): Strong Visible Support (`66.6%` treatment), Limited Formal Support (`49.5%`), Unsure / Low Awareness (`38.8%`).
- **Multi-year (2014–2020, 4,374 clean rows):** Employer benefits `Yes` rose from `41.0%` (2014) to `59.0%` (2018), while `"Don't know"` fell from `34.1%` to `23.5%`. Note that 2020 had a smaller sample (`n=178`) and major geographic shift (US share dropped to `36.0%`).
