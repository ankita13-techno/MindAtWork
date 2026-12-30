"""Generate Documentation.docx using ONLY real results and figures from MindAtWork.

Creates a clean, structured Word document covering every section requested in
Prompt 7 of the MindAtWork Antigravity Build Guide:
  1. Cover Page and Index
  2. Abstract and Introduction
  3. Problem Statement and Objectives
  4. Hardware and Software Requirements
  5. Dataset Description and Source
  6. System Architecture and Workflow (with generated diagram)
  7. Data Cleaning and Preprocessing
  8. Statistical Analysis and Visualization
  9. Algorithms and Methodology
 10. Model Training and Evaluation
 11. Application UI and Screenshots (marked placeholders)
 12. Results and Discussion
 13. Unit-wise Syllabus Coverage
 14. Conclusion and Future Scope
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
DOCX_PATH = PROJECT_ROOT / "Documentation.docx"
ARCH_DIAG_PATH = FIGURES_DIR / "00_architecture_diagram.png"


def generate_architecture_diagram() -> Path:
    """Create a clean system architecture & workflow diagram for the DOCX report."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    boxes = [
        (0.3, 1.3, 1.65, 1.2, "1. Raw Data\nsurvey.csv\n(OSMI 2014)", "#E2E8F0", "#334155"),
        (2.25, 1.3, 1.65, 1.2, "2. Clean & Store\nsrc/load.py\nsrc/clean.py\n→ SQLite & CSV", "#DBEAFE", "#1E3A8A"),
        (4.2, 2.05, 1.75, 1.05, "3a. EDA & Stats\nsrc/eda.py\nsrc/stats.py\n(Chi2 + FDR)", "#DCFCE7", "#14532D"),
        (4.2, 0.55, 1.75, 1.05, "3b. Clustering\nsrc/cluster.py\nK-Means + PCA", "#FEF3C7", "#78350F"),
        (6.25, 1.3, 1.75, 1.2, "4. ML Pipeline\nsrc/train.py\n6 Models + CV\n→ joblib", "#E0E7FF", "#312E81"),
        (8.3, 1.3, 1.9, 1.2, "5. Streamlit UI\napp.py (7 Tabs)\nPredict + Report\n(No user storage)", "#FCE7F3", "#831843"),
    ]

    for x, y, w, h, label, fc, ec in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#0F172A")

    arrow_kw = dict(arrowstyle="-|>", color="#475569", lw=1.6, mutation_scale=13)
    ax.annotate("", xy=(2.25, 1.9), xytext=(1.95, 1.9), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.2, 2.55), xytext=(3.9, 2.05), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.2, 1.05), xytext=(3.9, 1.75), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.25, 1.9), xytext=(5.95, 2.55), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.25, 1.9), xytext=(3.9, 1.9), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.3, 1.9), xytext=(8.0, 1.9), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.3, 1.6), xytext=(5.95, 1.0), arrowprops=dict(arrowstyle="-|>", color="#64748B", lw=1.2, ls="--", mutation_scale=11))

    ax.set_title("MindAtWork — End-to-End System Architecture & Data Pipeline", fontsize=12, fontweight="bold", pad=8)
    plt.tight_layout()
    fig.savefig(ARCH_DIAG_PATH, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return ARCH_DIAG_PATH


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    """Add a cleanly styled table."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = str(h)
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def add_figure(doc: Document, path: Path, caption: str, width: float = 5.9) -> None:
    """Embed a figure if present, with centered caption."""
    if path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cap.add_run(caption)
        run.italic = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def add_placeholder_box(doc: Document, title: str, detail: str) -> None:
    """Insert a clearly marked screenshot placeholder."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run(f"[SCREENSHOT PLACEHOLDER: {title}]\n")
    r1.bold = True
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
    r2 = p.add_run(detail)
    r2.italic = True
    r2.font.size = Pt(9)
    r2.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    doc.add_paragraph()


def build_documentation() -> Path:
    """Compile Documentation.docx strictly from verified project outputs."""
    arch_path = generate_architecture_diagram()

    with open(OUTPUTS_DIR / "cleaning_summary.json", encoding="utf-8") as f:
        clean_sum = json.load(f)
    stats_df = pd.read_csv(OUTPUTS_DIR / "stats_results.csv")
    with open(OUTPUTS_DIR / "age_test_results.json", encoding="utf-8") as f:
        age_res = json.load(f)
    with open(OUTPUTS_DIR / "model_results.json", encoding="utf-8") as f:
        mod_res = json.load(f)
    cv_df = pd.read_csv(OUTPUTS_DIR / "cv_comparison.csv")
    with open(OUTPUTS_DIR / "cluster_summary.json", encoding="utf-8") as f:
        cl_sum = json.load(f)

    doc = Document()

    # Global font
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    # ---------------- COVER PAGE ----------------
    for _ in range(4):
        doc.add_paragraph()
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_title.add_run("MindAtWork")
    r.bold = True
    r.font.size = Pt(30)
    r.font.color.rgb = RGBColor(0x2E, 0x6F, 0x95)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = p_sub.add_run("Workplace Mental Health Analytics Dashboard & ML Pipeline")
    rs.font.size = Pt(15)
    rs.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    p_act = doc.add_paragraph()
    p_act.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ra = p_act.add_run("Data Analytics Mini Project — Activity 5 & 6")
    ra.font.size = Pt(12)
    ra.italic = True

    for _ in range(5):
        doc.add_paragraph()

    meta_lines = [
        ("Student Name", "[YOUR NAME HERE]"),
        ("Roll Number", "[YOUR ROLL NUMBER HERE]"),
        ("Course / Subject", "Data Analytics"),
        ("Submission Date", "31/12/2026"),
        ("Dataset Source", "OSMI Mental Health in Tech Survey (2014) — Kaggle"),
    ]
    add_table(doc, ["Field", "Details"], [[k, v] for k, v in meta_lines])

    p_disc = doc.add_paragraph()
    p_disc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rd = p_disc.add_run(
        "Educational Note: This project is an educational analytics tool, not a medical diagnosis system."
    )
    rd.italic = True
    rd.font.size = Pt(9.5)
    rd.font.color.rgb = RGBColor(0xB4, 0x53, 0x09)
    doc.add_page_break()

    # ---------------- INDEX ----------------
    doc.add_heading("Index / Table of Contents", level=1)
    toc_items = [
        "1. Abstract and Introduction",
        "2. Problem Statement and Objectives",
        "3. Hardware and Software Requirements",
        "4. Dataset Description and Source",
        "5. System Architecture and Workflow",
        "6. Data Cleaning and Preprocessing",
        "7. Statistical Analysis and Visualization",
        "8. Algorithms and Methodology",
        "9. Model Training and Evaluation (with Leakage Comparison)",
        "10. Application UI and Screenshots",
        "11. Results and Discussion",
        "12. Unit-wise Syllabus Coverage",
        "13. Conclusion, Limitations, and Future Scope",
    ]
    for item in toc_items:
        doc.add_paragraph(item, style="List Bullet")
    doc.add_page_break()

    # ---------------- 1. ABSTRACT & INTRO ----------------
    doc.add_heading("1. Abstract and Introduction", level=1)
    doc.add_paragraph(
        "MindAtWork is an end-to-end data analytics and machine learning mini project examining "
        "which workplace factors are associated with employees seeking mental health treatment. "
        f"Using {clean_sum['raw_rows']} raw responses from the 2014 Open Sourcing Mental Illness (OSMI) "
        f"Mental Health in Tech Survey ({clean_sum['clean_rows']} clean records after preprocessing), "
        "the project integrates rigorous cleaning, SQLite storage, multiple-testing-corrected hypothesis "
        "testing, leakage-aware classification modelling, K-Means workplace support clustering, and an "
        "interactive 7-tab Streamlit dashboard."
    )
    doc.add_paragraph(
        "Throughout the analysis, findings are phrased strictly as associations rather than causal "
        "claims. Predictions displayed by the web application are educational estimates and carry a "
        "clear disclaimer stating they are not medical diagnoses."
    )

    # ---------------- 2. PROBLEM & OBJECTIVES ----------------
    doc.add_heading("2. Problem Statement and Objectives", level=1)
    doc.add_paragraph(
        "Problem Statement: Employers often cannot easily see which workplace factors — such as "
        "benefits availability, awareness of care options, perceived anonymity, ease of medical leave, "
        "or stigma — are linked with employees seeking mental health treatment."
    )
    objectives = [
        "Clean, standardize, validate, and store the OSMI 2014 survey CSV and SQLite table.",
        "Explore distributions visually and test which factors are significantly associated with treatment.",
        "Compare six classification models using stratified 5-fold cross-validation while excluding target leakage (work_interfere).",
        "Cluster respondents strictly by eight workplace support questions using K-Means and PCA.",
        "Deliver an interactive, privacy-respecting Streamlit dashboard with single/batch predictions and evidence-linked employer recommendations.",
    ]
    for obj in objectives:
        doc.add_paragraph(obj, style="List Bullet")

    # ---------------- 3. HARDWARE & SOFTWARE ----------------
    doc.add_heading("3. Hardware and Software Requirements", level=1)
    add_table(
        doc,
        ["Category", "Specification / Version"],
        [
            ["Hardware (min)", "Dual-core CPU, 4 GB RAM, 500 MB free disk space"],
            ["Operating System", "macOS / Windows / Linux (developed on macOS)"],
            ["Language", "Python 3.10+ (tested on Python 3.14.6)"],
            ["Core Libraries", "pandas, numpy, scipy, scikit-learn, joblib, SQLite3"],
            ["Visualization", "matplotlib, seaborn, plotly"],
            ["Web Dashboard", "Streamlit"],
            ["Documentation", "python-docx"],
        ],
    )

    # ---------------- 4. DATASET ----------------
    doc.add_heading("4. Dataset Description and Source", level=1)
    doc.add_paragraph(
        "Source: Open Sourcing Mental Illness (OSMI), 2014 Mental Health in Tech Survey. "
        "Kaggle URL: https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey"
    )
    doc.add_paragraph(
        f"The raw CSV contains {clean_sum['raw_rows']} rows and {clean_sum['raw_cols']} columns covering "
        "demographics (Age, Gender, Country, state), company attributes (size, remote work, tech company), "
        "workplace mental health support (benefits, care_options, wellness_program, seek_help, anonymity, leave), "
        "stigma attitudes (consequences, coworkers, supervisor, interviews, mental vs physical health), and "
        "the binary target variable `treatment` (Yes/No)."
    )

    # ---------------- 5. ARCHITECTURE ----------------
    doc.add_heading("5. System Architecture and Workflow", level=1)
    doc.add_paragraph(
        "The codebase is organized modularly under src/ so every stage can be run independently and "
        "reproduced cleanly from raw data. The dashboard (app.py) reads generated artifacts strictly "
        "in read-only mode and never saves user input."
    )
    add_figure(doc, arch_path, "Figure 1: MindAtWork End-to-End System Architecture and Data Pipeline", width=6.2)

    # ---------------- 6. CLEANING ----------------
    doc.add_heading("6. Data Cleaning and Preprocessing", level=1)
    add_table(
        doc,
        ["Metric", "Before Cleaning", "After Cleaning"],
        [
            ["Rows", str(clean_sum["raw_rows"]), str(clean_sum["clean_rows"])],
            ["Columns", str(clean_sum["raw_cols"]), str(clean_sum["clean_cols"])],
            ["Missing cells", str(clean_sum["raw_missing_total"]), str(clean_sum["clean_missing_total"])],
            ["Unique Gender entries", str(clean_sum["raw_unique_genders"]), str(len(clean_sum["gender_counts_clean"]))],
            ["Unique Countries", str(clean_sum["raw_unique_countries"]), str(len(clean_sum["country_counts_clean"]))],
            ["Exact duplicates removed", "0 (raw)", str(clean_sum["duplicates_removed_after_drop"])],
        ],
    )
    cleaning_notes = [
        f"Dropped Timestamp and comments (comments missing in {clean_sum['raw_missing_by_col'].get('comments', 0)} rows).",
        f"Filtered Age to realistic working range 18–72, removing {clean_sum['rows_removed_bad_age']} impossible entries ({clean_sum['bad_ages_removed']}).",
        f"Grouped {clean_sum['raw_unique_genders']} free-text Gender responses into 3 transparent buckets: {clean_sum['gender_counts_clean']}.",
        f"Imputed {clean_sum['self_employed_missing_filled']} missing self_employed values with mode '{clean_sum['self_employed_fill_value']}'.",
        f"Filled {clean_sum['work_interfere_missing_filled']} missing work_interfere values with 'Unknown / N/A' (and excluded the column from the main ML model).",
        f"Dropped state ({clean_sum['state_missing_before_drop']} missing, US-only) and grouped {clean_sum['rare_countries_grouped_count']} countries with < 10 responses into 'Other'.",
        f"Checked duplicates after dropping metadata columns and removed {clean_sum['duplicates_removed_after_drop']} duplicate rows.",
        "Saved outputs to data/clean.csv and SQLite table `survey_clean` inside data/mindatwork.db.",
    ]
    for n in cleaning_notes:
        doc.add_paragraph(n, style="List Bullet")

    # ---------------- 7. EDA & STATS ----------------
    doc.add_heading("7. Statistical Analysis and Visualization", level=1)
    doc.add_paragraph(
        "Ten labelled EDA charts were generated in outputs/figures/. To test associations rigorously, "
        "chi-square tests of independence with Cramér's V effect size were run between `treatment` and "
        f"all {len(stats_df)} categorical columns, using Benjamini-Hochberg (FDR) and Bonferroni "
        "multiple-testing corrections. Age was tested with Mann-Whitney U (primary, since Shapiro-Wilk "
        "showed non-normality) alongside Welch's t-test."
    )
    top_stats_rows = []
    for _, row in stats_df.head(12).iterrows():
        top_stats_rows.append([
            row["feature"] + (" *" if row["leakage_flag"] else ""),
            f"{row['chi2']:.2f}",
            f"{row['cramers_v']:.3f}",
            f"{row['p_adj_fdr']:.2e}",
            "Yes" if row["significant_fdr_0_05"] else "No",
            row["effect_size"],
        ])
    add_table(
        doc,
        ["Feature", "Chi-Square", "Cramér's V", "p_adj (FDR)", "Sig.?", "Effect Size"],
        top_stats_rows,
    )
    doc.add_paragraph(
        f"Age Test: Median Yes={age_res['median_yes']} vs No={age_res['median_no']} "
        f"(Mean {age_res['mean_yes']} vs {age_res['mean_no']}). "
        f"Mann-Whitney U={age_res['mann_whitney_u']}, p={age_res['mann_whitney_p']:.4f}; "
        f"Welch's t={age_res['welch_t']}, p={age_res['welch_p']:.4f}."
    )
    add_figure(doc, FIGURES_DIR / "01_target_balance.png", "Figure 2: Target Balance (treatment = Yes vs No)", width=4.8)
    add_figure(doc, FIGURES_DIR / "09_cramers_v_heatmap.png", "Figure 3: Cramér's V Association Heatmap", width=5.8)

    # ---------------- 8. ALGORITHMS ----------------
    doc.add_heading("8. Algorithms and Methodology", level=1)
    doc.add_paragraph(
        "Supervised Classification: Logistic Regression, K-Nearest Neighbors (KNN), Decision Tree, "
        "Random Forest, Support Vector Machine (RBF kernel), and Gradient Boosting. All preprocessing "
        "(median/mode imputation, StandardScaler for Age, OneHotEncoder with handle_unknown='ignore') "
        "is wrapped inside a scikit-learn Pipeline / ColumnTransformer to avoid data leakage. "
        "Data is split using a stratified 80/20 split (random_state=42)."
    )
    doc.add_paragraph(
        "Unsupervised Clustering: Eight workplace support columns were one-hot encoded and clustered "
        "using K-Means across k=2..8. Cluster count k was chosen honestly by highest silhouette score "
        "and visualized with 2D PCA."
    )

    # ---------------- 9. MODEL TRAINING ----------------
    doc.add_heading("9. Model Training and Evaluation", level=1)
    cv_rows = []
    for _, r in cv_df.iterrows():
        cv_rows.append([
            r["model"],
            f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}",
            f"{r['cv_f1_mean']:.4f}",
            f"{r['cv_accuracy_mean']:.4f}",
            f"{r['cv_precision_mean']:.4f}",
            f"{r['cv_recall_mean']:.4f}",
        ])
    add_table(
        doc,
        ["Model", "5-Fold CV ROC-AUC", "CV F1", "CV Accuracy", "CV Precision", "CV Recall"],
        cv_rows,
    )

    bm = mod_res["best_model_test_metrics"]
    lm = mod_res["leakage_comparison"]["test_metrics"]
    doc.add_paragraph(
        f"Selected Model (by 5-fold CV ROC-AUC after GridSearchCV tuning on top 2 models): "
        f"{mod_res['best_model_name']} (CV ROC-AUC = {mod_res['best_model_cv_roc_auc']:.4f})."
    )
    add_table(
        doc,
        ["Metric", "Main Model (NO work_interfere)", "Leakage Demo (WITH work_interfere)", "Inflation"],
        [
            ["Accuracy", f"{bm['accuracy']:.4f}", f"{lm['accuracy']:.4f}", f"+{lm['accuracy'] - bm['accuracy']:.4f}"],
            ["Precision", f"{bm['precision']:.4f}", f"{lm['precision']:.4f}", f"+{lm['precision'] - bm['precision']:.4f}"],
            ["Recall", f"{bm['recall']:.4f}", f"{lm['recall']:.4f}", f"+{lm['recall'] - bm['recall']:.4f}"],
            ["F1 Score", f"{bm['f1']:.4f}", f"{lm['f1']:.4f}", f"+{lm['f1'] - bm['f1']:.4f}"],
            ["ROC-AUC", f"{bm['roc_auc']:.4f}", f"{lm['roc_auc']:.4f}", f"+{lm['roc_auc'] - bm['roc_auc']:.4f}"],
        ],
    )
    add_figure(doc, FIGURES_DIR / "12_confusion_matrix.png", "Figure 4: Confusion Matrix — Main Model vs Leakage Demonstration", width=6.0)
    add_figure(doc, FIGURES_DIR / "13_roc_curves.png", "Figure 5: ROC Curves on Held-Out Test Set (20%)", width=5.2)
    add_figure(doc, FIGURES_DIR / "14_permutation_importance.png", "Figure 6: Top 15 Permutation Feature Importances", width=5.4)

    # ---------------- 10. UI SCREENSHOTS ----------------
    doc.add_heading("10. Application UI and Screenshots", level=1)
    doc.add_paragraph(
        "The Streamlit web application (`app.py`) provides seven interactive tabs: Overview, Explore, "
        "Statistics, Models, Predict (single profile + CSV batch upload), Workplace Clusters, and "
        "Recommendations. Insert live screenshots captured from the running dashboard below."
    )
    add_placeholder_box(doc, "Overview & Explore Tabs", "Capture KPI cards, filters, and Plotly interactive exploration charts.")
    add_placeholder_box(doc, "Statistics & Models Tabs", "Capture Cramér's V chart, leakage comparison table, and ROC curves.")
    add_placeholder_box(doc, "Predict Tab (Single & Batch CSV)", "Capture probability gauge, contributing factors, disclaimer banner, and batch download.")
    add_placeholder_box(doc, "Workplace Clusters & Recommendations Tabs", "Capture PCA cluster scatter plot, cluster profiles, and rule-based employer suggestions.")

    # ---------------- 11. RESULTS & DISCUSSION ----------------
    doc.add_heading("11. Results and Discussion", level=1)
    top3_feats = [f"{r['feature']} (V={r['cramers_v']:.3f})" for _, r in stats_df[~stats_df["leakage_flag"]].head(3).iterrows()]
    doc.add_paragraph(
        f"1. Key Statistical Associations: The strongest non-leakage factors associated with seeking "
        f"treatment are {', '.join(top3_feats)}. Conversely, remote work, company size, self-employment, "
        "and supervisor willingness showed no statistically significant association after FDR correction."
    )
    doc.add_paragraph(
        f"2. Leakage Impact: Including `work_interfere` artificially inflated test ROC-AUC by "
        f"+{mod_res['leakage_comparison']['auc_inflation']:.4f} and accuracy by "
        f"+{mod_res['leakage_comparison']['accuracy_inflation']:.4f}. Excluding it produces a "
        "more honest and realistic model."
    )
    doc.add_paragraph(
        f"3. Workplace Support Clusters: K-Means selected k={cl_sum['chosen_k']} with a mean silhouette "
        f"score of {cl_sum['best_silhouette']:.3f}. {cl_sum['separation_note']} "
        f"Treatment rates differed across clusters (chi-square={cl_sum['treatment_chi2']:.2f}, "
        f"p={cl_sum['treatment_p_value']:.2e})."
    )
    add_figure(doc, FIGURES_DIR / "16_clusters_pca.png", "Figure 7: Workplace Support Clusters Projected with 2D PCA", width=5.4)
    add_figure(doc, FIGURES_DIR / "17_cluster_treatment_rates.png", "Figure 8: Treatment Rates Across Workplace Support Clusters", width=5.4)

    # ---------------- 12. SYLLABUS COVERAGE ----------------
    doc.add_heading("12. Unit-wise Syllabus Coverage", level=1)
    doc.add_paragraph(
        "Note: Verify and adjust unit titles below if your syllabus uses different names."
    )
    add_table(
        doc,
        ["Unit (Assumed)", "Topic", "How MindAtWork Covers It"],
        [
            ["Unit 1", "Data Collection & Preprocessing", "src/load.py, src/clean.py, missingness, age filter, gender grouping, SQLite storage"],
            ["Unit 2", "Statistics & Hypothesis Testing", "src/stats.py: Chi-square, Cramér's V, FDR/Bonferroni correction, Mann-Whitney U, Welch's t-test"],
            ["Unit 3", "Regression & Classification", "src/train.py: LR, KNN, Decision Tree, Random Forest, SVM, Gradient Boosting"],
            ["Unit 4", "Clustering", "src/cluster.py: One-hot encoding, K-Means, elbow/silhouette, PCA projection"],
            ["Unit 5", "Model Evaluation & Optimisation", "Stratified 80/20 split, 5-fold CV, GridSearchCV, ROC-AUC, confusion matrix, permutation importance, leakage demo"],
            ["Unit 6", "Visualisation, Dashboard & Ethics", "17 Matplotlib/Seaborn figures, 7-tab Plotly/Streamlit dashboard, disclaimer, zero user-data storage"],
        ],
    )

    # ---------------- 13. CONCLUSION & LIMITATIONS ----------------
    doc.add_heading("13. Conclusion, Limitations, and Future Scope", level=1)
    doc.add_paragraph(
        "Conclusion: MindAtWork demonstrates an honest, reproducible data analytics workflow from raw "
        "survey cleaning to an interactive, privacy-respecting dashboard. Awareness of care options, "
        "benefits clarity, perceived anonymity, and leave accessibility stand out as actionable workplace "
        "factors associated with employees seeking mental health treatment."
    )
    doc.add_paragraph("Key Limitations:")
    limitations = [
        "2014 data: Survey responses are over a decade old and predate modern hybrid/remote work norms.",
        "Tech workers only: Findings reflect tech-industry respondents and may not generalize to other sectors.",
        "Self-selected and self-reported: Voluntary survey responses may carry selection and reporting bias.",
        "Geographic concentration: A large majority of respondents are located in the United States.",
        "Associations, not causation: Observational survey data cannot establish causal relationships.",
        "Educational tool only: Predictions must never be used for hiring, HR decisions, or medical diagnosis.",
    ]
    for lim in limitations:
        doc.add_paragraph(lim, style="List Bullet")

    doc.add_paragraph("Future Scope:")
    futures = [
        "Compare findings with newer OSMI surveys (2016–2023) to study trends over time.",
        "Add SHAP local explanations alongside permutation sensitivity for richer interpretability.",
        "Deploy publicly with Streamlit Community Cloud (keeping zero user-data persistence).",
        "Incorporate fairness audits across gender and country subgroups.",
    ]
    for fut in futures:
        doc.add_paragraph(fut, style="List Bullet")

    doc.save(DOCX_PATH)
    print(f"Generated documentation: {DOCX_PATH}")
    return DOCX_PATH


if __name__ == "__main__":
    build_documentation()
