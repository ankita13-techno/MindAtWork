"""Model training, tuning, evaluation, and leakage demonstration for MindAtWork.

Key rules enforced:
- Target: `treatment` (Yes = 1, No = 0).
- Main model EXCLUDES `work_interfere` because it asks about work
  interference from a mental health condition and leaks treatment status.
- Stratified 80/20 train/test split (random_state=42).
- All imputation, scaling, and one-hot encoding happen INSIDE an sklearn
  Pipeline / ColumnTransformer (prevents data leakage).
- Compare 6 models using 5-fold Stratified CV on training data only.
- Tune the top 2 models with GridSearchCV on training data only.
- Choose the winning model by CV ROC-AUC (NOT test score).
- Report honest test-set metrics, confusion matrix, ROC curves, and
  permutation importance (grouped by original feature).
- Show one extra leakage comparison WITH `work_interfere`.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.load import PROJECT_ROOT, load_clean_data

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_RESULTS_PATH = OUTPUTS_DIR / "model_results.json"
CV_CSV_PATH = OUTPUTS_DIR / "cv_comparison.csv"
IMPORTANCE_CSV_PATH = OUTPUTS_DIR / "feature_importance.csv"

RANDOM_STATE = 42
TARGET_COL = "treatment"
LEAKAGE_COL = "work_interfere"


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with imputation, scaling, and encoding."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols),
    ])


def get_base_models() -> dict:
    """Return the 6 classifiers to compare."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=11),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "SVM": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def get_param_grid(model_name: str) -> dict:
    """Small, sensible hyperparameter grids for GridSearchCV (on training data only)."""
    grids = {
        "Logistic Regression": {
            "model__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
            "model__penalty": ["l2"],
        },
        "KNN": {
            "model__n_neighbors": [5, 9, 13, 17, 21],
            "model__weights": ["uniform", "distance"],
        },
        "Decision Tree": {
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__min_samples_leaf": [5, 10, 20],
        },
        "Random Forest": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [5, 8, 12, None],
            "model__min_samples_leaf": [2, 5, 10],
        },
        "SVM": {
            "model__C": [0.1, 0.5, 1.0, 2.0],
            "model__gamma": ["scale", 0.05, 0.1],
        },
        "Gradient Boosting": {
            "model__n_estimators": [50, 100, 150],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
        },
    }
    return grids.get(model_name, {})


def evaluate_on_test(pipeline: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
    """Compute honest classification metrics on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "y_prob": y_prob,
        "y_pred": y_pred,
    }


def save_model_plots(
    cv_df: pd.DataFrame,
    best_name: str,
    best_test: dict,
    leak_test: dict,
    y_test: np.ndarray,
    roc_entries: dict,
    imp_df: pd.DataFrame,
) -> None:
    """Save figures 11–14 to outputs/figures/."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 120
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 11. CV Model comparison bar chart
    p11 = FIGURES_DIR / "11_model_comparison.png"
    plot_df = cv_df.sort_values("cv_roc_auc_mean", ascending=True)
    y_pos = np.arange(len(plot_df))
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    h = 0.36
    ax.barh(y_pos + h / 2, plot_df["cv_roc_auc_mean"], h, xerr=plot_df["cv_roc_auc_std"],
            label="5-Fold CV ROC-AUC", color="#2E6F95", capsize=3)
    ax.barh(y_pos - h / 2, plot_df["cv_f1_mean"], h, xerr=plot_df["cv_f1_std"],
            label="5-Fold CV F1", color="#7FA99B", capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"])
    ax.set_xlim(0.5, 0.90)
    ax.set_xlabel("Score (higher is better)")
    ax.set_title("5-Fold Cross-Validation Comparison (Excluding work_interfere)", pad=12)
    ax.legend(loc="lower right")
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p11, bbox_inches="tight")
    plt.close(fig)

    # 12. Confusion Matrix (Winning model vs Leakage comparison)
    p12 = FIGURES_DIR / "12_confusion_matrix.png"
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    labels = ["No (0)", "Yes (1)"]

    cm_main = np.array(best_test["confusion_matrix"])
    sns.heatmap(cm_main, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=axes[0], annot_kws={"size": 13})
    axes[0].set_title(
        f"Main Model: {best_name}\n(No work_interfere | Test AUC={best_test['roc_auc']:.3f})",
        fontsize=11, fontweight="bold",
    )
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    cm_leak = np.array(leak_test["confusion_matrix"])
    sns.heatmap(cm_leak, annot=True, fmt="d", cmap="Oranges", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=axes[1], annot_kws={"size": 13})
    axes[1].set_title(
        f"Leakage Demo: {best_name}\n(WITH work_interfere | Test AUC={leak_test['roc_auc']:.3f})",
        fontsize=11, fontweight="bold",
    )
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    fig.savefig(p12, bbox_inches="tight")
    plt.close(fig)

    # 13. ROC Curves on test set
    p13 = FIGURES_DIR / "13_roc_curves.png"
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, label="Random chance (AUC = 0.500)")
    for name, (probs, auc_val, style) in roc_entries.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        lw = 2.4 if "Tuned" in name or "Leakage" in name else 1.5
        ax.plot(fpr, tpr, linestyle=style, linewidth=lw, label=f"{name} (AUC = {auc_val:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Held-Out Test Set (20%)", pad=12)
    ax.legend(loc="lower right", fontsize=8.8)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p13, bbox_inches="tight")
    plt.close(fig)

    # 14. Permutation importance (original features)
    p14 = FIGURES_DIR / "14_permutation_importance.png"
    top_imp = imp_df.head(15).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    colors = ["#2E6F95" if v > 0 else "#9DB4C0" for v in top_imp["importance_mean"]]
    ax.barh(top_imp["feature"], top_imp["importance_mean"],
            xerr=top_imp["importance_std"], color=colors, capsize=3)
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_xlabel("Mean Decrease in Test ROC-AUC When Feature Is Shuffled")
    ax.set_title(f"Top 15 Permutation Feature Importances ({best_name})", pad=12)
    sns.despine(ax=ax)
    plt.tight_layout()
    fig.savefig(p14, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate() -> dict:
    """Run the full training, tuning, evaluation, and leakage comparison pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_clean_data()
    y = (df[TARGET_COL] == "Yes").astype(int).to_numpy()

    # Main feature set EXCLUDES target and leakage column work_interfere
    feature_cols = [c for c in df.columns if c not in (TARGET_COL, LEAKAGE_COL)]
    numeric_cols = ["Age"]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    # Same train/test split indices used for both main model and leakage demo
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    X_train = df.iloc[train_idx][feature_cols].copy()
    X_test = df.iloc[test_idx][feature_cols].copy()
    y_train, y_test = y[train_idx], y[test_idx]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    print("=" * 72)
    print("STEP 1: 5-FOLD CROSS-VALIDATION (MAIN MODELS, NO work_interfere)")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)} | Features: {len(feature_cols)}")
    print("=" * 72)

    cv_rows = []
    fitted_baselines = {}
    for name, clf in get_base_models().items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", clf),
        ])
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        row = {
            "model": name,
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_precision_mean": round(float(scores["test_precision"].mean()), 4),
            "cv_recall_mean": round(float(scores["test_recall"].mean()), 4),
            "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
            "cv_f1_std": round(float(scores["test_f1"].std()), 4),
            "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
        }
        cv_rows.append(row)
        pipe.fit(X_train, y_train)
        fitted_baselines[name] = pipe
        print(
            f"{name:<21} AUC={row['cv_roc_auc_mean']:.4f}±{row['cv_roc_auc_std']:.4f} | "
            f"F1={row['cv_f1_mean']:.4f} | Acc={row['cv_accuracy_mean']:.4f}"
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    cv_df.to_csv(CV_CSV_PATH, index=False)

    # Select top 2 models by CV ROC-AUC and tune with GridSearchCV on training data only
    top2_names = cv_df["model"].head(2).tolist()
    print("\n" + "=" * 72)
    print(f"STEP 2: GRIDSEARCHCV TUNING OF TOP 2 MODELS: {top2_names}")
    print("=" * 72)

    tuned_results = {}
    base_models = get_base_models()
    for name in top2_names:
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", base_models[name]),
        ])
        gs = GridSearchCV(
            pipe,
            param_grid=get_param_grid(name),
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        tuned_results[name] = {
            "estimator": gs.best_estimator_,
            "best_cv_roc_auc": round(float(gs.best_score_), 4),
            "best_params": gs.best_params_,
        }
        print(f"  {name}: best CV ROC-AUC = {gs.best_score_:.4f} | params = {gs.best_params_}")

    # Choose final winner by CV ROC-AUC ONLY (never peek at test set!)
    best_name = max(tuned_results, key=lambda n: tuned_results[n]["best_cv_roc_auc"])
    best_pipeline = tuned_results[best_name]["estimator"]
    best_cv_auc = tuned_results[best_name]["best_cv_roc_auc"]
    best_params = tuned_results[best_name]["best_params"]

    # Honest evaluation on held-out test set
    best_test = evaluate_on_test(best_pipeline, X_test, y_test)
    print("\n" + "=" * 72)
    print(f"STEP 3: HONEST TEST-SET EVALUATION (CHOSEN BY CV: {best_name})")
    print("=" * 72)
    print(f"  CV ROC-AUC (train) : {best_cv_auc:.4f}")
    print(f"  Test Accuracy      : {best_test['accuracy']:.4f}")
    print(f"  Test Precision     : {best_test['precision']:.4f}")
    print(f"  Test Recall        : {best_test['recall']:.4f}")
    print(f"  Test F1            : {best_test['f1']:.4f}")
    print(f"  Test ROC-AUC       : {best_test['roc_auc']:.4f}")
    print(f"  Confusion Matrix   : {best_test['confusion_matrix']}")

    # Evaluate all baselines on test for ROC curve overlay
    roc_entries = {}
    baseline_test_scores = {}
    for name, pipe in fitted_baselines.items():
        ev = evaluate_on_test(pipe, X_test, y_test)
        baseline_test_scores[name] = {
            "accuracy": ev["accuracy"],
            "precision": ev["precision"],
            "recall": ev["recall"],
            "f1": ev["f1"],
            "roc_auc": ev["roc_auc"],
        }
        if name != best_name:
            roc_entries[name] = (ev["y_prob"], ev["roc_auc"], ":")
    roc_entries[f"{best_name} (Tuned, Main)"] = (best_test["y_prob"], best_test["roc_auc"], "-")

    # Step 4: Extra leakage comparison WITH work_interfere
    print("\n" + "=" * 72)
    print("STEP 4: LEAKAGE COMPARISON (SAME MODEL WITH work_interfere)")
    print("=" * 72)
    leak_features = feature_cols + [LEAKAGE_COL]
    leak_cats = categorical_cols + [LEAKAGE_COL]
    X_train_leak = df.iloc[train_idx][leak_features].copy()
    X_test_leak = df.iloc[test_idx][leak_features].copy()

    leak_pipe = Pipeline([
        ("preprocessor", build_preprocessor(numeric_cols, leak_cats)),
        ("model", base_models[best_name]),
    ])
    # Reuse best model hyperparameters for a fair apples-to-apples comparison
    leak_pipe.set_params(**best_params)
    leak_cv_scores = cross_validate(leak_pipe, X_train_leak, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    leak_pipe.fit(X_train_leak, y_train)
    leak_test = evaluate_on_test(leak_pipe, X_test_leak, y_test)
    roc_entries[f"{best_name} (WITH work_interfere - Leakage)"] = (
        leak_test["y_prob"], leak_test["roc_auc"], "--"
    )
    print(f"  WITH work_interfere -> CV ROC-AUC={leak_cv_scores['test_roc_auc'].mean():.4f}, "
          f"Test AUC={leak_test['roc_auc']:.4f}, Test Acc={leak_test['accuracy']:.4f}, "
          f"Test F1={leak_test['f1']:.4f}")
    print(f"  Delta Test ROC-AUC caused by leakage: +{leak_test['roc_auc'] - best_test['roc_auc']:.4f}")

    # Step 5: Permutation importance on the held-out test set (original feature columns)
    perm = permutation_importance(
        best_pipeline, X_test, y_test,
        scoring="roc_auc", n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1,
    )
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    imp_df.to_csv(IMPORTANCE_CSV_PATH, index=False)

    print("\nTop 8 features by permutation importance (test ROC-AUC drop):")
    for _, row in imp_df.head(8).iterrows():
        print(f"  - {row['feature']:<28} {row['importance_mean']:+.4f} (±{row['importance_std']:.4f})")

    # Save figures
    save_model_plots(cv_df, best_name, best_test, leak_test, y_test, roc_entries, imp_df)

    # Save winning pipeline artifact (model + metadata) via joblib
    feature_options = {
        col: sorted(df[col].dropna().unique().tolist())
        for col in categorical_cols
    }
    artifact = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_options": feature_options,
        "age_min": int(df["Age"].min()),
        "age_max": int(df["Age"].max()),
        "age_median": int(df["Age"].median()),
        "target_col": TARGET_COL,
        "excluded_leakage_col": LEAKAGE_COL,
    }
    joblib.dump(artifact, BEST_MODEL_PATH)

    # Save JSON summary (exclude numpy arrays)
    summary = {
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "n_features_main": int(len(feature_cols)),
        "feature_cols": feature_cols,
        "excluded_leakage_col": LEAKAGE_COL,
        "cv_comparison": cv_rows,
        "top2_tuned": {
            n: {
                "best_cv_roc_auc": tuned_results[n]["best_cv_roc_auc"],
                "best_params": {k: (str(v) if v is None else v) for k, v in tuned_results[n]["best_params"].items()},
            }
            for n in top2_names
        },
        "best_model_name": best_name,
        "best_model_cv_roc_auc": best_cv_auc,
        "best_model_test_metrics": {
            k: v for k, v in best_test.items() if k not in ("y_prob", "y_pred")
        },
        "baseline_test_scores": baseline_test_scores,
        "leakage_comparison": {
            "model_name": best_name,
            "cv_roc_auc_mean": round(float(leak_cv_scores["test_roc_auc"].mean()), 4),
            "cv_f1_mean": round(float(leak_cv_scores["test_f1"].mean()), 4),
            "test_metrics": {
                k: v for k, v in leak_test.items() if k not in ("y_prob", "y_pred")
            },
            "auc_inflation": round(float(leak_test["roc_auc"] - best_test["roc_auc"]), 4),
            "accuracy_inflation": round(float(leak_test["accuracy"] - best_test["accuracy"]), 4),
        },
        "top_features_permutation": [
            {
                "feature": r["feature"],
                "importance_mean": round(float(r["importance_mean"]), 4),
                "importance_std": round(float(r["importance_std"]), 4),
            }
            for _, r in imp_df.head(10).iterrows()
        ],
        "roc_curve_data": {
            name: {
                "auc": round(float(auc_val), 4),
                "fpr": [round(float(x), 4) for x in roc_curve(y_test, probs)[0]],
                "tpr": [round(float(x), 4) for x in roc_curve(y_test, probs)[1]],
            }
            for name, (probs, auc_val, _) in roc_entries.items()
        },
    }
    with open(MODEL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved model:   {BEST_MODEL_PATH}")
    print(f"Saved summary: {MODEL_RESULTS_PATH}")
    print(f"Saved figures: 11_model_comparison.png .. 14_permutation_importance.png")
    return summary


if __name__ == "__main__":
    train_and_evaluate()
