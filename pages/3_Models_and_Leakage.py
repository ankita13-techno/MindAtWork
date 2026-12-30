"""Page 3: Machine learning model comparison, tuning, ROC curves, and leakage demo."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui_helpers import OUTPUTS_DIR, PRIMARY_COLOR, SECONDARY_COLOR, load_json, setup_page, show_figure

PAGE_FIGURES_DIR = Path(__file__).resolve().parent.parent / "outputs" / "figures"

setup_page("ML Models & Leakage", "🤖")

model_results = load_json(str(OUTPUTS_DIR / "model_results.json"))
cv_df = pd.read_csv(OUTPUTS_DIR / "cv_comparison.csv")
best_name = model_results["best_model_name"]
best_m = model_results["best_model_test_metrics"]
leak_m = model_results["leakage_comparison"]["test_metrics"]

st.title("ML Models & Target Leakage Demonstration")
st.caption(
    f"Stratified 80/20 split ({model_results['train_size']} train / {model_results['test_size']} test). "
    "All imputation, scaling, and encoding happen inside an sklearn Pipeline. "
    "Winning model chosen strictly by 5-fold CV ROC-AUC (no test-set peeking)."
)

mc1, mc2, mc3, mc4, mc5 = st.columns(5)
mc1.metric("Chosen Model (CV)", best_name)
mc2.metric("CV ROC-AUC", f"{model_results['best_model_cv_roc_auc']:.4f}")
mc3.metric("Test ROC-AUC", f"{best_m['roc_auc']:.4f}")
mc4.metric("Test F1", f"{best_m['f1']:.4f}")
mc5.metric("Test Accuracy", f"{best_m['accuracy']:.4f}")

cv_melt = cv_df.melt(
    id_vars=["model"],
    value_vars=["cv_roc_auc_mean", "cv_f1_mean", "cv_accuracy_mean"],
    var_name="Metric",
    value_name="Score",
)
cv_melt["Metric"] = cv_melt["Metric"].map({
    "cv_roc_auc_mean": "ROC-AUC",
    "cv_f1_mean": "F1",
    "cv_accuracy_mean": "Accuracy",
})
fig_cv_mod = px.bar(
    cv_melt, x="model", y="Score", color="Metric", barmode="group",
    color_discrete_sequence=[PRIMARY_COLOR, SECONDARY_COLOR, "#64748B"],
    title="5-Fold Cross-Validation Scores (Main Models, Excluding work_interfere)",
)
fig_cv_mod.update_yaxes(range=[0.45, 0.90])
fig_cv_mod.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
st.plotly_chart(fig_cv_mod, width="stretch")

st.dataframe(cv_df, hide_index=True, width="stretch")

st.subheader("Leakage Demonstration: WITH vs WITHOUT `work_interfere`")
leak_comp = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    f"{best_name} (Main — NO work_interfere)": [
        best_m["accuracy"], best_m["precision"], best_m["recall"], best_m["f1"], best_m["roc_auc"]
    ],
    f"{best_name} (Leakage — WITH work_interfere)": [
        leak_m["accuracy"], leak_m["precision"], leak_m["recall"], leak_m["f1"], leak_m["roc_auc"]
    ],
})
leak_comp["Inflation from Leakage"] = (leak_comp.iloc[:, 2] - leak_comp.iloc[:, 1]).round(4)
st.dataframe(leak_comp, hide_index=True, width="stretch")

cm_col, roc_col = st.columns(2)
with cm_col:
    show_figure(PAGE_FIGURES_DIR / "12_confusion_matrix.png", caption="Main model vs leakage demo confusion matrices")
with roc_col:
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random chance (0.500)",
        line=dict(dash="dash", color="gray", width=1.2),
    ))
    for name, data in model_results["roc_curve_data"].items():
        dash = "dash" if "Leakage" in name else ("solid" if "Main" in name else "dot")
        width = 3 if ("Main" in name or "Leakage" in name) else 1.6
        fig_roc.add_trace(go.Scatter(
            x=data["fpr"], y=data["tpr"], mode="lines",
            name=f"{name} ({data['auc']:.3f})",
            line=dict(dash=dash, width=width),
        ))
    fig_roc.update_layout(
        title="ROC Curves on Held-Out Test Set (20%)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=420,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_roc, width="stretch")

st.subheader("Permutation Feature Importance (Held-Out Test Set)")
show_figure(PAGE_FIGURES_DIR / "14_permutation_importance.png")

with st.expander("GridSearchCV Tuning Details (Top 2 Models, Training Data Only)"):
    st.json(model_results["top2_tuned"])
