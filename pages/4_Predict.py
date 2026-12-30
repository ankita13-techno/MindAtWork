"""Page 4: Interactive single-profile and batch CSV prediction tool."""

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui_helpers import (
    ACCENT_COLOR,
    DISCLAIMER,
    FRIENDLY_LABELS,
    MODELS_DIR,
    PRIMARY_COLOR,
    build_baseline_row,
    compute_local_factors,
    load_clean_df,
    load_model_artifact,
    setup_page,
)

setup_page("Predict", "🔮")

clean_df = load_clean_df()
model_artifact = load_model_artifact(str(MODELS_DIR / "best_model.joblib"))
feature_cols = model_artifact["feature_cols"]
baseline_row = build_baseline_row(clean_df, model_artifact["categorical_cols"])

st.title("Interactive Prediction (Single & Batch CSV)")
st.markdown(f"<div class='disclaimer-box'>{DISCLAIMER}</div>", unsafe_allow_html=True)
st.caption(
    f"Uses the winning **{model_artifact['model_name']}** pipeline trained WITHOUT `work_interfere`. "
    "Nothing you enter or upload is logged or saved."
)

pred_mode = st.radio("Prediction mode:", ["Single Profile Form", "Batch CSV Upload"], horizontal=True)

if pred_mode == "Single Profile Form":
    with st.form("single_prediction_form"):
        st.markdown("Enter workplace and survey attributes:")
        user_input: dict = {}
        cols = st.columns(3)
        user_input["Age"] = cols[0].number_input(
            FRIENDLY_LABELS["Age"], min_value=18, max_value=72, value=int(baseline_row["Age"]), step=1
        )
        for i, col in enumerate(model_artifact["categorical_cols"], start=1):
            options = model_artifact["feature_options"][col]
            default_val = baseline_row[col]
            default_idx = options.index(default_val) if default_val in options else 0
            user_input[col] = cols[i % 3].selectbox(
                FRIENDLY_LABELS.get(col, col), options=options, index=default_idx, key=f"pred_{col}"
            )
        submitted = st.form_submit_button("Estimate Likelihood", type="primary")

    if submitted:
        input_df = pd.DataFrame([user_input])[feature_cols]
        prob_yes = float(model_artifact["pipeline"].predict_proba(input_df)[0, 1])
        pred_label = "More likely to have sought treatment" if prob_yes >= 0.5 else "Less likely to have sought treatment"

        r1, r2 = st.columns([1, 1.3])
        with r1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_yes * 100,
                number={"suffix": "%"},
                title={"text": "Estimated Probability (Treatment = Yes)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": PRIMARY_COLOR},
                    "steps": [
                        {"range": [0, 40], "color": "#DCEEF8"},
                        {"range": [40, 60], "color": "#F3F4F6"},
                        {"range": [60, 100], "color": "#BBD9EC"},
                    ],
                    "threshold": {"line": {"color": ACCENT_COLOR, "width": 3}, "value": 50},
                },
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig_gauge, width="stretch")

        with r2:
            st.markdown(f"### {pred_label}")
            st.markdown(f"Model probability: **{prob_yes * 100:.1f}%** (threshold = 50%).")
            st.markdown("**Main factors shifting this estimate vs. typical profile:**")
            factors = compute_local_factors(
                model_artifact["pipeline"], user_input, baseline_row, feature_cols, top_n=5
            )
            if factors:
                for col, val, delta in factors:
                    direction = "raises" if delta > 0 else "lowers"
                    sign = "+" if delta > 0 else ""
                    st.markdown(f"- **{col} = '{val}'** {direction} estimate by **{sign}{delta:.1f} pts**")
            else:
                st.write("Matches the typical baseline profile closely.")
            st.markdown(f"<div class='disclaimer-box'>{DISCLAIMER}</div>", unsafe_allow_html=True)

else:
    st.markdown(
        "Upload a CSV with the model's feature columns. Missing values inside valid columns "
        "are imputed automatically by the sklearn Pipeline."
    )
    template_df = clean_df[feature_cols].head(5)
    st.download_button(
        "Download Sample Template CSV (5 rows)",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="mindatwork_sample_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV for batch predictions", type=["csv"])
    if uploaded is not None:
        try:
            batch_raw = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            st.stop()

        missing_cols = [c for c in feature_cols if c not in batch_raw.columns]
        extra_cols = [c for c in batch_raw.columns if c not in feature_cols]

        if missing_cols:
            st.error(
                "Uploaded CSV is missing required column(s): "
                + ", ".join(f"`{c}`" for c in missing_cols)
            )
        else:
            if extra_cols:
                st.warning(
                    "Ignoring extra column(s): " + ", ".join(f"`{c}`" for c in extra_cols)
                )
            batch_X = batch_raw[feature_cols].copy()
            batch_X["Age"] = pd.to_numeric(batch_X["Age"], errors="coerce")
            bad_ages = batch_X["Age"].notna() & ((batch_X["Age"] < 18) | (batch_X["Age"] > 72))
            if bad_ages.any():
                st.warning(
                    f"{int(bad_ages.sum())} row(s) had Age outside 18–72 and were imputed to the training median."
                )
                batch_X.loc[bad_ages, "Age"] = np.nan

            missing_cells = int(batch_X.isna().sum().sum())
            if missing_cells > 0:
                st.info(f"Imputed {missing_cells} missing cell(s) inside the sklearn Pipeline.")

            probs = model_artifact["pipeline"].predict_proba(batch_X)[:, 1]
            preds = np.where(probs >= 0.5, "Yes", "No")

            out_df = batch_raw.copy()
            out_df["predicted_treatment"] = preds
            out_df["probability_yes"] = np.round(probs, 4)
            out_df["disclaimer"] = DISCLAIMER

            bm1, bm2, bm3 = st.columns(3)
            bm1.metric("Rows Scored", f"{len(out_df):,}")
            bm2.metric("Predicted 'Yes'", f"{int((preds == 'Yes').sum())} ({(preds == 'Yes').mean()*100:.1f}%)")
            bm3.metric("Mean Probability", f"{probs.mean()*100:.1f}%")

            st.markdown(f"<div class='disclaimer-box'>{DISCLAIMER}</div>", unsafe_allow_html=True)
            st.dataframe(out_df.head(50), width="stretch")

            buf = io.StringIO()
            out_df.to_csv(buf, index=False)
            st.download_button(
                "Download Predictions Report (CSV)",
                data=buf.getvalue().encode("utf-8"),
                file_name="mindatwork_batch_predictions.csv",
                mime="text/csv",
                type="primary",
            )
