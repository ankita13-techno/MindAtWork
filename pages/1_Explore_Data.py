"""Page 1: Interactive exploration of the 2014 OSMI Mental Health in Tech Survey."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui_helpers import (
    COMPANY_SIZE_ORDER,
    FRIENDLY_LABELS,
    LEAVE_ORDER,
    PRIMARY_COLOR,
    load_clean_df,
    setup_page,
)

setup_page("Explore Data", "📊")
clean_df = load_clean_df()

st.title("Explore Data (2014 Primary Survey)")
st.caption("Filter the cleaned 2014 OSMI dataset and inspect treatment patterns interactively.")

with st.expander("Interactive Filters", expanded=True):
    fc1, fc2, fc3 = st.columns(3)
    sel_gender = fc1.multiselect("Gender", sorted(clean_df["Gender"].unique()), default=sorted(clean_df["Gender"].unique()))
    sel_country = fc2.multiselect("Country", sorted(clean_df["Country"].unique()), default=sorted(clean_df["Country"].unique()))
    sel_remote = fc3.multiselect("Remote Work", sorted(clean_df["remote_work"].unique()), default=sorted(clean_df["remote_work"].unique()))

    fc4, fc5, fc6 = st.columns(3)
    sel_size = fc4.multiselect("Company Size", COMPANY_SIZE_ORDER, default=COMPANY_SIZE_ORDER)
    sel_fam = fc5.multiselect("Family History", sorted(clean_df["family_history"].unique()), default=sorted(clean_df["family_history"].unique()))
    age_range = fc6.slider("Age Range", int(clean_df["Age"].min()), int(clean_df["Age"].max()), (int(clean_df["Age"].min()), int(clean_df["Age"].max())))

filtered = clean_df[
    clean_df["Gender"].isin(sel_gender)
    & clean_df["Country"].isin(sel_country)
    & clean_df["remote_work"].isin(sel_remote)
    & clean_df["no_employees"].isin(sel_size)
    & clean_df["family_history"].isin(sel_fam)
    & clean_df["Age"].between(age_range[0], age_range[1])
]

if filtered.empty:
    st.warning("No rows match these filters. Try broadening your selection.")
    st.stop()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Filtered Rows", f"{len(filtered):,}")
m2.metric("Treatment Rate", f"{(filtered['treatment'] == 'Yes').mean() * 100:.1f}%")
m3.metric("Median Age", f"{filtered['Age'].median():.0f} yrs")
m4.metric("Benefits = Yes", f"{(filtered['benefits'] == 'Yes').mean() * 100:.1f}%")

ch1, ch2 = st.columns(2)
with ch1:
    fig_age = px.histogram(
        filtered, x="Age", color="treatment", barmode="overlay", nbins=22,
        color_discrete_map={"Yes": PRIMARY_COLOR, "No": "#9DB4C0"},
        title="Age Distribution by Treatment Status",
    )
    fig_age.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_age, width="stretch")

with ch2:
    cat_options = [c for c in clean_df.columns if c not in ("treatment", "Age")]
    chosen_col = st.selectbox(
        "Compare treatment rate across:",
        cat_options,
        index=cat_options.index("benefits"),
        format_func=lambda x: f"{FRIENDLY_LABELS.get(x, x)} ({x})",
    )
    grp = (
        filtered.groupby(chosen_col)["treatment"]
        .agg(count="size", yes_pct=lambda s: (s == "Yes").mean() * 100)
        .reset_index()
    )
    if chosen_col == "no_employees":
        grp[chosen_col] = pd.Categorical(grp[chosen_col], categories=COMPANY_SIZE_ORDER, ordered=True)
        grp = grp.sort_values(chosen_col)
    elif chosen_col == "leave":
        grp[chosen_col] = pd.Categorical(grp[chosen_col], categories=LEAVE_ORDER, ordered=True)
        grp = grp.sort_values(chosen_col)
    else:
        grp = grp.sort_values("yes_pct", ascending=False)

    fig_bar = px.bar(
        grp, x=chosen_col, y="yes_pct",
        text=grp.apply(lambda r: f"{r['yes_pct']:.1f}% (n={int(r['count'])})", axis=1),
        color_discrete_sequence=[PRIMARY_COLOR],
        labels={"yes_pct": "Sought Treatment (%)"},
        title=f"Treatment Rate by {chosen_col}",
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_yaxes(range=[0, 112])
    fig_bar.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_bar, width="stretch")

# Cross-tab Heatmap
st.subheader("Interaction Heatmap")
h_col1, h_col2 = st.columns(2)
hm_row = h_col1.selectbox("Rows:", ["benefits", "care_options", "anonymity", "family_history", "Gender"], index=0)
hm_col = h_col2.selectbox("Columns:", ["leave", "mental_health_consequence", "coworkers", "supervisor", "no_employees"], index=0)

heat_data = (
    filtered.assign(treat_num=(filtered["treatment"] == "Yes").astype(int) * 100)
    .pivot_table(index=hm_row, columns=hm_col, values="treat_num", aggfunc="mean")
)
if hm_col == "leave":
    ordered = [c for c in LEAVE_ORDER if c in heat_data.columns]
    heat_data = heat_data[ordered]
elif hm_col == "no_employees":
    ordered = [c for c in COMPANY_SIZE_ORDER if c in heat_data.columns]
    heat_data = heat_data[ordered]

if not heat_data.empty:
    fig_hm = px.imshow(
        heat_data, text_auto=".1f", color_continuous_scale="YlGnBu", aspect="auto",
        labels={"color": "Treatment %"},
        title=f"Treatment Rate (%): {hm_row} × {hm_col}",
    )
    fig_hm.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_hm, width="stretch")

with st.expander(f"View & download filtered rows ({len(filtered):,} records)"):
    st.dataframe(filtered.head(100), width="stretch")
    st.download_button(
        "Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="mindatwork_2014_filtered.csv",
        mime="text/csv",
    )
