"""Page 6: Multi-year trends across OSMI 2014–2020 surveys (4,374 clean rows)."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ui_helpers import (
    ACCENT_COLOR,
    FIGURES_DIR,
    OUTPUTS_DIR,
    PRIMARY_COLOR,
    SECONDARY_COLOR,
    load_json,
    load_multiyear_df,
    setup_page,
)

setup_page("Multi-Year Trends (2014–2020)", "📈")

multi_df = load_multiyear_df()
multi_sum = load_json(str(OUTPUTS_DIR / "multiyear_summary.json"))
by_year_df = pd.DataFrame(multi_sum["by_year"])

st.title("Multi-Year OSMI Survey Trends (2014–2020)")
st.markdown(
    f"Combines **{len(multi_sum['years'])} real OSMI Mental Health in Tech survey waves** "
    f"(`{multi_sum['total_rows']:,}` clean responses, ages 18–72) to see how mental health "
    "treatment, benefits awareness, and geographic composition shifted over time."
)

# KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Clean Rows", f"{multi_sum['total_rows']:,}")
k2.metric("Survey Waves", f"{len(multi_sum['years'])}", "2014, 2016–2020")
k3.metric("Overall Treatment %", f"{multi_sum['overall_treatment_rate_pct']:.1f}%")
k4.metric("Peak Benefits = Yes", f"{by_year_df['employed_benefits_yes_pct'].max():.1f}%",
          f"in {int(by_year_df.loc[by_year_df['employed_benefits_yes_pct'].idxmax(), 'year'])}")

st.info(
    "**Important context (composition shift):** Notice that sample sizes shrink in 2018–2020, "
    "and in **2020** the US share fell to **36.0%** (from 58–75% in earlier waves). "
    "Changes in raw percentages partly reflect *who* answered the survey each year, "
    "not necessarily real-world population shifts."
)

# Row 1: Treatment trend & Wave sizes
c1, c2 = st.columns(2)
with c1:
    fig_treat = go.Figure()
    fig_treat.add_trace(go.Scatter(
        x=by_year_df["year"].astype(str), y=by_year_df["treatment_rate_pct"],
        mode="lines+markers+text", name="Sought Treatment (%)",
        text=[f"{v:.1f}%" for v in by_year_df["treatment_rate_pct"]],
        textposition="top center", line=dict(color=PRIMARY_COLOR, width=3), marker=dict(size=8),
    ))
    fig_treat.add_trace(go.Scatter(
        x=by_year_df["year"].astype(str), y=by_year_df["family_history_yes_pct"],
        mode="lines+markers", name="Family History = Yes (%)",
        line=dict(color=ACCENT_COLOR, width=2, dash="dash"), marker=dict(size=7),
    ))
    fig_treat.update_yaxes(range=[20, 80])
    fig_treat.update_layout(title="Treatment & Family History Rates by Year", height=360,
                            yaxis_title="% of Respondents", xaxis_title="Survey Year",
                            margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_treat, width="stretch")

with c2:
    fig_n = px.bar(
        by_year_df.assign(year_str=by_year_df["year"].astype(str)),
        x="year_str", y="n_respondents", text="n_respondents",
        color_discrete_sequence=[SECONDARY_COLOR],
        labels={"year_str": "Survey Year", "n_respondents": "Clean Responses"},
        title="Clean Sample Size per Survey Wave",
    )
    fig_n.update_traces(textposition="outside")
    fig_n.update_yaxes(range=[0, by_year_df["n_respondents"].max() * 1.18])
    fig_n.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_n, width="stretch")

# Row 2: Employer support trends (non-self-employed only)
st.subheader("Employer Support & Awareness Trends (Employed Respondents Only)")
emp_metrics = st.multiselect(
    "Select metrics to plot:",
    options=[
        ("employed_benefits_yes_pct", "Benefits = Yes"),
        ("employed_benefits_dk_pct", "Benefits = Don't know"),
        ("employed_care_yes_pct", "Knows Care Options = Yes"),
        ("employed_anonymity_yes_pct", "Anonymity Protected = Yes"),
        ("employed_anonymity_dk_pct", "Anonymity = Don't know"),
        ("employed_wellness_yes_pct", "Wellness Program Discussed = Yes"),
        ("employed_supervisor_yes_pct", "Comfortable w/ Supervisor = Yes"),
    ],
    default=[
        ("employed_benefits_yes_pct", "Benefits = Yes"),
        ("employed_care_yes_pct", "Knows Care Options = Yes"),
        ("employed_benefits_dk_pct", "Benefits = Don't know"),
    ],
    format_func=lambda x: x[1],
)
if emp_metrics:
    fig_emp = go.Figure()
    for col, label in emp_metrics:
        fig_emp.add_trace(go.Scatter(
            x=by_year_df["year"].astype(str), y=by_year_df[col],
            mode="lines+markers", name=label, line=dict(width=2.5), marker=dict(size=7),
        ))
    fig_emp.update_yaxes(range=[0, 80], title="% of Employed Respondents")
    fig_emp.update_layout(title="Workplace Support Awareness Over Time (2014–2020)", height=380,
                          xaxis_title="Survey Year", margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_emp, width="stretch")

# Row 3: Interactive country & gender comparison across years
st.subheader("Explore Multi-Year Subgroups")
f1, f2, f3 = st.columns(3)
sel_years = f1.multiselect("Years", multi_sum["years"], default=multi_sum["years"])
sel_countries = f2.multiselect(
    "Countries", sorted(multi_df["Country_Grouped"].unique()),
    default=["United States", "United Kingdom", "Canada", "Germany", "India", "Other"],
)
sel_gender = f3.multiselect("Gender", sorted(multi_df["Gender"].unique()), default=sorted(multi_df["Gender"].unique()))

sub = multi_df[
    multi_df["year"].isin(sel_years)
    & multi_df["Country_Grouped"].isin(sel_countries)
    & multi_df["Gender"].isin(sel_gender)
]

if not sub.empty:
    grp_cy = (
        sub.groupby(["year", "Country_Grouped"])["treatment"]
        .agg(n="size", treat_pct=lambda s: (s == "Yes").mean() * 100)
        .reset_index()
    )
    fig_country = px.line(
        grp_cy[grp_cy["n"] >= 10].assign(year_str=grp_cy[grp_cy["n"] >= 10]["year"].astype(str)),
        x="year_str", y="treat_pct", color="Country_Grouped", markers=True,
        labels={"year_str": "Survey Year", "treat_pct": "Treatment Rate (%)", "Country_Grouped": "Country"},
        title="Treatment Rate by Country Across Years (cells with n ≥ 10)",
    )
    fig_country.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_country, width="stretch")

st.subheader("Year-by-Year Summary Table")
st.dataframe(by_year_df, hide_index=True, width="stretch")

with st.expander("Caveats & Harmonization Notes"):
    for note in multi_sum["notes"]:
        st.markdown(f"- {note}")

with st.expander("Download Harmonized Multi-Year Dataset (`osmi_multiyear_clean.csv`)"):
    st.download_button(
        "Download Multi-Year CSV (4,374 rows)",
        data=multi_df.to_csv(index=False).encode("utf-8"),
        file_name="osmi_multiyear_clean_2014_2020.csv",
        mime="text/csv",
    )
