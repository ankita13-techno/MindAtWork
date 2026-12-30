"""Page 8: Rule-based employer recommendations, ethics, and limitations."""

import pandas as pd
import streamlit as st

from src.ui_helpers import DISCLAIMER, OUTPUTS_DIR, load_clean_df, load_multiyear_df, setup_page

setup_page("Recommendations & Ethics", "💡")

clean_df = load_clean_df()
stats_df = pd.read_csv(OUTPUTS_DIR / "stats_results.csv")
multi_df = load_multiyear_df()


def build_recommendations(df: pd.DataFrame, s_df: pd.DataFrame) -> list[dict]:
    def treatment_pct(col: str, val: str) -> float:
        sub = df.loc[df[col] == val, "treatment"]
        return float((sub == "Yes").mean() * 100) if len(sub) else 0.0

    recs = [
        {
            "priority": "High",
            "title": "Clarify mental health care options during onboarding",
            "evidence": (
                f"{(df['care_options']=='Not sure').mean()*100:.1f}% answered 'Not sure' about care options in 2014. "
                f"Treatment rate: Yes={treatment_pct('care_options','Yes'):.1f}%, "
                f"Not sure={treatment_pct('care_options','Not sure'):.1f}%, "
                f"No={treatment_pct('care_options','No'):.1f}%."
            ),
            "action": "Publish a plain-English benefits guide showing what is covered, how to book care, and expected costs.",
        },
        {
            "priority": "High",
            "title": "Close the benefits awareness gap",
            "evidence": (
                f"{(df['benefits']=='Don\'t know').mean()*100:.1f}% in 2014 didn't know if benefits exist. "
                f"Treatment rate: Yes={treatment_pct('benefits','Yes'):.1f}%, "
                f"Don't know={treatment_pct('benefits','Don\'t know'):.1f}%, "
                f"No={treatment_pct('benefits','No'):.1f}%."
            ),
            "action": "Share concise reminders during open enrollment and all-hands meetings, not only inside HR policy PDFs.",
        },
        {
            "priority": "High",
            "title": "Address perceived stigma and negative consequences",
            "evidence": (
                f"{(df['obs_consequence']=='Yes').mean()*100:.1f}% observed negative consequences for coworkers. "
                f"Treatment rate: Yes={treatment_pct('obs_consequence','Yes'):.1f}% vs No={treatment_pct('obs_consequence','No'):.1f}%."
            ),
            "action": "Offer voluntary manager training on psychological safety and align mental and physical health norms.",
        },
        {
            "priority": "Medium-High",
            "title": "Clearly explain privacy and anonymity protections",
            "evidence": (
                f"{(df['anonymity']=='Don\'t know').mean()*100:.1f}% were unsure if using resources stays anonymous. "
                f"Treatment rate: Yes={treatment_pct('anonymity','Yes'):.1f}% vs Don't know={treatment_pct('anonymity','Don\'t know'):.1f}%."
            ),
            "action": "Document clearly what HR and managers can (and cannot) see when employees use EAP or medical benefits.",
        },
        {
            "priority": "Medium-High",
            "title": "Keep medical leave procedures transparent and low-friction",
            "evidence": (
                f"{df['leave'].isin(['Somewhat difficult','Very difficult']).mean()*100:.1f}% rated mental health leave as difficult. "
                f"Treatment rate: Very difficult={treatment_pct('leave','Very difficult'):.1f}% vs "
                f"Very easy={treatment_pct('leave','Very easy'):.1f}%."
            ),
            "action": "Treat mental health leave with the same straightforward process as physical sick leave.",
        },
        {
            "priority": "Medium",
            "title": "Increase visibility of wellness & help-seeking resources",
            "evidence": (
                f"{(df['wellness_program']=='Don\'t know').mean()*100:.1f}% were unsure about wellness coverage and "
                f"{(df['seek_help']=='Don\'t know').mean()*100:.1f}% were unsure about help resources."
            ),
            "action": "Pin quick-access support links in internal wikis and onboarding checklists using calm, everyday wording.",
        },
    ]

    non_sig = s_df.loc[~s_df["significant_fdr_0_05"], "feature"].tolist()
    if non_sig:
        recs.append({
            "priority": "Governance",
            "title": "Focus on communication & safety rather than company-type stereotypes",
            "evidence": "Not significantly associated with treatment after FDR correction: " + ", ".join(non_sig[:5]) + ".",
            "action": "Both small and large, remote and on-site teams should focus on clarity, anonymity, and supportive culture.",
        })
    return recs


st.title("Employer Recommendations, Ethics & Limitations")
st.caption(
    "Rule-based workplace policy suggestions grounded directly in the real OSMI survey findings "
    f"({len(clean_df):,} primary 2014 responses and {len(multi_df):,} harmonized 2014–2020 responses)."
)

for rec in build_recommendations(clean_df, stats_df):
    with st.container(border=True):
        badge = "🔴" if rec["priority"] == "High" else ("🟠" if "Medium" in rec["priority"] else "🔵")
        st.markdown(f"{badge} **[{rec['priority']}] {rec['title']}**")
        st.markdown(f"**Evidence:** {rec['evidence']}")
        st.markdown(f"**Suggested action:** {rec['action']}")

st.markdown("---")
st.subheader("Key Limitations & Ethical Guidelines")
st.markdown(
    "- **Older survey waves (2014–2020):** Workplace mental health policies and remote work norms have continued evolving.\n"
    "- **Tech workers only:** Findings represent tech-industry respondents and may not generalize to other sectors.\n"
    "- **Self-selected & self-reported:** Voluntary responses carry reporting and selection bias.\n"
    "- **Geographic skew:** US respondents make up a large majority in most waves (though 2020 shifted toward India/global).\n"
    "- **Shrinking later samples:** 2018 (n=417), 2019 (n=351), and 2020 (n=178) have wider uncertainty than 2014/2016.\n"
    "- **Associations, never causation:** Statistical patterns cannot prove cause and effect.\n"
    "- **Zero storage & non-diagnostic:** No user inputs are stored. Never use ML outputs for hiring, HR evaluation, or medical decisions."
)
st.markdown(f"<div class='disclaimer-box'>{DISCLAIMER}</div>", unsafe_allow_html=True)
