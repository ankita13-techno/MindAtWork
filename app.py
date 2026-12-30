"""MindAtWork — Multi-Page Router Entry Point.

Uses Streamlit's modern st.navigation() + st.Page() API so all st.page_link()
calls resolve directly via StreamlitPage objects instead of legacy pages/
dictionary lookups (which can raise KeyError: 'url_pathname' on live servers).

Launch with:
    streamlit run app.py
"""

import streamlit as st

from src.ui_helpers import CUSTOM_CSS, render_sidebar

st.set_page_config(
    page_title="MindAtWork — Workplace Mental Health Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Mark routed so individual page modules skip duplicate set_page_config/sidebar calls
st.session_state["_mindatwork_routed"] = True

# Register every page explicitly with clean URL paths and titles
home_page = st.Page("pages/0_Overview.py", title="Overview", icon="🧠", url_path="overview", default=True)
explore_page = st.Page("pages/1_Explore_Data.py", title="Explore Data", icon="📊", url_path="explore")
stats_page = st.Page("pages/2_Statistics_and_Tests.py", title="Statistics & Tests", icon="📐", url_path="statistics")
models_page = st.Page("pages/3_Models_and_Leakage.py", title="ML Models & Leakage", icon="🤖", url_path="models")
predict_page = st.Page("pages/4_Predict.py", title="Predict", icon="🔮", url_path="predict")
clusters_page = st.Page("pages/5_Workplace_Clusters.py", title="Workplace Clusters", icon="🧩", url_path="clusters")
multiyear_page = st.Page("pages/6_Multi_Year_Trends.py", title="Multi-Year Trends", icon="📈", url_path="multi-year")
library_page = st.Page("pages/7_Dataset_Library.py", title="Dataset Library", icon="🗄️", url_path="datasets")
recs_page = st.Page("pages/8_Recommendations_and_Ethics.py", title="Recommendations & Ethics", icon="💡", url_path="recommendations")

# Share StreamlitPage objects so Overview cards use st.page_link(page_obj)
st.session_state["mindatwork_pages"] = {
    "overview": home_page,
    "explore": explore_page,
    "stats": stats_page,
    "models": models_page,
    "predict": predict_page,
    "clusters": clusters_page,
    "multiyear": multiyear_page,
    "library": library_page,
    "recommendations": recs_page,
}

pg = st.navigation(
    {
        "Home": [home_page],
        "2014 Primary Analysis": [explore_page, stats_page, models_page, predict_page, clusters_page],
        "Multi-Year & Data": [multiyear_page, library_page],
        "Guidance": [recs_page],
    }
)

render_sidebar()
pg.run()
