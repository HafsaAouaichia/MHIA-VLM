# """
# MHIA-VLM — Live SITREP Ops-Room
# Point d'entrée unique.
# """
# import streamlit as st

# st.set_page_config(
#     page_title="MHIA-VLM",
#     page_icon="🛰️",
#     layout="wide",
#     initial_sidebar_state="collapsed",
# )

# try:
#     st.config.set_option("server.maxUploadSize", 10000)
#     st.config.set_option("server.maxMessageSize", 10000)
# except Exception:
#     pass

# import os, sys
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# sys.path.insert(0, ".")

# from src.ui.session import init_session
# init_session()

# from src.ui.styles import inject_css
# inject_css()

# from src.ui.layout import render_app
# render_app()

# # Dans app.py, après render_results_section()

# # ─── SITREP Section ─────────────────────────────────────────
# from src.ui.sections.sitrep_section import render_sitrep_section
# render_sitrep_section()

# # ─── Metrics Section ─────────────────────────────────────────
# from src.ui.sections.metrics_section import render_metrics_section
# render_metrics_section()
"""
MHIA-VLM — Live SITREP Ops-Room
Point d'entrée unique.
"""
import streamlit as st

st.set_page_config(
    page_title="MHIA-VLM",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

try:
    st.config.set_option("server.maxUploadSize", 10000)
    st.config.set_option("server.maxMessageSize", 10000)
except Exception:
    pass

import os, sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, ".")

from src.ui.session import init_session
init_session()

from src.ui.styles import inject_css
inject_css()

from src.ui.layout import render_app
render_app()