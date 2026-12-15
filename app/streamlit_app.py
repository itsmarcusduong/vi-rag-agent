"""vi-rag-agent demo (M7, ADR-0012): ask the running API, and read the measured results.

Run with ``streamlit run app/streamlit_app.py`` (``docker compose up`` starts it on port 8501).
Settings: ``API_URL`` (default http://localhost:8000) and ``RESULTS_DIR`` (default ``results``).
"""

import streamlit as st

st.set_page_config(page_title="vi-rag-agent", page_icon="🔎", layout="wide")
st.navigation(
    [
        st.Page("ask.py", title="Ask", icon="💬", default=True),
        st.Page("results.py", title="Results", icon="📊"),
    ]
).run()
