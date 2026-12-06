import streamlit as st

st.set_page_config(
    page_title="RobustCompute",
    page_icon=":material/hub:",
    layout="centered",
)

page=st.navigation(
    {
        "Workspace": [
            st.Page("app_pages/chat.py",title="Chat",icon=":material/chat:",default=True),
            st.Page("app_pages/settings.py",title="Settings",icon=":material/settings:"),
            st.Page("app_pages/research.py",title="Research tools",icon=":material/science:",visibility="hidden"),
            st.Page("pages/8_Offline Trace Replay.py",title="Trace replay",icon=":material/history:",visibility="hidden"),
        ],
    },
    position="top",
)
page.run()
