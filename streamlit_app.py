"""Starts the web app: `streamlit run streamlit_app.py`."""

from importlib.resources import as_file, files

import streamlit as st

from crypto_news.ui import ask_page, news_page

st.set_page_config(page_title="Crypto News Assistant", page_icon="📈", layout="wide")
with as_file(files("crypto_news") / "style.css") as style:
    st.html(style)
st.navigation(
    [
        st.Page(news_page, title="News", icon=":material/newspaper:", default=True),
        st.Page(ask_page, title="Ask", icon=":material/chat:", url_path="ask"),
    ],
    position="top",
).run()
