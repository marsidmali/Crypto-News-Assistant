"""Starts the web app: `streamlit run streamlit_app.py`."""

import streamlit as st
from starlette.routing import Route

from crypto_news.ui import logo, page, wake

app = st.App(page, routes=[Route("/logos/{symbol}", logo), Route("/wake", wake)])
