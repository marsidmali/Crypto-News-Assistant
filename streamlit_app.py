"""Starts the web app: `streamlit run streamlit_app.py`."""

import streamlit as st
from starlette.routing import Route

from crypto_news.web.page import page
from crypto_news.web.routes import logo, wake

app = st.App(page, routes=[Route("/logos/{symbol}", logo), Route("/wake", wake)])
