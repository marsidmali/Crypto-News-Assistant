"""Starts the web app: `streamlit run streamlit_app.py`."""

import streamlit as st
from starlette.routing import Route

from crypto_news.web.page import page
from crypto_news.web.routes import home, logo, preview, wake

routes = [
    Route("/", home),
    Route("/preview.png", preview),
    Route("/logos/{symbol}", logo),
    Route("/wake", wake),
]
app = st.App(page, routes=routes)
