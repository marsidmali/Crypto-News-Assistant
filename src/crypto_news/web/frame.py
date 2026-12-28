"""The title above the news, and the footer below it."""

from datetime import UTC, datetime
from importlib.resources import files

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from crypto_news.web.formatting import svg_address

TITLE = "Crypto News Assistant"
DESCRIPTION = "Today's crypto news, summarised and rated by AI"
SOURCE_URL = "https://github.com/marsidmali/Crypto-News-Assistant"
PORTFOLIO_URL = "https://marsidmali.github.io"


def show_header() -> DeltaGenerator:
    """Returns the header, for what is known only after the news has loaded."""
    logo = (files("crypto_news.web") / "static" / "github.svg").read_text(encoding="utf-8")
    header = st.container(key="header", gap="small")
    header.html(
        f'<a class="github" href="{SOURCE_URL}" target="_blank" title="Source code on GitHub">'
        f'<img src="{svg_address(logo)}" alt="Source code on GitHub"></a>'
    )
    header.title(TITLE, anchor=False)
    header.markdown(DESCRIPTION, text_alignment="center")
    return header


def show_footer() -> None:
    parts = (
        f"© 2025-{datetime.now(UTC).year} Marsid Mali",
        f"[Source code]({SOURCE_URL})",
        f"[Portfolio]({PORTFOLIO_URL})",
        "Not financial advice",
    )
    st.container(key="footer").markdown(" · ".join(parts), text_alignment="center")
