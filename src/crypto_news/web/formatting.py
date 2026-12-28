"""What the parts of the page share: safe texts, colours and icons."""

import re
from datetime import UTC, datetime
from urllib.parse import quote as percent_encode

# With arrows, labels and sides, these also work for colour-blind readers.
BULLISH_COLOR, BEARISH_COLOR = "#00a888", "#eb6263"
LABEL_COLOR = "#a5b1c7"


def plain(text: str) -> str:
    """Escape text from the feeds, so that it cannot add links, images or formatting."""
    return re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", text)


def age(moment: datetime) -> str:
    minutes = int((datetime.now(UTC) - moment).total_seconds() // 60)
    if minutes < 60:
        return f"{max(minutes, 0)} min ago"
    if minutes < 48 * 60:
        return f"{minutes // 60} h ago"
    return f"{minutes // (24 * 60)} days ago"


def link(text: str, url: str) -> str:
    return f"[{plain(text)}](<{url}>)"


def icon(symbol: str) -> str:
    return f'<img src="logos/{percent_encode(symbol)}" alt="">'


def svg_address(svg: str) -> str:
    """A drawing as an image address. Streamlit removes SVG elements from HTML."""
    return f"data:image/svg+xml,{percent_encode(svg)}"
