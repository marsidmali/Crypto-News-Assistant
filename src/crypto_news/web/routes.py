"""Addresses of the web app that Streamlit does not serve by itself."""

from functools import cache
from html import escape
from importlib.resources import files

from starlette.requests import Request
from starlette.responses import Response

from crypto_news.web.client import ApiError, get_client
from crypto_news.web.frame import DESCRIPTION, TITLE


@cache
def _streamlit_page() -> str:
    return (files("streamlit") / "static" / "index.html").read_text(encoding="utf-8")


def home(request: Request) -> Response:
    """Streamlit's page, with what other sites show about a link to it."""
    # The app runs behind a proxy, which may be the only one to know that this is HTTPS.
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme)
    address = str(request.base_url.replace(scheme=scheme))
    facts = {
        "og:type": "website",
        "og:title": TITLE,
        "og:description": DESCRIPTION,
        "og:url": address,
        "og:image": f"{address}preview.png",
        "og:image:width": "1200",
        "og:image:height": "630",
        "twitter:card": "summary_large_image",
    }
    head = [f"<title>{TITLE}</title>", f'<meta name="description" content="{escape(DESCRIPTION)}">']
    head += [f'<meta property="{name}" content="{escape(fact)}">' for name, fact in facts.items()]
    page = _streamlit_page().replace("<title>Streamlit</title>", "\n    ".join(head))
    return Response(page, media_type="text/html", headers={"Cache-Control": "no-cache"})


def preview(request: Request) -> Response:
    """The picture that other sites show with a link to the app."""
    picture = (files("crypto_news.web") / "static" / "preview.png").read_bytes()
    headers = {"Cache-Control": "public, max-age=86400"}
    return Response(picture, media_type="image/png", headers=headers)


def logo(request: Request) -> Response:
    """Passes on a coin's logo from the API, which browsers cannot reach."""
    try:
        found = get_client().market_logo(request.path_params["symbol"])
    except ApiError:
        return Response(status_code=404)
    headers = {name: found.headers[name] for name in ("content-type", "cache-control")}
    return Response(found.content, headers=headers)


def wake(request: Request) -> Response:
    """Starts the API and the database if they sleep, and loads the prices.

    Other sites can call it, and repeat it if it fails.
    """
    try:
        get_client().health()
        get_client().market()
        status = 200
    except ApiError:
        status = 503
    headers = {"Access-Control-Allow-Origin": "*", "Cache-Control": "no-store"}
    return Response(status_code=status, headers=headers)
