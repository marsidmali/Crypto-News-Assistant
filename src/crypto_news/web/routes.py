"""Addresses of the web app besides the page itself."""

from starlette.requests import Request
from starlette.responses import Response

from crypto_news.web.client import ApiError, get_client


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
