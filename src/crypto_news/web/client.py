"""The web app's access to the API."""

import time
from collections.abc import Sequence
from typing import Any
from urllib.parse import quote as percent_encode
from uuid import UUID

import httpx
import streamlit as st
from pydantic import TypeAdapter

from crypto_news.api.app import ChatAnswer, Health, Stories
from crypto_news.api.market import History, Period, Quote
from crypto_news.config import bootstrap
from crypto_news.models import Article, Briefing
from crypto_news.storage.store import DaySentiment, Overview

_ARTICLES = TypeAdapter(list[Article])
_BRIEFING = TypeAdapter(Briefing | None)
_TREND = TypeAdapter(list[DaySentiment])
_QUOTES = TypeAdapter(list[Quote])
# A sleeping host needs some seconds to start.
RETRY_DELAYS = (1.0,) * 45
TIMEOUT = httpx.Timeout(120, connect=5)
UNAVAILABLE = "The news service cannot be reached. Try again in a minute."


class ApiError(Exception):
    """The API could not do what was asked. The message is safe to show to users."""


class ApiUnavailableError(ApiError):
    """The API did not answer at all."""


class ApiClient:
    def __init__(self, http: httpx.Client, retry_delays: Sequence[float] = RETRY_DELAYS) -> None:
        self._http = http
        self._retry_delays = retry_delays

    @classmethod
    def connect(cls, url: str, key: str | None) -> "ApiClient":
        headers = {"X-API-Key": key} if key else {}
        return cls(httpx.Client(base_url=url, headers=headers, timeout=TIMEOUT))

    def _get(self, path: str, **filters: Any) -> bytes:
        """Read from the API, with time for a host that is waking up."""
        params = {name: value for name, value in filters.items() if value is not None}
        for delay in self._retry_delays:
            try:
                return self._request("GET", path, params=params).content
            except ApiUnavailableError:
                time.sleep(delay)
        return self._request("GET", path, params=params).content

    def _request(self, method: str, path: str, **options: Any) -> httpx.Response:
        try:
            response = self._http.request(method, path, **options)
        except httpx.HTTPError as error:
            raise ApiUnavailableError(UNAVAILABLE) from error
        if response.status_code in (404, 429, 503):
            try:
                raise ApiError(str(response.json()["detail"]))
            except (ValueError, KeyError, TypeError):
                pass  # The response came from a proxy, not from the API.
        if response.status_code in (502, 503, 504):
            raise ApiUnavailableError(UNAVAILABLE)
        if response.is_error:
            raise ApiError(f"The news service answered with an error ({response.status_code}).")
        return response

    def health(self) -> Health:
        return Health.model_validate_json(self._get("/health"))

    def articles(self, **filters: Any) -> list[Article]:
        return _ARTICLES.validate_json(self._get("/articles", **filters))

    def stories(self, **filters: Any) -> Stories:
        return Stories.model_validate_json(self._get("/stories", **filters))

    def market(self) -> list[Quote]:
        return _QUOTES.validate_json(self._get("/market"))

    def market_coins(self) -> list[Quote]:
        return _QUOTES.validate_json(self._get("/market/coins"))

    def market_history(self, symbol: str, period: Period) -> History:
        return History.model_validate_json(self._get(f"/market/coins/{symbol}", period=period))

    def market_logo(self, symbol: str) -> httpx.Response:
        return self._request("GET", f"/market/logos/{percent_encode(symbol, safe='')}")

    def briefing(self) -> Briefing | None:
        return _BRIEFING.validate_json(self._get("/briefing"))

    def trend(self, **filters: Any) -> list[DaySentiment]:
        return _TREND.validate_json(self._get("/trend", **filters))

    def overview(self, **filters: Any) -> Overview:
        return Overview.model_validate_json(self._get("/overview", **filters))

    def ask(self, question: str, conversation_id: UUID | None) -> ChatAnswer:
        body = {"question": question, "conversation_id": conversation_id and str(conversation_id)}
        return ChatAnswer.model_validate_json(self._request("POST", "/ask", json=body).content)


@st.cache_resource
def get_client() -> ApiClient:
    settings = bootstrap()
    return ApiClient.connect(settings.api_url, settings.api_key)
