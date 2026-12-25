"""The web app's access to the API."""

from typing import Any
from uuid import UUID

import httpx
from pydantic import TypeAdapter

from crypto_news.api import ChatAnswer, Health
from crypto_news.models import Article
from crypto_news.store import Overview

_ARTICLES = TypeAdapter(list[Article])


class ApiError(Exception):
    """The API could not do what was asked. The message is safe to show to users."""


class ApiClient:
    def __init__(self, http: httpx.Client) -> None:
        self._http = http

    @classmethod
    def connect(cls, url: str, key: str | None) -> "ApiClient":
        # Free hosting needs about a minute to wake up, and an answer can take as long.
        headers = {"X-API-Key": key} if key else {}
        return cls(httpx.Client(base_url=url, headers=headers, timeout=120))

    def _request(self, method: str, path: str, **options: Any) -> bytes:
        try:
            response = self._http.request(method, path, **options)
        except httpx.HTTPError as error:
            raise ApiError("The news service cannot be reached. Try again in a minute.") from error
        if response.status_code in (429, 503):
            try:
                raise ApiError(str(response.json()["detail"]))
            except (ValueError, KeyError, TypeError):
                pass  # Not from our API but from the host in front of it.
        if response.is_error:
            raise ApiError(f"The news service answered with an error ({response.status_code}).")
        return response.content

    def health(self) -> Health:
        return Health.model_validate_json(self._request("GET", "/health"))

    def articles(self, **filters: Any) -> list[Article]:
        return _ARTICLES.validate_json(self._request("GET", "/articles", params=_given(filters)))

    def overview(self, **filters: Any) -> Overview:
        content = self._request("GET", "/overview", params=_given(filters))
        return Overview.model_validate_json(content)

    def ask(self, question: str, conversation_id: UUID | None) -> ChatAnswer:
        body = {"question": question, "conversation_id": conversation_id and str(conversation_id)}
        return ChatAnswer.model_validate_json(self._request("POST", "/ask", json=body))


def _given(filters: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in filters.items() if value is not None}
