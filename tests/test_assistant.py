import asyncio

import pytest
from conftest import MakeArticle
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from crypto_news.analysis import analyse
from crypto_news.assistant import AssistantError, Conversation, ask
from crypto_news.search import SearchEngine
from crypto_news.store import Store


def scripted(*responses: ModelResponse) -> FunctionModel:
    """A model that gives these responses in order, whatever it is asked."""
    remaining = iter(responses)

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return next(remaining)

    return FunctionModel(respond)


def says(text: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(text)])


def searches(query: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart("search_news", {"query": query})])


def test_the_answer_lists_the_sources_it_cites(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("a", "Bitcoin rallies"), make_article("b", "Bitcoin miners sell")])
    model = scripted(searches("bitcoin rallies"), says("It went up [1]."))
    answer = asyncio.run(ask("What happened?", SearchEngine(store, None), model, Conversation()))

    assert answer.text == "It went up [1]."
    assert [(s.number, s.title, s.url) for s in answer.sources] == [
        (1, "Bitcoin rallies", "https://news.test/a")
    ]


def test_citations_of_articles_that_were_never_found_are_removed(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a", "Bitcoin rallies")])
    model = scripted(searches("bitcoin"), says("Up [1, 9]. Down [42]. Fine [0]."))
    answer = asyncio.run(ask("What happened?", SearchEngine(store, None), model, Conversation()))
    assert "[1]" in answer.text
    assert "9" not in answer.text and "42" not in answer.text
    assert [s.number for s in answer.sources] == [1]


def test_links_and_images_written_by_the_model_are_removed(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a", "Bitcoin rallies")])
    text = "Up [1](https://evil.test). !![pic](https://evil.test/p) [Claim](https://evil.test) now."
    model = scripted(searches("bitcoin"), says(text))
    answer = asyncio.run(ask("What happened?", SearchEngine(store, None), model, Conversation()))
    assert answer.text == "Up [1]. pic Claim now."


def test_citation_numbers_stay_the_same_in_a_follow_up(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a", "Bitcoin rallies"), make_article("b", "Ethereum upgrade")])
    engine, conversation = SearchEngine(store, None), Conversation()
    model = scripted(
        searches("bitcoin"), says("Bitcoin [1]."), searches("ethereum"), says("Both [1][2].")
    )
    asyncio.run(ask("Bitcoin?", engine, model, conversation))
    answer = asyncio.run(ask("And Ethereum?", engine, model, conversation))
    assert [s.title for s in answer.sources] == ["Bitcoin rallies", "Ethereum upgrade"]


def test_every_tool_runs(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("a", "a")])
    answer = asyncio.run(ask("Hi", SearchEngine(store, None), TestModel(), Conversation()))
    assert "search_news" in answer.text and "latest_news" in answer.text


def test_a_model_that_never_stops_searching_is_cut_off(store: Store) -> None:
    calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return searches("more")

    with pytest.raises(AssistantError):
        asyncio.run(ask("Hi", SearchEngine(store, None), FunctionModel(respond), Conversation()))
    assert calls <= 6


def test_provider_errors_are_not_shown_to_the_user(store: Store) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(401, "m", {"error": "bad key sk-secret"})

    with pytest.raises(AssistantError) as caught:
        asyncio.run(ask("Hi", SearchEngine(store, None), FunctionModel(respond), Conversation()))
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_unusable_questions_never_reach_the_model(store: Store, question: str) -> None:
    with pytest.raises(AssistantError, match="up to 500"):
        asyncio.run(ask(question, SearchEngine(store, None), scripted(), Conversation()))


def test_analysis_asks_again_after_an_invalid_result(make_article: MakeArticle) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sentiment = "euphoric" if len(messages) == 1 else "bullish"
        output = {"summary": "Up.", "sentiment": sentiment, "coins": ["$btc", "BTC", "not a coin"]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output)])

    result = asyncio.run(analyse(make_article("a", body="Full story"), FunctionModel(respond)))
    assert (result.sentiment, result.coins) == ("bullish", ["BTC"])
