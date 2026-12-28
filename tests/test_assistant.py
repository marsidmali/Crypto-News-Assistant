import asyncio
import json

import httpx2
import pytest
from conftest import MakeArticle, binance
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.ollama import OllamaProvider

from crypto_news.api.assistant import AssistantError, Conversation, ask
from crypto_news.api.market import Market
from crypto_news.llm import load_model
from crypto_news.news.analysis import analyse
from crypto_news.storage.search import SearchEngine
from crypto_news.storage.store import Store

MARKET = Market(binance({"BTC": (48.0, 50.0), "ETH": (10.0, 9.0)}))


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
    answer = asyncio.run(
        ask("What happened?", SearchEngine(store, None), MARKET, model, Conversation())
    )

    assert (answer.text, answer.uses_prices) == ("It went up [1].", False)
    assert [(s.number, s.title, s.url) for s in answer.sources] == [
        (1, "Bitcoin rallies", "https://news.test/a")
    ]


def test_citations_of_articles_that_were_never_found_are_removed(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a", "Bitcoin rallies")])
    model = scripted(searches("bitcoin"), says("Up [1, 9]. Down [42]. Fine [0]."))
    answer = asyncio.run(
        ask("What happened?", SearchEngine(store, None), MARKET, model, Conversation())
    )
    assert "[1]" in answer.text
    assert "9" not in answer.text and "42" not in answer.text
    assert [s.number for s in answer.sources] == [1]


def test_other_ways_of_citing_are_understood(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("a", "Bitcoin rallies")])
    model = scripted(
        searches("bitcoin"),
        says(
            "It went up\u30101\u2020L1-L5\u3011. Down\u30107\u3011. Now $5 \u3010coin_price\u3011."
        ),
    )
    question = "What happened?"
    answer = asyncio.run(ask(question, SearchEngine(store, None), MARKET, model, Conversation()))
    assert (answer.text, [s.number for s in answer.sources]) == (
        "It went up [1]. Down. Now $5.",
        [1],
    )


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("1. **[1]** *Rally*", "1. **[1]** *Rally*"),
        ("**[1] Rally** and more", "**[1] Rally** and more"),
        ("It went **up**[1]", "It went **up** [1]"),
        ("It went up ([1])", "It went up ([1])"),
    ],
)
def test_citations_keep_the_formatting_around_them(
    store: Store, make_article: MakeArticle, written: str, shown: str
) -> None:
    store.add([make_article("a", "Bitcoin rallies")])
    model = scripted(searches("bitcoin"), says(written))
    answer = asyncio.run(
        ask("What happened?", SearchEngine(store, None), MARKET, model, Conversation())
    )
    assert answer.text == shown


def test_an_answer_without_citations_is_sent_back_once(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a", "Bitcoin rallies")])
    engine = SearchEngine(store, None)

    model = scripted(searches("bitcoin"), says("It went up."), says("It went up [1]."))
    answer = asyncio.run(ask("What happened?", engine, MARKET, model, Conversation()))
    assert answer.text == "It went up [1]."

    model = scripted(searches("bitcoin"), says("Unclear."), says("The news does not say."))
    answer = asyncio.run(ask("What will happen?", engine, MARKET, model, Conversation()))
    assert (answer.text, answer.sources) == ("The news does not say.", [])


def test_links_and_images_written_by_the_model_are_removed(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a", "Bitcoin rallies")])
    text = "Up [1](https://evil.test). !![pic](https://evil.test/p) [Claim](https://evil.test) now."
    model = scripted(searches("bitcoin"), says(text))
    answer = asyncio.run(
        ask("What happened?", SearchEngine(store, None), MARKET, model, Conversation())
    )
    assert answer.text == "Up [1]. pic Claim now."


def test_citation_numbers_stay_the_same_in_a_follow_up(
    store: Store, make_article: MakeArticle
) -> None:
    store.add([make_article("a", "Bitcoin rallies"), make_article("b", "Ethereum upgrade")])
    engine, conversation = SearchEngine(store, None), Conversation()
    model = scripted(
        searches("bitcoin"), says("Bitcoin [1]."), searches("ethereum"), says("Both [1][2].")
    )
    asyncio.run(ask("Bitcoin?", engine, MARKET, model, conversation))
    answer = asyncio.run(ask("And Ethereum?", engine, MARKET, model, conversation))
    assert [s.title for s in answer.sources] == ["Bitcoin rallies", "Ethereum upgrade"]


def test_every_tool_runs(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("a", "a")])
    answer = asyncio.run(ask("Hi", SearchEngine(store, None), MARKET, TestModel(), Conversation()))
    tools = ("search_news", "latest_news", "coin_price", "market_prices")
    assert all(tool in answer.text for tool in tools)


def test_prices_are_live_and_need_no_citation(store: Store, make_article: MakeArticle) -> None:
    store.add([make_article("a", "Bitcoin rallies")])
    engine, conversation = SearchEngine(store, None), Conversation()
    prices = [
        ToolCallPart("coin_price", {"coin": "btc", "period": "week"}),
        ToolCallPart("coin_price", {"coin": "NOPE"}),
        ToolCallPart("market_prices", {}),
    ]
    model = scripted(
        searches("bitcoin"),
        says("Up [1]."),
        ModelResponse(parts=prices),
        says("Bitcoin is at $50.00 on Binance."),
    )
    asyncio.run(ask("What happened?", engine, MARKET, model, conversation))
    answer = asyncio.run(ask("And its price?", engine, MARKET, model, conversation))
    assert (answer.text, answer.sources) == ("Bitcoin is at $50.00 on Binance.", [])
    assert answer.uses_prices

    week, unknown, market = [
        part.model_response_str()
        for part in conversation.messages[-2].parts
        if isinstance(part, ToolReturnPart)
    ]
    bitcoin = {"coin": "BTC", "price_now": "$50.00", "change": "+4.17%"}
    range_ = {"lowest": "$47.00", "highest": "$50.00", "traded": "$1.4 billion"}
    assert json.loads(week) == {**bitcoin, "period": "week", **range_}
    assert "no live price" in unknown
    ether = {"coin": "ETH", "price_now": "$9.00", "change": "-10.00%"}
    assert json.loads(market) == [bitcoin, ether]


def test_a_model_that_never_stops_searching_is_cut_off(store: Store) -> None:
    calls = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return searches("more")

    with pytest.raises(AssistantError):
        asyncio.run(
            ask("Hi", SearchEngine(store, None), MARKET, FunctionModel(respond), Conversation())
        )
    assert calls <= 6


def test_provider_errors_are_not_shown_to_the_user(store: Store) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(401, "m", {"error": "bad key sk-secret"})

    with pytest.raises(AssistantError) as caught:
        asyncio.run(
            ask("Hi", SearchEngine(store, None), MARKET, FunctionModel(respond), Conversation())
        )
    assert "secret" not in str(caught.value)


def test_a_backup_model_answers_when_the_first_one_fails(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(429, "m", None)

    broken, engine = FunctionModel(fail), SearchEngine(store, None)
    answer = asyncio.run(
        ask("Hi", engine, MARKET, FallbackModel(broken, TestModel()), Conversation())
    )
    assert "search_news" in answer.text
    with pytest.raises(AssistantError, match="limit"):
        asyncio.run(ask("Hi", engine, MARKET, FallbackModel(broken, broken), Conversation()))


def test_a_backup_model_answers_when_the_first_one_is_slow(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def think(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await asyncio.sleep(30)
        return says("Too late")

    monkeypatch.setattr("crypto_news.api.assistant.BACKUP_AFTER_SECONDS", 0.1)
    engine = SearchEngine(store, None)
    model = FallbackModel(FunctionModel(think), scripted(says("Hi")))
    answer = asyncio.run(ask("Hi", engine, MARKET, model, Conversation()))
    assert answer.text == "Hi"


def test_a_backup_model_answers_when_the_first_one_sends_an_error_as_text(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = scripted(says("[ERROR: Agent failed (terminated), API failed]"))
    models = {"broken": broken, "backup": scripted(says("Hi"))}
    monkeypatch.setattr("pydantic_ai.models.fallback.infer_model", lambda name: models[name])
    model = load_model("broken, backup")
    answer = asyncio.run(ask("Hi", SearchEngine(store, None), MARKET, model, Conversation()))
    assert answer.text == "Hi"


def test_backup_models_are_listed_after_commas() -> None:
    assert isinstance(load_model("test"), TestModel)
    model = load_model("test, test")
    assert isinstance(model, FallbackModel)
    assert len(model.models) == 2


def test_a_used_up_limit_is_explained(store: Store) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(429, "m", None)

    with pytest.raises(AssistantError, match="limit"):
        asyncio.run(
            ask("Hi", SearchEngine(store, None), MARKET, FunctionModel(respond), Conversation())
        )


@pytest.mark.parametrize("question", ["", "   ", "x" * 501])
def test_unusable_questions_never_reach_the_model(store: Store, question: str) -> None:
    with pytest.raises(AssistantError, match="up to 500"):
        asyncio.run(ask(question, SearchEngine(store, None), MARKET, scripted(), Conversation()))


def test_analysis_asks_again_after_an_invalid_result(make_article: MakeArticle) -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sentiment = "euphoric" if len(messages) == 1 else "bullish"
        output = {"summary": "Up.", "sentiment": sentiment, "coins": ["$btc", "BTC", "not a coin"]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output)])

    result = asyncio.run(analyse(make_article("a", body="Full story"), FunctionModel(respond)))
    assert (result.sentiment, result.coins) == ("bullish", ["BTC"])


@pytest.mark.parametrize(
    ("address", "enforced"),
    [("http://localhost:11434/v1", True), ("https://ollama.com/v1", False)],
)
def test_only_a_local_ollama_server_enforces_the_format(
    monkeypatch: pytest.MonkeyPatch,
    make_article: MakeArticle,
    address: str,
    enforced: bool,
) -> None:
    monkeypatch.setattr("pydantic_ai.models.ALLOW_MODEL_REQUESTS", True)
    sent = {}

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.update(json.loads(request.content))
        result = json.dumps({"summary": "Up.", "sentiment": "bullish", "coins": ["BTC"]})
        message: dict[str, object] = {"role": "assistant", "content": result}
        if sent.get("tools"):
            call = {"name": sent["tools"][0]["function"]["name"], "arguments": result}
            message["tool_calls"] = [{"id": "1", "type": "function", "function": call}]
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        body = {"id": "1", "object": "chat.completion", "created": 1, "model": "gemma4:12b"}
        return httpx2.Response(200, json={**body, "choices": [choice]})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    provider = OllamaProvider(base_url=address, api_key="key", http_client=client)
    article = make_article("a", body="Full story")
    result = asyncio.run(analyse(article, OllamaModel("gemma4:12b", provider=provider)))

    assert result.coins == ["BTC"]
    assert ("response_format" in sent, "tools" in sent) == (enforced, not enforced)
    # The model has to read what each field means.
    assert "bearish: it favours a fall" in json.dumps(sent["messages" if enforced else "tools"])
    assert sent.get("reasoning_effort") == ("none" if enforced else None)
