import asyncio
from typing import Any

from conftest import MakeArticle
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from crypto_news.models import Briefing, Story
from crypto_news.news.briefing import write_briefing


def brief(
    stories: list[Story], topics: list[dict[str, Any]], prompts: list[str]
) -> Briefing | None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.append(str(messages[0]))
        output = {"overview": "A day.", "topics": topics}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output)])

    return asyncio.run(write_briefing(stories, FunctionModel(respond)))


def test_topics_link_to_the_stories_and_invented_ones_are_dropped(
    make_article: MakeArticle,
) -> None:
    small = Story(article=make_article("small", "Small news"))
    big = Story(article=make_article("big", "Big news"), others=[make_article("b", source="X")])
    prompts: list[str] = []
    topics = [
        {"title": "Real", "text": "T", "stories": [1, 1, 2, 99]},
        {"title": "Invented", "text": "T", "stories": [42]},
    ]
    result = brief([small, big], topics, prompts)
    assert result
    assert [topic.title for topic in result.topics] == ["Real"]
    # The second story is from the same source.
    assert [link.url for link in result.topics[0].links] == ["https://news.test/big"]
    assert "[1] Big news (2 sources)" in prompts[0]


def test_no_briefing_without_news_or_valid_sources(make_article: MakeArticle) -> None:
    prompts: list[str] = []
    assert brief([], [], prompts) is None
    assert prompts == []
    invented = [{"title": "Invented", "text": "T", "stories": [7]}]
    assert brief([Story(article=make_article("a"))], invented, prompts) is None
