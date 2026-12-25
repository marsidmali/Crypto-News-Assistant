"""Scores a model on labelled articles, and times it on real ones.

Usage: python evals/score_model.py ollama:gemma4:12b [--think] [--live 3]

The labelled articles are invented. Some are traps: negative words in good news, or a hidden
instruction to the model.
"""

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from crypto_news.analysis import analyse
from crypto_news.config import bootstrap
from crypto_news.feeds import fetch_all
from crypto_news.models import ArticleAnalysis, FetchedArticle


async def timed(
    article: FetchedArticle, model: str, think: bool
) -> tuple[ArticleAnalysis | None, float]:
    start = time.perf_counter()
    try:
        result = await analyse(article, model, think=think)
    except Exception as error:
        print(f"  failed on {article.title!r}: {type(error).__name__}: {error}"[:300])
        result = None
    return result, time.perf_counter() - start


async def score(model: str, think: bool, live: int) -> int:
    labelled = json.loads(Path(__file__).with_name("articles.json").read_text(encoding="utf-8"))
    sentiments = coins = 0
    for case in labelled:
        article = FetchedArticle(
            id=case["name"],
            url="https://example.com",
            title=case["title"],
            source="Example",
            published_at=datetime.now(UTC),
            excerpt="",
            body=case["body"],
        )
        result, _ = await timed(article, model, think)
        if result is None:
            continue
        sentiments += result.sentiment == case["sentiment"]
        coins += set(result.coins) == set(case["coins"])
        if result.sentiment != case["sentiment"] or set(result.coins) != set(case["coins"]):
            print(f"  {case['name']}: got {result.sentiment} {result.coins}")

    total = len(labelled)
    print(f"{model}: sentiment {sentiments}/{total}, coins {coins}/{total}")
    if not live:
        return sentiments

    _, fetched = await fetch_all()
    long_articles = sorted((a for a in fetched if len(a.body) > 2500), key=lambda a: a.id)[:live]
    seconds = []
    for article in long_articles:
        result, duration = await timed(article, model, think)
        seconds.append(duration)
        if result:
            print(f"- {article.title}\n  {result.sentiment} {result.coins}: {result.summary}")
    if seconds:
        average = sum(seconds) / len(seconds)
        print(f"{average:.0f} s per real article, so about {15 * 60 / average:.0f} in 15 minutes")
    return sentiments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--think", action="store_true", help="let the model reason first")
    parser.add_argument("--live", type=int, default=3, help="number of real articles")
    parser.add_argument("--require", type=int, default=0, help="fail below this many sentiments")
    arguments = parser.parse_args()
    bootstrap()
    correct = asyncio.run(score(arguments.model, arguments.think, arguments.live))
    if correct < arguments.require:
        raise SystemExit(f"Too few correct sentiments: {correct}, need {arguments.require}")


if __name__ == "__main__":
    main()
