"""Scores a model's analysis on labelled articles.

Usage: python evals/score_model.py ollama:gemma4:12b --require 17
"""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from crypto_news.config import bootstrap
from crypto_news.models import FetchedArticle
from crypto_news.news.analysis import analyse


async def score(model: str) -> int:
    """Return how many sentiments the model judged correctly."""
    cases = json.loads(Path(__file__).with_name("articles.json").read_text(encoding="utf-8"))
    sentiments = coins = 0
    for case in cases:
        article = FetchedArticle(
            id=case["name"],
            url="https://example.com",
            title=case["title"],
            source="Example",
            published_at=datetime.now(UTC),
            excerpt="",
            body=case["body"],
        )
        result = await analyse(article, model)
        right = result.sentiment == case["sentiment"], set(result.coins) == set(case["coins"])
        sentiments += right[0]
        coins += right[1]
        print(
            f"{'ok  ' if all(right) else 'MISS'} {case['name']}: {result.sentiment} {result.coins}"
        )
    print(f"{model}: sentiment {sentiments}/{len(cases)}, coins {coins}/{len(cases)}")
    return sentiments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--require", type=int, default=0, help="fail below this many sentiments")
    arguments = parser.parse_args()
    bootstrap()
    if asyncio.run(score(arguments.model)) < arguments.require:
        raise SystemExit(f"Fewer than {arguments.require} correct sentiments")


if __name__ == "__main__":
    main()
