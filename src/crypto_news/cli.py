"""Command line for collecting news, asking questions and running the services."""

import argparse
import asyncio
import io
import logging
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from crypto_news.api.assistant import AssistantError
from crypto_news.api.service import NewsService
from crypto_news.config import Settings, bootstrap
from crypto_news.models import FeedStatus
from crypto_news.news.edition import export_edition, refresh
from crypto_news.news.feeds import fetch_all
from crypto_news.news.pipeline import NoNewsSourceError, ingest
from crypto_news.storage.search import LocalEmbedder
from crypto_news.storage.store import Store

logger = logging.getLogger(__name__)


def _print_feeds(statuses: list[FeedStatus]) -> None:
    for status in statuses:
        print(f"  {status.source:<18} {status.error or f'{status.articles} articles'}")


def _check_feeds() -> bool:
    statuses, articles = asyncio.run(fetch_all())
    _print_feeds(statuses)
    yesterday = datetime.now(UTC) - timedelta(days=1)
    print(f"{sum(a.published_at > yesterday for a in articles)} published in the last 24 hours")
    return not any(status.error for status in statuses)


def _ask(settings: Settings, question: str) -> bool:
    try:
        with Store(settings.database_url) as store:
            store.migrate()
            _, answer = asyncio.run(NewsService(settings, store).ask(question))
    except AssistantError as error:
        logger.error("%s", error)
        return False
    print(answer.text)
    for source in answer.sources:
        print(f"[{source.number}] {source.source}: {source.title} <{source.url}>")
    return True


def _refresh(settings: Settings) -> bool:
    embedder = LocalEmbedder() if settings.embeddings_enabled else None
    try:
        with Store(settings.database_url) as store:
            store.migrate()
            asyncio.run(refresh(settings, store, embedder))
    except NoNewsSourceError as error:
        logger.error("%s", error)
        return False
    return True


def _export(settings: Settings, path: Path) -> bool:
    with Store(settings.database_url) as store:
        edition = export_edition(store)
    if not edition or not edition.articles:
        logger.error("There are no analysed articles to export")
        return False
    path.write_text(edition.model_dump_json(), encoding="utf-8")
    print(f"{len(edition.articles)} articles exported")
    return True


def _serve(service: str, host: str) -> bool:
    port = os.environ.get("PORT")
    if service == "api":
        import uvicorn

        uvicorn.run("crypto_news.api.app:app", host=host, port=int(port or 8000))
    else:
        from streamlit.web.cli import main as streamlit

        options = [f"--server.address={host}", f"--server.port={port or 8501}"]
        sys.argv = ["streamlit", "run", "streamlit_app.py", "--server.headless=true", *options]
        streamlit()
    return True


async def _ingest_once(settings: Settings) -> bool:
    try:
        with Store(settings.database_url) as store:
            store.migrate()
            report = await ingest(settings, store)
    except NoNewsSourceError as error:
        logger.error("%s", error)
        return False
    print(f"{report.new_articles} new articles, {report.analysed} analysed")
    _print_feeds(report.feeds)
    if report.analysis_error:
        logger.error("Analysis stopped early: %s", report.analysis_error)
    return True


async def _ingest_forever(settings: Settings, minutes: int) -> None:
    while True:
        try:
            await _ingest_once(settings)
        except Exception:
            logger.exception("The run failed. Trying again in %d minutes", minutes)
        await asyncio.sleep(minutes * 60)


def main() -> None:
    parser = argparse.ArgumentParser(prog="crypto-news")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest", help="collect and analyse the latest news")
    ingest_parser.add_argument(
        "--every", type=int, metavar="MINUTES", help="keep running and repeat at this interval"
    )
    ask_parser = commands.add_parser("ask", help="answer a question from the collected news")
    ask_parser.add_argument("question")
    commands.add_parser("refresh", help="read the published news, or the headlines without it")
    export_parser = commands.add_parser("export", help="write the analysed news to a file")
    export_parser.add_argument("path", type=Path)
    serve_parser = commands.add_parser("serve", help="run the API or the web app")
    serve_parser.add_argument("service", choices=["api", "web"])
    serve_parser.add_argument("--host", default="127.0.0.1")
    commands.add_parser("check-feeds", help="show which news sources can be read from here")
    arguments = parser.parse_args()
    if arguments.command == "ingest" and arguments.every is not None and arguments.every < 1:
        parser.error("--every must be at least 1")

    if isinstance(sys.stdout, io.TextIOWrapper):
        # Redirected output on Windows does not support every character.
        sys.stdout.reconfigure(errors="replace")
    settings = bootstrap()
    if arguments.command == "check-feeds":
        succeeded = _check_feeds()
    elif arguments.command == "refresh":
        succeeded = _refresh(settings)
    elif arguments.command == "export":
        succeeded = _export(settings, arguments.path)
    elif arguments.command == "serve":
        succeeded = _serve(arguments.service, arguments.host)
    elif arguments.command == "ask":
        succeeded = _ask(settings, arguments.question)
    elif arguments.every:
        asyncio.run(_ingest_forever(settings, arguments.every))
        return
    else:
        succeeded = asyncio.run(_ingest_once(settings))
    if not succeeded:
        raise SystemExit(1)
