import asyncio
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import briefs
import earnings
import research
import sp_index
from analytics import Annual, Period, Results, analyze
from fastapi import FastAPI, HTTPException, Query
from providers import annual, headlines, history, search
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="Stockie-PY", version="2.6.0")
TICKER = re.compile(r"[A-Z0-9^][A-Z0-9.=_^\-]{0,19}")


def ticker(symbol):
    clean = symbol.strip().upper()
    if not TICKER.fullmatch(clean):
        raise HTTPException(422, "Enter a ticker such as AAPL, BRK-B or ^GSPC.")
    return clean


class Analysis(Results):
    symbol: str
    name: str
    exchange: str
    currency: str
    zone: str
    adjusted: bool
    period: Period
    fetched: str
    source: str


class Financials(BaseModel):
    source: str
    fetched: str
    reports: list[Annual]


class Suggestion(BaseModel):
    symbol: str
    name: str


class Article(BaseModel):
    title: str
    publisher: str
    url: str
    date: str | None


class Feed(BaseModel):
    source: str
    status: str
    items: list[Article]
    fetched: str


@app.get("/health/live")
@app.get("/health/ready", operation_id="ready")
def health():
    return {"status": "ok"}


@app.get("/api/v2/analysis/{symbol}")
async def analysis(symbol: str, period: Period = "1y") -> Analysis:
    symbol = ticker(symbol)
    data = await history(symbol, period in ("2y", "5y", "10y"))
    result = await run_in_threadpool(analyze, data["rows"], period)
    if result is None:
        raise HTTPException(404, "No usable prices for this ticker.")
    return Analysis(
        symbol=symbol,
        period=period,
        source="Yahoo Finance",
        **{k: v for k, v in data.items() if k != "rows"},
        **dict(result),
    )


@app.get("/api/v2/fundamentals/{symbol}")
async def financials(symbol: str) -> Financials:
    return Financials(**await annual(ticker(symbol)))


@app.get("/api/v2/search")
async def symbols(q: str = Query(min_length=1, max_length=50)) -> list[Suggestion]:
    data = await search(q.strip())
    return [
        Suggestion(
            symbol=s["symbol"],
            name=s.get("longname") or s.get("shortname") or s["symbol"],
        )
        for s in data.get("quotes", [])
        if TICKER.fullmatch(s.get("symbol", ""))
    ]


@app.get("/api/v2/news")
async def news(
    symbol: str = "",
    source: Literal["all", "Yahoo Finance", "Federal Reserve", "Reuters"] = "all",
) -> list[Feed]:
    sources = (
        ["Yahoo Finance", "Federal Reserve", "Reuters"] if source == "all" else [source]
    )
    return await asyncio.gather(
        *(headlines(s, ticker(symbol) if symbol else "") for s in sources)
    )


@app.get("/api/v2/earnings")
async def earnings_week(start: date) -> earnings.Calendar:
    if not 2000 <= start.year <= 2099:
        raise HTTPException(422, "Choose a calendar date between 2000 and 2099.")
    return await earnings.calendar(start)


@app.get("/api/v2/earnings/highlights")
async def recent_surprises() -> earnings.Highlights:
    today = datetime.now(earnings.NY).date()
    return earnings.highlights(await earnings.calendar(today - earnings.WEEK))


@app.get("/api/v2/ratings/{symbol}")
async def analyst_ratings(symbol: str) -> earnings.Votes:
    return await earnings.ratings(ticker(symbol))


@app.get("/api/v2/targets/{symbol}")
async def analyst_targets(symbol: str) -> earnings.PriceTargets:
    return await earnings.price_targets(ticker(symbol))


@app.get("/api/v2/sp500")
async def sp500(view: Literal["market", "profile"]) -> sp_index.IndexView:
    return sp_index.index.view(view)


@app.get("/api/v2/profile/{symbol}")
async def stock_profile(symbol: str) -> research.Profile:
    return await research.profile(ticker(symbol))


@app.get("/api/v2/market/{symbol}")
async def market_snapshot(symbol: str) -> research.Market:
    return await research.market(ticker(symbol))


@app.get("/api/v2/brief/{symbol}")
async def news_brief(symbol: str) -> briefs.Digest:
    return await briefs.digest(ticker(symbol))


@app.get("/api/v2/headline/{symbol}")
async def watchlist_news(symbol: str) -> Feed:
    feed = await headlines("Yahoo Finance", ticker(symbol))
    if feed["status"] == "Unavailable":
        raise HTTPException(503, "News unavailable")
    return Feed(**feed)


if __name__ == "__main__":
    Path(__file__).with_name("openapi.json").write_text(
        json.dumps(app.openapi(), indent=2) + "\n", encoding="utf8"
    )
