"""Explainable, descriptive comparisons for a personal research list."""

import asyncio
import json
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import earnings
import sec_revenue
import pandas as pd
import yfinance as yf
from analytics import analyze, num
from fastapi import HTTPException
from providers import cached, history, stamp
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool


class Component(BaseModel):
    name: str
    weight: int
    points: float | None
    rule: str


class Capitalization(BaseModel):
    company: float | None
    shareClass: float | None


def capitalization(info):
    if info.get("currency") != "USD":
        return Capitalization(company=None, shareClass=None)
    shares = earnings.positive(info.get("sharesOutstanding"))
    price = earnings.positive(info.get("regularMarketPrice")) or earnings.positive(
        info.get("currentPrice")
    )
    return Capitalization(
        company=earnings.positive(info.get("marketCap")),
        shareClass=earnings.positive(shares * price) if shares and price else None,
    )


class Profile(BaseModel):
    capitalization: Capitalization | None = None
    symbol: str
    name: str
    currency: str | None
    price: float | None
    quoted: str | None
    fetched: str
    session: str | None
    daily: float | None
    rsi: float | None
    trend: str
    momentum: str
    rating: str | None
    analysts: int
    target: float | None
    upside: float | None
    surprise: float | None
    quarter: str | None
    growth: float | None
    upcoming: str | None
    estimated: bool
    score: float | None
    coverage: int
    parts: list[Component]


def grade(trend, momentum, buy, hold, sell, surprise, growth, upside):
    binary = {"Above": 100, "Below": 0, "Equal": 50}
    tech = (
        (binary[trend] + binary[momentum]) / 2
        if trend in binary and momentum in binary
        else None
    )
    total = buy + hold + sell
    sentiment = 100 * (buy + hold / 2) / total if total else None

    def scale(x, cap):
        return min(100, max(0, 50 + 50 * x / cap)) if x is not None else None

    rows = [
        (
            "Technical momentum",
            25,
            tech,
            "MA50 vs MA200 and MACD vs signal, equally weighted. Above scores 100, equal 50, below 0.",
        ),
        (
            "Analyst sentiment",
            20,
            sentiment,
            "Share of Buy votes plus half the Hold share. Sell votes add zero.",
        ),
        (
            "Earnings performance",
            20,
            scale(surprise, 10),
            "Latest EPS surprise. −10% to +10% maps to 0–100.",
        ),
        (
            "Fundamental growth",
            20,
            scale(growth, 20),
            "Year-over-year quarterly revenue growth. −20% to +20% maps to 0–100.",
        ),
        (
            "Target potential",
            15,
            scale(upside, 30),
            "Average target vs regular price. −30% to +30% maps to 0–100.",
        ),
    ]
    available = [r for r in rows if r[2] is not None]
    weight = sum(r[1] for r in available)
    score = (
        round(sum(r[1] * r[2] for r in available) / weight, 1) if weight >= 60 else None
    )
    parts = [
        Component(
            name=n, weight=w, points=round(v, 1) if v is not None else None, rule=rule
        )
        for n, w, v, rule in rows
    ]
    return score, weight, parts


def last_eps(symbol):
    frame = yf.Ticker(symbol).earnings_history
    if frame is None or frame.empty:
        return None, None
    row = frame.sort_index().iloc[-1]
    raw = num(row.get("surprisePercent"))
    return (
        100 * raw
        if raw is not None
        and num(row.get("epsEstimate"))
        and num(row.get("epsActual")) is not None
        else None,
        str(pd.Timestamp(row.name).date()),
    )


def next_report(info, today):
    dates = [
        datetime.fromtimestamp(x, earnings.NY).date()
        for x in (info.get("earningsTimestampStart"), info.get("earningsTimestamp"))
        if earnings.positive(x) and x < 253402300800
    ]
    future = [d for d in dates if today <= d <= today + timedelta(days=180)]
    return min(future).isoformat() if future else None


async def optional(request):
    try:
        return await request
    except HTTPException:
        return None


@lru_cache(maxsize=1)
def bundled_ciks():
    data = json.loads(Path(__file__).with_name("sp500.json").read_text(encoding="utf8"))
    return {row["symbol"]: row["issuer"] for row in data["members"]}


async def profile(symbol, cik=None):
    cik = cik or bundled_ciks().get(symbol)
    async def load():
        info, prices, votes, eps, sec_growth = await asyncio.gather(
            optional(earnings.quote_info(symbol)),
            optional(history(symbol)),
            optional(earnings.ratings(symbol)),
            optional(
                cached(
                    ("last-eps", symbol),
                    3600,
                    lambda: earnings.provider_call(lambda: last_eps(symbol)),
                )
            ),
            optional(sec_revenue.growth(cik)) if cik else asyncio.sleep(0, result=None),
        )
        if not info and not prices:
            raise HTTPException(503, "No quotes available for this ticker.")
        info = info or {}
        target = earnings.target_snapshot(symbol, info)
        calc = (
            await run_in_threadpool(analyze, prices["rows"], "1mo") if prices else None
        )
        trend = calc.indicators.trend if calc else "Unavailable"
        momentum = calc.indicators.momentum if calc else "Unavailable"
        buy, hold, sell = (votes.buy, votes.hold, votes.sell) if votes else (0, 0, 0)
        surprise, quarter = eps or (None, None)
        # Use EDGAR for S&P 500 issuers; retain the old source for other symbols.
        growth = sec_growth if cik else num(info.get("revenueGrowth"))
        if not cik and growth is not None:
            growth *= 100
        upside = target.average.changePct if target.average else None
        score, weight, parts = grade(
            trend, momentum, buy, hold, sell, surprise, growth, upside
        )
        return Profile(
            capitalization=capitalization(info),
            symbol=symbol,
            name=info.get("longName") or (prices or {}).get("name") or symbol,
            currency=target.currency,
            price=target.current,
            quoted=target.quotedAt,
            fetched=stamp(),
            session=calc.bars[-1].date if calc else None,
            daily=calc.percent if calc else None,
            rsi=calc.indicators.rsi if calc else None,
            trend=trend,
            momentum=momentum,
            rating=votes.rating if votes else None,
            analysts=buy + hold + sell,
            target=target.average.price if target.average else None,
            upside=upside,
            surprise=surprise,
            quarter=quarter,
            growth=growth,
            upcoming=next_report(info, datetime.now(earnings.NY).date()),
            estimated=info.get("isEarningsDateEstimate") is not False,
            score=score,
            coverage=weight,
            parts=parts,
        )

    return await cached(("profile", symbol, cik), 900, load)


class Market(BaseModel):
    marketCap: float | None = None
    symbol: str
    name: str
    date: str
    currency: str
    price: float
    day: float | None
    week: float | None
    month: float | None
    relativeVolume: float | None
    nearHigh: bool
    nearLow: bool


def market_data(symbol, data):
    rows = [r for r in data["rows"] if earnings.positive(r["close"])]
    if not rows:
        raise HTTPException(404, "No completed sessions.")
    last = rows[-1]
    price = last["close"]

    def change(offset):
        return (
            100 * (price / rows[-offset - 1]["close"] - 1)
            if len(rows) > offset
            else None
        )

    volumes = [r["volume"] for r in rows[-21:-1] if r["volume"] is not None]
    avg = sum(volumes) / 20 if len(volumes) == 20 else 0
    cutoff = (
        (datetime.fromisoformat(last["date"]) - timedelta(weeks=52)).date().isoformat()
    )
    year = [r for r in rows if r["date"] > cutoff]
    high = max((r["high"] for r in year if r["high"]), default=None)
    low = min((r["low"] for r in year if r["low"]), default=None)
    return Market(
        symbol=symbol,
        name=data["name"],
        date=last["date"],
        currency=data["currency"],
        price=price,
        day=change(1),
        week=change(5),
        month=change(21),
        relativeVolume=last["volume"] / avg
        if avg and last["volume"] is not None
        else None,
        nearHigh=bool(high and price >= high * 0.98 and rows[0]["date"] <= cutoff),
        nearLow=bool(low and price <= low * 1.02 and rows[0]["date"] <= cutoff),
    )


async def market(symbol):
    return market_data(symbol, await history(symbol))

