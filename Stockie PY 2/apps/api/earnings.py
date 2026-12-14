"""US earnings calendar, reported EPS surprises and current analyst votes."""

import asyncio
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from analytics import num
from curl_cffi.requests.exceptions import RequestException
from fastapi import HTTPException
from providers import cached, stamp
from pydantic import BaseModel
from yfinance.exceptions import YFException, YFRateLimitError

NY = ZoneInfo("America/New_York")
WEEK = timedelta(days=7)
# Bound synchronous provider calls even if an upstream request outlives its waiter.
pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="earnings")


class Event(BaseModel):
    symbol: str
    company: str
    date: str
    timing: str
    quarter: str | None
    estimate: float | None
    actual: float | None
    surprise: float | None
    cap: float | None


class Calendar(BaseModel):
    start: str
    fetched: str
    events: list[Event]
    limited: bool


class Highlights(BaseModel):
    start: str
    end: str
    hot: list[Event]
    cold: list[Event]
    limited: bool


class Votes(BaseModel):
    symbol: str
    fetched: str
    rating: str | None
    buy: int
    hold: int
    sell: int


class Target(BaseModel):
    price: float
    changePct: float | None


class PriceTargets(BaseModel):
    symbol: str
    fetched: str
    currency: str | None
    current: float | None
    quotedAt: str | None
    low: Target | None
    average: Target | None
    high: Target | None


def positive(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def target_snapshot(symbol, info):
    # Use the quote's trading unit, not the financial statements' currency.
    current = positive(info.get("regularMarketPrice"))
    timestamp = positive(info.get("regularMarketTime"))
    quoted = None
    if current and timestamp and timestamp < 253402300800:
        quoted = datetime.fromtimestamp(timestamp, UTC).isoformat()
    if current is None:
        current = positive(info.get("currentPrice"))

    def target(field):
        price = positive(info.get(field))
        if price is None:
            return None
        change = 100 * (price - current) / current if current else None
        return Target(price=price, changePct=num(change))

    return PriceTargets(
        symbol=symbol,
        fetched=stamp(),
        currency=info.get("currency") or None,
        current=current,
        quotedAt=quoted,
        low=target("targetLowPrice"),
        average=target("targetMeanPrice"),
        high=target("targetHighPrice"),
    )


async def quote_info(symbol):
    async def load():
        info = await provider_call(lambda: yf.Ticker(symbol).get_info())
        if not info:
            raise HTTPException(503, "Price target data is temporarily unavailable.")
        return info

    return await cached(("quote-info", symbol), 60, load)


async def price_targets(symbol):
    async def load():
        return target_snapshot(symbol, await quote_info(symbol))

    return await cached(("price-targets", symbol), 60, load)


def event_from_row(symbol, row):
    value = row["Event Start Date"]
    if pd.isna(value) or not re.fullmatch(r"[A-Z0-9][A-Z0-9.=_-]{0,19}", str(symbol)):
        return None
    instant = pd.Timestamp(value)
    et = instant.tz_convert(NY) if instant.tzinfo else instant
    code = row.get("Timing")
    timing = {"BMO": "Before open", "AMC": "After close"}.get(code, "Time TBD")
    # Unknown times can be midnight placeholders. Keep the provider's calendar day.
    report_day = instant.date() if code == "TNS" else et.date()
    if code == "TAS":
        timing = et.strftime("%I:%M %p").lstrip("0")
    quarter = re.search(r"Q[1-4] \d{4}", str(row.get("Event Name")))
    actual = num(row.get("Reported EPS"))
    estimate = num(row.get("EPS Estimate"))
    surprise = num(row.get("Surprise(%)")) if actual is not None and estimate else None
    return Event(
        symbol=symbol,
        company=str(row.get("Company") or symbol),
        date=report_day.isoformat(),
        timing=timing,
        quarter=quarter.group() if quarter else None,
        estimate=estimate,
        actual=actual,
        surprise=surprise,
        cap=num(row.get("Marketcap")),
    )


def timeline_key(item):
    if item.timing == "Before open":
        minute = 0
    elif item.timing == "After close":
        minute = 16 * 60
    elif item.timing == "Time TBD":
        minute = 1440
    else:
        t = datetime.strptime(item.timing, "%I:%M %p")
        minute = t.hour * 60 + t.minute
    return item.date, minute, -(item.cap or 0), item.symbol


def load_calendar(start):
    # Include one extra UTC date so late Sunday reports are not dropped.
    stop = start + WEEK
    source = yf.Calendars(
        start=start.isoformat(), end=(stop + timedelta(days=1)).isoformat()
    )
    unique = {}
    limited = True
    for offset in range(0, 500, 100):
        frame = source.get_earnings_calendar(
            filter_most_active=False, limit=100, offset=offset
        )
        for symbol, row in frame.iterrows():
            item = event_from_row(symbol, row)
            if item and start.isoformat() <= item.date < stop.isoformat():
                key = item.symbol, item.date
                if key not in unique or item.actual is not None:
                    unique[key] = item
        if len(frame) < 100:
            limited = False
            break
    return Calendar(
        start=start.isoformat(),
        fetched=stamp(),
        events=sorted(unique.values(), key=timeline_key),
        limited=limited,
    )


def votes(symbol, frame):
    counts = {"Buy": 0, "Hold": 0, "Sell": 0}
    if frame is not None and not frame.empty:
        current = frame.loc[frame.period == "0m"]
        keys = ["strongBuy", "buy", "hold", "sell", "strongSell"]
        if not current.empty:
            values = [num(current.iloc[0].get(k)) for k in keys]
            if all(v is not None and v >= 0 and v.is_integer() for v in values):
                sb, b, h, s, ss = map(int, values)
                counts = {"Buy": sb + b, "Hold": h, "Sell": s + ss}
    maximum = max(counts.values())
    leaders = [label for label, value in counts.items() if value == maximum]
    rating = None if not maximum else leaders[0] if len(leaders) == 1 else "Mixed"
    return Votes(
        symbol=symbol,
        fetched=stamp(),
        rating=rating,
        buy=counts["Buy"],
        hold=counts["Hold"],
        sell=counts["Sell"],
    )


async def provider_call(fn):
    try:
        return await asyncio.get_running_loop().run_in_executor(pool, fn)
    except YFRateLimitError:
        raise HTTPException(
            429, "Yahoo Finance is rate limiting requests. Try again later."
        ) from None
    except (YFException, RequestException, OSError, RuntimeError):
        raise HTTPException(503, "Earnings data is temporarily unavailable.") from None


async def calendar(start):
    return await cached(
        ("earnings", start), 900, lambda: provider_call(lambda: load_calendar(start))
    )


async def ratings(symbol):
    return await cached(
        ("ratings", symbol),
        21600,
        lambda: provider_call(lambda: votes(symbol, yf.Ticker(symbol).recommendations)),
    )


def highlights(data):
    ranked = sorted(
        (
            e
            for e in data.events
            if e.surprise is not None and (e.cap or 0) >= 1_000_000_000
        ),
        key=lambda item: item.surprise,
    )
    return Highlights(
        start=data.start,
        end=(date.fromisoformat(data.start) + timedelta(days=6)).isoformat(),
        hot=[e for e in reversed(ranked) if e.surprise > 0][:3],
        cold=[e for e in ranked if e.surprise < 0][:3],
        limited=data.limited,
    )
