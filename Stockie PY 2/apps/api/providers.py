"""Read-only personal research connectors. No provider credentials go to the browser."""

import asyncio
import os
from collections import OrderedDict
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import monotonic, time
from urllib.parse import quote, urlsplit
from xml.etree.ElementTree import ParseError
from zoneinfo import ZoneInfo

import httpx
from analytics import growth, num
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from fastapi import HTTPException

YAHOO = "https://query1.finance.yahoo.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/132.0.0.0 Safari/537.36"
}
cache = OrderedDict()
pending = {}
last_limit = 0.0


def stamp(t=None):
    return datetime.fromtimestamp(t or time(), UTC).isoformat()


async def cached(key, ttl, load):
    if key in cache and cache[key][0] > monotonic():
        return cache[key][1]

    async def fill():
        try:
            async with asyncio.timeout(12):
                result = await load()
            cache[key] = (monotonic() + ttl, result)
            cache.move_to_end(key)
            if len(cache) > 384:
                cache.popitem(last=False)
            return result
        except HTTPException as exc:
            global last_limit
            if exc.status_code == 429:
                last_limit = monotonic()
            raise
        except (
            httpx.HTTPError,
            TimeoutError,
            ValueError,
            LookupError,
            TypeError,
            AttributeError,
            ParseError,
            DefusedXmlException,
        ):
            raise HTTPException(
                503, "The provider is unavailable. Try again shortly."
            ) from None
        finally:
            pending.pop(key, None)

    if key not in pending:
        pending[key] = asyncio.create_task(fill())
    return await asyncio.shield(pending[key])


async def fetch(url, params=None):
    async with httpx.AsyncClient(
        timeout=8, headers=HEADERS, follow_redirects=True
    ) as client:
        response = await client.get(url, params=params)
        if response.status_code == 429:
            raise HTTPException(
                429, "Data request limit reached. Please retry in a minute."
            )
        if response.status_code == 404:
            raise HTTPException(
                404, "No matching data. Check the ticker or try another symbol."
            )
        response.raise_for_status()
        return response


def prices(data):
    if not data.get("timestamp"):
        raise HTTPException(404, "No daily history for this symbol.")
    meta = data["meta"]
    zone = ZoneInfo(meta["exchangeTimezoneName"])
    now = datetime.now(zone)
    end = meta.get("currentTradingPeriod", {}).get("regular", {}).get("end")
    q = data["indicators"]["quote"][0]
    adjusted = data["indicators"].get("adjclose", [{}])[0].get("adjclose")
    rows = []
    for i, t in enumerate(data["timestamp"]):
        session = datetime.fromtimestamp(t, zone).date()
        if session >= now.date() and (not end or end > now.timestamp()):
            continue
        close = q["close"][i]
        adj = adjusted[i] if adjusted is not None else close
        ratio = adj / close if close and adj else None

        def scale(value, ratio=ratio):
            return ratio * value if ratio and value is not None else None

        rows.append(
            {
                "date": session.isoformat(),
                "close": adj,
                "volume": q["volume"][i],
                "high": scale(q["high"][i]),
                "low": scale(q["low"][i]),
            }
        )
    if not rows:
        raise HTTPException(404, "There are no completed sessions yet.")
    return {
        "name": meta.get("longName") or meta.get("shortName") or meta["symbol"],
        "currency": meta.get("currency", ""),
        "exchange": meta.get("fullExchangeName", ""),
        "zone": zone.key,
        "adjusted": adjusted is not None,
        "rows": rows,
        "fetched": stamp(),
    }


async def history(symbol, extended=False):
    async def load():
        url = YAHOO + "/v8/finance/chart/" + quote(symbol, safe="")
        # Keep an extra year for moving averages at the beginning of the chart.
        r = await fetch(
            url,
            {
                "interval": "1d",
                "period1": int(time()) - 86400 * (4050 if extended else 760),
                "period2": int(time()),
                "includeAdjustedClose": "true",
            },
        )
        return prices(r.json()["chart"]["result"][0])

    return await cached(("prices", symbol, extended), 900, load)


async def annual(symbol):
    async def load():
        url = (
            YAHOO
            + "/ws/fundamentals-timeseries/v1/finance/timeseries/"
            + quote(symbol, safe="")
        )
        fields = {"annualTotalRevenue": "revenue", "annualNetIncome": "income"}
        r = await fetch(
            url,
            {
                "type": ",".join(fields),
                "period1": int(time()) - 86400 * 2200,
                "period2": int(time()),
            },
        )
        rows = {}
        for series in r.json()["timeseries"]["result"] or []:
            for key, name in fields.items():
                for item in series.get(key, []):
                    if not item:
                        continue
                    day = item["asOfDate"]
                    currency = item.get("currencyCode", "")
                    row = rows.setdefault(
                        day,
                        {
                            "date": day,
                            "currency": currency,
                            "income": None,
                            "revenue": None,
                        },
                    )
                    if currency == row["currency"]:
                        row[name] = num(item["reportedValue"]["raw"])
        return {
            "reports": growth(rows.values()),
            "fetched": stamp(),
            "source": "Yahoo Finance",
        }

    return await cached(("annual", symbol), 21600, load)


async def search(query):
    async def load():
        response = await fetch(
            YAHOO + "/v1/finance/search",
            {"q": query, "quotesCount": 7, "newsCount": 12},
        )
        return response.json()

    return await cached(("search", query), 300, load)


def link_ok(link):
    try:
        u = urlsplit(link)
        return (
            u.scheme == "https"
            and bool(u.hostname)
            and not u.username
            and not any(c.isspace() for c in link)
        )
    except ValueError:
        return False


async def reuters_news():
    """Read only Reuters-attributed market links from the Google News RSS index."""
    response = await fetch(
        "https://news.google.com/rss/search",
        {
            "q": "site:reuters.com (markets OR stocks OR economy OR business) when:7d",
            "hl": "en-US",
            "gl": "US",
            "ceid": "US:en",
        },
    )
    root = ElementTree.fromstring(response.content)
    if root.find("channel") is None:
        raise ValueError("Unexpected news feed format")
    stories = []
    for entry in root.findall("./channel/item"):
        source = entry.find("source")
        if source is None or (source.text or "").strip().casefold() != "reuters":
            continue
        if source.get("url", "").rstrip("/") not in {
            "https://www.reuters.com",
            "https://reuters.com",
        }:
            continue
        url = (entry.findtext("link") or "").strip()
        title = (
            (entry.findtext("title") or "").strip().removesuffix(" - Reuters").strip()
        )
        if not title or not link_ok(url):
            continue
        link = urlsplit(url)
        if link.netloc != "news.google.com" or not link.path.startswith(
            "/rss/articles/"
        ):
            continue
        try:
            published = parsedate_to_datetime(entry.findtext("pubDate") or "")
            when = published.astimezone(UTC).isoformat() if published.tzinfo else None
        except (TypeError, ValueError, OverflowError):
            when = None
        stories.append(
            {
                "title": title,
                "url": url,
                "publisher": "Reuters via Google News",
                "date": when,
            }
        )
    stories.sort(key=lambda item: item["date"] or "", reverse=True)
    seen = set()
    unique = []
    for story in stories:
        title_key = story["title"].casefold()
        if title_key in seen or story["url"] in seen:
            continue
        seen.update((title_key, story["url"]))
        unique.append(story)
        if len(unique) == 18:
            break
    return unique


async def headlines(source, symbol):
    async def load():
        items = []
        if source == "Yahoo Finance":
            data = await search(symbol or "stock market")
            for n in data.get("news", []):
                items.append(
                    {
                        "title": n["title"],
                        "url": n["link"],
                        "publisher": n.get("publisher") or source,
                        "date": stamp(n["providerPublishTime"])
                        if n.get("providerPublishTime")
                        else None,
                    }
                )
        elif source == "Reuters" and not os.environ.get("REUTERS_RSS_URL"):
            items = await reuters_news()
        else:
            url = (
                "https://www.federalreserve.gov/feeds/press_all.xml"
                if source == "Federal Reserve"
                else os.environ.get("REUTERS_RSS_URL")
            )
            if not url or not link_ok(url):
                return {
                    "source": source,
                    "status": "Not configured",
                    "items": [],
                    "fetched": stamp(),
                }
            root = ElementTree.fromstring((await fetch(url)).content)
            for n in root.findall(".//item")[:18]:
                pub = n.findtext("pubDate")
                try:
                    when = parsedate_to_datetime(pub).isoformat() if pub else None
                except (TypeError, ValueError):
                    when = None
                items.append(
                    {
                        "title": n.findtext("title"),
                        "url": n.findtext("link"),
                        "publisher": source,
                        "date": when,
                    }
                )
        unique = {
            i["url"]: i for i in items if i["title"] and i["url"] and link_ok(i["url"])
        }
        return {
            "source": source,
            "status": "Available" if unique else "Empty",
            "items": list(unique.values()),
            "fetched": stamp(),
        }

    try:
        return await cached(
            ("feed", source, symbol if source == "Yahoo Finance" else ""), 600, load
        )
    except HTTPException:
        return {
            "source": source,
            "status": "Unavailable",
            "items": [],
            "fetched": stamp(),
        }
