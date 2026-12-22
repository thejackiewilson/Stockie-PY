"""Quarterly revenue growth from SEC EDGAR company facts."""

import asyncio
import os
from time import monotonic

import httpx

from providers import cached

from sec_calculations import quarterly_growth

_rate_lock = asyncio.Lock()
_last_request = 0.0


async def growth(cik):
    """Return growth, or None when SEC data or the identifying header is absent."""
    agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not agent or not str(cik).isdigit():
        return None

    async def load():
        global _last_request
        async with _rate_lock:
            delay = 0.3 - (monotonic() - _last_request)
            if delay > 0:
                await asyncio.sleep(delay)
            _last_request = monotonic()
        async with httpx.AsyncClient(timeout=8, headers={"User-Agent": agent, "Accept-Encoding": "gzip, deflate"}) as client:
            response = await client.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json")
            response.raise_for_status()
            return quarterly_growth(response.json())

    return await cached(("sec-growth", str(cik)), 21600, load)

