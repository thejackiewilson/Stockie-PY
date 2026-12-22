"""Shared, bounded refresh of the S&P 500 for the local research desk."""

import asyncio
import csv
import logging
from collections import Counter
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from time import monotonic
from typing import Literal

import providers
import research
from fastapi import HTTPException
from pydantic import AwareDatetime, BaseModel, Field, model_validator

SOURCE = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
CACHE = Path(__file__).resolve().parents[2] / ".index-cache"
BUNDLE = Path(__file__).with_name("sp500.json")
TTL = timedelta(hours=4)
log = logging.getLogger(__name__)


class Member(BaseModel):
    symbol: str = Field(pattern=r"^[A-Z]{1,6}(-[A-Z])?$")
    name: str = Field(min_length=1, max_length=150)
    sector: str = Field(min_length=1, max_length=64)
    issuer: str = Field(pattern=r"^[0-9]+$")


class Roster(BaseModel):
    checked: AwareDatetime
    members: list[Member]

    @model_validator(mode="after")
    def valid(self):
        symbols = {m.symbol for m in self.members}
        if (
            not 500 <= len(symbols) <= 515
            or len(symbols) != len(self.members)
            or len({m.issuer for m in self.members}) != 500
            or len({m.sector for m in self.members}) != 11
        ):
            raise ValueError("Incomplete or invalid constituent list")
        return self


def parse_roster(text):
    rows = csv.DictReader(StringIO(text.lstrip("\ufeff")))
    return Roster(
        checked=datetime.now(UTC),
        members=[
            Member(
                symbol=r["Symbol"].strip().replace(".", "-"),
                name=r["Security"].strip(),
                sector=r["GICS Sector"].strip(),
                issuer=str(int(r["CIK"])),
            )
            for r in rows
        ],
    )


class Entry(BaseModel):
    updated: AwareDatetime
    issuer: str
    market: research.Market | None = None
    profile: research.Profile | None = None


class Snapshot(BaseModel):
    roster: Roster
    entries: dict[str, Entry] = {}


class IndexView(Roster):
    values: dict[str, research.Market | research.Profile]
    refreshing: bool
    remaining: int
    stale: int
    oldest: datetime | None
    limited: bool


def read_cache():
    roster = Roster.model_validate_json(BUNDLE.read_bytes())
    try:
        state = Snapshot.model_validate_json((CACHE / "snapshot.json").read_bytes())
        if state.roster.checked < roster.checked:
            state.roster = roster
        return state
    except (ValueError, OSError):
        return Snapshot(roster=roster)


def persist(state):
    try:
        CACHE.mkdir(exist_ok=True)
        tmp = CACHE / "snapshot.tmp"
        tmp.write_text(state.model_dump_json(), encoding="utf8")
        tmp.replace(CACHE / "snapshot.json")
    except OSError:
        log.warning("Could not save S&P 500 cache", exc_info=True)


class Index:
    def __init__(self, state):
        self.state = state
        self.task = None
        self.retry_at = 0
        self.remaining = 0
        self.limited = False
        self.check_at = 0

    def entry(self, m):
        e = self.state.entries.get(m.symbol)
        return e if e and e.issuer == m.issuer else None

    def due(self):
        cutoff = datetime.now(UTC) - TTL
        return sorted(
            (
                m
                for m in self.state.roster.members
                if (e := self.entry(m)) is None
                or e.updated < cutoff
                or not e.market
                or not e.profile
                or e.profile.capitalization is None
            ),
            key=lambda m: self.entry(m) is not None,
        )

    def roster_due(self):
        return monotonic() >= self.check_at and datetime.now(
            UTC
        ) - self.state.roster.checked > timedelta(days=1)

    async def refresh(self):
        if self.roster_due():
            self.check_at = monotonic() + 3600
            try:
                roster = parse_roster((await providers.fetch(SOURCE)).text)
                self.state.roster = roster
                self.state.entries = {
                    m.symbol: self.entry(m) for m in roster.members if self.entry(m)
                }
            except Exception:
                log.warning("Using last validated S&P 500 membership", exc_info=True)
        pending = self.due()
        self.remaining = len(pending)
        queue = iter(pending)
        start = monotonic()
        self.limited = False
        failures = 0

        async def worker():
            nonlocal failures
            while failures < 8 and not self.limited:
                m = next(queue, None)
                if m is None:
                    break
                try:
                    # Both computations share the same cached price history.
                    profile, market = await asyncio.gather(
                        research.profile(m.symbol, cik=m.issuer),
                        research.market(m.symbol),
                        return_exceptions=True,
                    )
                    for result in (profile, market):
                        if isinstance(result, Exception) and not isinstance(
                            result, HTTPException
                        ):
                            log.warning(
                                "Index data error for %s", m.symbol, exc_info=result
                            )
                    self.limited = providers.last_limit >= start
                    entry = Entry(
                        issuer=m.issuer,
                        updated=datetime.now(UTC),
                        market=market if isinstance(market, research.Market) else None,
                        profile=profile
                        if isinstance(profile, research.Profile)
                        else None,
                    )
                    old = self.entry(m)
                    if entry.market and entry.profile and not self.limited:
                        self.state.entries[m.symbol] = entry
                        failures = 0
                    else:
                        failures += 1
                        if not old and (entry.market or entry.profile):
                            self.state.entries[m.symbol] = entry
                        elif old:
                            old.market = old.market or entry.market
                            old.profile = old.profile or entry.profile
                finally:
                    self.remaining -= 1
                    if self.remaining and self.remaining % 25 == 0:
                        persist(self.state)
                await asyncio.sleep(0.2)

        try:
            await asyncio.gather(*(worker() for _ in range(3)))
        finally:
            persist(self.state)
            self.retry_at = monotonic() + (1800 if self.limited else 900)
            self.remaining = 0

    def market_values(self, rows):
        # For dual listings the issuer-wide figure would count the company twice.
        classes = Counter(m.issuer for m in self.state.roster.members)
        values = {}
        for symbol, entry in rows.items():
            cap = entry.profile.capitalization if entry.profile else None
            size = None
            if cap:
                size = cap.shareClass if classes[entry.issuer] > 1 else cap.company
            values[symbol] = entry.market.model_copy(update={"marketCap": size})
        return values

    def view(self, view: Literal["market", "profile"]):
        if (not self.task or self.task.done()) and monotonic() >= self.retry_at:
            pending = self.due()
            if pending or self.roster_due():
                self.remaining = len(pending)
                self.task = asyncio.create_task(self.refresh())
        roster = self.state.roster
        rows = {
            m.symbol: e
            for m in roster.members
            if (e := self.entry(m)) and getattr(e, view)
        }
        cutoff = datetime.now(UTC) - TTL
        return IndexView(
            checked=roster.checked,
            members=roster.members,
            values=self.market_values(rows)
            if view == "market"
            else {s: e.profile for s, e in rows.items()},
            refreshing=bool(self.task and not self.task.done()),
            remaining=self.remaining,
            stale=sum(e.updated < cutoff for e in rows.values()),
            oldest=min((e.updated for e in rows.values()), default=None),
            limited=self.limited,
        )


index = Index(read_cache())

if __name__ == "__main__":

    async def warm():
        task = asyncio.create_task(index.refresh())
        while not task.done():
            await asyncio.wait([task], timeout=15)
            print(
                len(index.state.entries),
                "cached,",
                index.remaining,
                "remaining, limited:",
                index.limited,
                flush=True,
            )
        await task

    asyncio.run(warm())

