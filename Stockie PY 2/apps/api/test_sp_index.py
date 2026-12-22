import csv
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import sp_index as sp
from fastapi import HTTPException


class IndexTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.roster = sp.Roster.model_validate_json(sp.BUNDLE.read_bytes())
        self.roster.checked = datetime.now(UTC)
        self.state = sp.Snapshot(roster=self.roster)
        self.index = sp.Index(self.state)
        self.member = self.roster.members[0]

    def test_roster(self):
        data = StringIO()
        writer = csv.writer(data)
        writer.writerow(["Symbol", "Security", "GICS Sector", "CIK"])
        for m in self.roster.members:
            writer.writerow([m.symbol.replace("-", "."), m.name, m.sector, m.issuer])
        roster = sp.parse_roster(data.getvalue())
        self.assertEqual(roster.members, self.roster.members)
        symbols = {m.symbol: m.issuer for m in roster.members}
        self.assertEqual(len(symbols), 503)
        self.assertEqual(len(set(symbols.values())), 500)
        self.assertEqual(symbols["GOOG"], symbols["GOOGL"])
        self.assertTrue({"BRK-B", "BF-B", "CMI"} <= symbols.keys())
        with self.assertRaises(ValueError):
            sp.parse_roster(data.getvalue().rsplit("\n", 2)[0])
        with self.assertRaises(ValueError):
            sp.parse_roster(data.getvalue() + data.getvalue().splitlines()[1])

    def test_cache_and_ticker_reuse(self):
        m = self.member
        self.state.entries[m.symbol] = sp.Entry(
            issuer=m.issuer, updated=datetime.now(UTC)
        )
        with TemporaryDirectory() as folder, patch.object(sp, "CACHE", Path(folder)):
            sp.persist(self.state)
            self.assertEqual(sp.read_cache().entries, self.state.entries)
            (Path(folder) / "snapshot.json").write_text("bad")
            self.assertEqual(sp.read_cache().entries, {})
        self.state.entries[m.symbol].issuer = "123"
        self.assertIsNone(self.index.entry(m))

    async def test_shared_refresh_and_stale_fallback(self):
        m = self.member
        quote = sp.research.Market(
            symbol=m.symbol,
            name=m.name,
            currency="USD",
            date="2026-01-02",
            price=10,
            day=0,
            week=None,
            month=None,
            nearHigh=False,
            nearLow=False,
            relativeVolume=None,
        )
        self.state.entries[m.symbol] = sp.Entry(
            issuer=m.issuer, updated=datetime.now(UTC) - timedelta(days=1), market=quote
        )
        unavailable = AsyncMock(side_effect=HTTPException(503, "offline"))
        with (
            patch.object(sp, "persist"),
            patch.object(self.index, "due", return_value=[m]),
            patch.object(sp.research, "market", unavailable),
            patch.object(sp.research, "profile", unavailable),
        ):
            first = self.index.view("market")
            task = self.index.task
            second = self.index.view("profile")
            self.assertIs(task, self.index.task)
            self.assertEqual(first.remaining, 1)
            self.assertEqual(second.values, {})
            self.assertEqual(len(second.members), 503)
            await task
            latest = self.index.view("market")
            self.assertEqual(latest.stale, 1)
            self.assertEqual(latest.values[m.symbol], quote)
            self.assertFalse(latest.refreshing)
            self.assertEqual(unavailable.await_count, 2)

    async def test_sec_growth_refresh_does_not_depend_on_yahoo(self):
        with (
            patch.object(sp, "persist"),
            patch.object(sp.sec_revenue, "growth", AsyncMock(return_value=12.5)),
        ):
            self.index.limited = True
            await self.index.refresh_sec_growth([self.member])
        entry = self.index.entry(self.member)
        self.assertIsNotNone(entry.sec_updated)
        profile = self.index.profile_value(self.member, entry)
        self.assertEqual(profile.growth, 12.5)
        self.assertEqual(profile.coverage, 20)
        self.assertIsNone(profile.rsi)
        self.assertIsNone(profile.score)

    async def test_sec_growth_overlays_existing_profile(self):
        _, _, parts = sp.research.grade("Above", "Above", 0, 0, 0, None, None, None)
        profile = sp.research.Profile.model_construct(
            symbol=self.member.symbol, growth=None, score=None, coverage=25, parts=parts
        )
        entry = sp.Entry(issuer=self.member.issuer, updated=datetime.now(UTC), profile=profile,
                         sec_growth=20, sec_updated=datetime.now(UTC))
        combined = self.index.profile_value(self.member, entry)
        self.assertEqual(combined.growth, 20)
        self.assertEqual(combined.coverage, 45)
        self.assertIsNone(combined.score)

    def test_company_and_class_sizes(self):
        data = {
            "currency": "USD",
            "marketCap": 1200,
            "sharesOutstanding": 75,
            "regularMarketPrice": 10,
        }
        cap = sp.research.capitalization(data)
        rows = {}
        for m in self.roster.members:
            if m.symbol in {"AAPL", "GOOG", "GOOGL"}:
                rows[m.symbol] = sp.Entry(
                    updated=datetime.now(UTC),
                    issuer=m.issuer,
                    profile=sp.research.Profile.model_construct(capitalization=cap),
                    market=sp.research.Market.model_construct(symbol=m.symbol),
                )
        sized = self.index.market_values(rows)
        self.assertEqual(sized["AAPL"].marketCap, 1200)
        self.assertEqual(sized["GOOG"].marketCap, 750)
        self.assertEqual(
            self.index.market_values({"GOOGL": rows["GOOGL"]})["GOOGL"].marketCap, 750
        )
        self.assertIsNone(rows["GOOG"].market.marketCap)

    def test_unusable_caps(self):
        for invalid in (None, False, 0, -1, float("inf"), float("nan")):
            cap = sp.research.capitalization(
                {
                    "currency": "USD",
                    "marketCap": invalid,
                    "sharesOutstanding": invalid,
                    "regularMarketPrice": 10,
                }
            )
            self.assertIsNone(cap.company)
            self.assertIsNone(cap.shareClass)
        self.assertIsNone(
            sp.research.capitalization({"currency": "EUR", "marketCap": 100}).company
        )

