from unittest import TestCase, IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import research


class SecProfileTests(IsolatedAsyncioTestCase):
    async def test_sp500_growth_uses_sec_and_does_not_substitute_yahoo(self):
        async def uncached(key, ttl, load):
            return await load()

        with (
            patch.object(research, "cached", side_effect=uncached),
            patch.object(research.earnings, "quote_info", AsyncMock(return_value={"revenueGrowth": 0.99})),
            patch.object(research, "history", AsyncMock(return_value=None)),
            patch.object(research.earnings, "ratings", AsyncMock(return_value=None)),
            patch.object(research.earnings, "provider_call", AsyncMock(return_value=None)),
            patch.object(research.sec_revenue, "growth", AsyncMock(side_effect=[12.5, None])) as sec,
        ):
            self.assertEqual((await research.profile("AAPL", cik="320193")).growth, 12.5)
            self.assertIsNone((await research.profile("AAPL", cik="320193")).growth)
            self.assertEqual(sec.await_count, 2)


class ScoreTests(TestCase):
    def test_bounds(self):
        self.assertEqual(
            research.grade("Above", "Above", 9, 0, 0, 90, 20, 50)[:2], (100, 100)
        )
        self.assertEqual(
            research.grade("Below", "Below", 0, 0, 7, -15, -25, -80)[:2], (0, 100)
        )
        self.assertEqual(
            research.grade("Equal", "Equal", 0, 2, 0, 0, 0, 0)[:2], (50, 100)
        )

    def test_coverage(self):
        self.assertEqual(
            research.grade("Above", "Below", 0, 0, 0, 0, 0, None)[:2], (50, 65)
        )
        self.assertEqual(
            research.grade("Unavailable", "Above", 0, 0, 0, None, None, 7)[:2],
            (None, 15),
        )
        self.assertEqual(
            research.grade("Above", "Above", 0, 0, 1, None, None, 0)[:2], (54.2, 60)
        )


class MarketTests(TestCase):
    def test_market(self):
        from datetime import date, timedelta

        rows = [
            {
                "date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(),
                "close": 100,
                "high": 101,
                "low": 99,
                "volume": 500,
            }
            for i in range(400)
        ]
        rows[-1].update(close=120, high=121, volume=1300)
        data = research.market_data(
            "EX", {"currency": "USD", "name": "Example", "rows": rows}
        )
        self.assertAlmostEqual(data.week, 20)
        self.assertAlmostEqual(data.month, 20)
        self.assertAlmostEqual(data.relativeVolume, 2.6)
        self.assertTrue(data.nearHigh)
        self.assertFalse(data.nearLow)
        self.assertIsNone(
            research.market_data(
                "EX", {"currency": "USD", "name": "Example", "rows": rows[-3:]}
            ).month
        )

