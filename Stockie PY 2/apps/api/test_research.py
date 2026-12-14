from unittest import TestCase

import research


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
