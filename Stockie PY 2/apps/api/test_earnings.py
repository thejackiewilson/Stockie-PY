from datetime import date
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import earnings
import httpx
import pandas as pd
from main import app


def event(symbol="TEST", **kwargs):
    row = {
        "Company": "Example",
        "Timing": "TAS",
        "Event Start Date": "2026-12-15T00:30:00Z",
        "Event Name": "Q2 2027 Earnings Announcement",
        "EPS Estimate": 2.0,
        "Reported EPS": 2.5,
        "Surprise(%)": 25.0,
        "Marketcap": 1e10,
    }
    return earnings.event_from_row(symbol, {**row, **kwargs})


def vote_row(**kwargs):
    return {
        "period": "0m",
        "strongBuy": 2,
        "buy": 3,
        "hold": 4,
        "sell": 1,
        "strongSell": 0,
        **kwargs,
    }


class CalendarTests(TestCase):
    def test_zone_and_unknown(self):
        self.assertEqual((event().date, event().timing), ("2026-12-14", "7:30 PM"))
        self.assertEqual(event().quarter, "Q2 2027")
        self.assertEqual(event(Timing="TNS").date, "2026-12-15")
        self.assertEqual(event(Timing="TNS").timing, "Time TBD")
        self.assertIsNone(event(**{"Reported EPS": float("nan")}).surprise)
        self.assertIsNone(event(**{"EPS Estimate": 0}).surprise)

    def test_calendar_pagination_and_bounds(self):
        rows = [
            {
                "Company": "Example",
                "Event Start Date": "2026-12-17T21:00:00Z",
                "Timing": "AMC",
            }
        ] * 100
        first = pd.DataFrame(rows, index=["A"] * 100)
        last = pd.DataFrame(
            [dict(rows[0], Timing="BMO"), {"Event Start Date": "2026-12-21T15:00:00Z"}],
            index=["B", "OUTSIDE"],
        )
        with patch("earnings.yf.Calendars") as factory:
            fetch = factory.return_value.get_earnings_calendar
            fetch.side_effect = [first, last]
            week = earnings.load_calendar(date(2026, 12, 14))
            self.assertEqual([e.symbol for e in week.events], ["B", "A"])
            self.assertEqual(fetch.call_args.kwargs["offset"], 100)
            self.assertFalse(week.limited)

    def test_separate_beats_and_misses(self):
        results = earnings.Calendar(
            start="2026-12-08",
            fetched="now",
            limited=False,
            events=[
                event("LOW", **{"Surprise(%)": -3}),
                event("FLAT", **{"Surprise(%)": 0}),
                event("HIGH"),
                event("SMALL", **{"Marketcap": 900, "Surprise(%)": 100}),
                event("MISS", **{"Surprise(%)": -12}),
                event("UNKNOWN", **{"Reported EPS": None}),
            ],
        )
        highlights = earnings.highlights(results)
        self.assertEqual([e.symbol for e in highlights.hot], ["HIGH"])
        self.assertEqual([e.symbol for e in highlights.cold], ["MISS", "LOW"])
        self.assertEqual(highlights.end, "2026-12-14")

    def test_vote_grouping_and_ties(self):
        for expected, fields in [
            ("Buy", {}),
            ("Hold", {"hold": 8}),
            ("Sell", {"strongSell": 9}),
            ("Mixed", {"hold": 5}),
            (None, {"period": "-1m"}),
            (None, {"hold": None}),
        ]:
            result = earnings.votes("EX", pd.DataFrame([vote_row(**fields)]))
            self.assertEqual(result.rating, expected)
        self.assertIsNone(earnings.votes("EX", pd.DataFrame()).rating)
        self.assertIsNone(
            earnings.votes(
                "EX", pd.DataFrame([vote_row(strongBuy=0, buy=0, hold=0, sell=0)])
            ).rating
        )


class PriceTargetTests(TestCase):
    def test_percentages_use_regular_price_and_unrounded_mean(self):
        t = earnings.target_snapshot(
            "EX",
            {
                "regularMarketPrice": 80,
                "currentPrice": 81,
                "postMarketPrice": 75,
                "regularMarketTime": 1704067200,
                "currency": "CAD",
                "financialCurrency": "USD",
                "targetLowPrice": 60,
                "targetMeanPrice": 91.125,
                "targetHighPrice": 120,
            },
        )
        self.assertEqual(t.currency, "CAD")
        self.assertEqual(t.quotedAt, "2024-01-01T00:00:00+00:00")
        self.assertEqual(t.current, 80)
        self.assertEqual(t.low.changePct, -25)
        self.assertEqual(t.average.changePct, 13.90625)
        self.assertEqual(t.high.changePct, 50)

    def test_partial_and_negative(self):
        t = earnings.target_snapshot(
            "EX", {"currentPrice": 100, "targetMeanPrice": 89, "targetHighPrice": 100}
        )
        self.assertEqual(t.average.changePct, -11)
        self.assertIsNone(t.low)
        self.assertEqual(t.high.changePct, 0)
        self.assertIsNone(t.quotedAt)

    def test_missing_reference_price(self):
        for invalid in [None, 0, -1, float("nan"), float("inf"), "N/A"]:
            t = earnings.target_snapshot(
                "EX",
                {
                    "regularMarketPrice": invalid,
                    "targetMeanPrice": 50,
                    "targetLowPrice": invalid,
                },
            )
            self.assertIsNone(t.current)
            self.assertIsNone(t.low)
            self.assertIsNone(t.average.changePct)
            self.assertEqual(t.average.price, 50)
        self.assertIsNone(
            earnings.target_snapshot("EX", {"regularMarketPrice": 100}).average
        )


class EarningsRoutes(IsolatedAsyncioTestCase):
    @patch("earnings.yf.Ticker")
    async def test_price_target_api(self, ticker):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            ticker.return_value.get_info.return_value = {
                "regularMarketPrice": 50,
                "targetMeanPrice": 55,
            }
            for _ in range(2):
                r = await client.get("/api/v2/targets/ex-test")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["average"], {"price": 55, "changePct": 10})
            ticker.assert_called_once_with("EX-TEST")

    async def test_invalid_queries(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for path in [
                "earnings?start=bad",
                "earnings?start=9999-12-31",
                "ratings/A!",
                "targets/A!",
            ]:
                self.assertEqual((await client.get("/api/v2/" + path)).status_code, 422)
            with patch(
                "earnings.ratings",
                return_value=earnings.votes("ABC", pd.DataFrame([vote_row()])),
            ) as ratings:
                response = await client.get("/api/v2/ratings/abc")
                self.assertEqual(response.json()["buy"], 5)
                ratings.assert_awaited_once_with("ABC")
