import asyncio
from collections import OrderedDict
from datetime import date, timedelta
from typing import get_args
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import httpx
import numpy as np
from analytics import Period, analyze, growth, strength
from main import app
from providers import cached, headlines, link_ok, prices


def fixture(n):
    return [
        {
            "date": (date(2024, 12, 31) - timedelta(days=n - i)).isoformat(),
            "close": i,
            "high": i + 1,
            "low": i - 1,
            "volume": 0,
        }
        for i in range(1, n + 1)
    ]


class CalculationTests(TestCase):
    def test_reference(self):
        rows = fixture(200)
        original = analyze(rows, "1y")
        self.assertEqual(
            (original.bars[-1].ma50, original.bars[-1].ma200), (175.5, 100.5)
        )
        rows[-1].update(close=170, high=171, low=169)
        a = analyze(rows, "1y")
        v = a.indicators
        self.assertEqual((v.trend, v.zero, v.momentum), ("Above", "Above", "Below"))
        np.testing.assert_allclose(
            [
                a.bars[-1].ma50,
                a.bars[-1].ma200,
                v.macd,
                v.signal,
                v.upper,
                v.lower,
                v.k,
                v.d,
                v.rsi,
            ],
            [
                174.9,
                100.35,
                4.606834816975976,
                6.521363418629831,
                202.78404875209023,
                175.21595124790977,
                3.225806451612903,
                63.29749103942652,
                30.952371889307102,
            ],
            atol=1e-8,
            rtol=1e-8,
        )

    def test_windows(self):
        self.assertIsNone(analyze([], "1y"))
        for n in [1, 49, 50, 199, 200]:
            a = analyze(fixture(n), "1y")
            self.assertEqual(a.bars[-1].ma50 is None, n < 50)
            self.assertEqual(a.indicators.trend == "Unavailable", n < 200)
            self.assertEqual(bool(a.density), n > 1)
        for p in get_args(Period):
            a = analyze(fixture(4000), p)
            self.assertEqual(a.bars[-1].close, 4000)
            self.assertEqual(
                len(a.bars),
                dict(
                    zip(
                        get_args(Period), [1, 5, 31, 92, 184, 366, 731, 1827, 3653, 366]
                    )
                )[p],
            )
            if p != "1d":
                self.assertAlmostEqual(np.dot(np.diff(a.edges), a.density), 1)

    def test_missing(self):
        rows = fixture(200)
        for r in rows:
            r.update(close=5, high=5, low=5)
        v = analyze(rows, "1y").indicators
        self.assertEqual(v.trend, "Equal")
        self.assertIsNone(v.k)
        self.assertEqual(strength(70), strength(30))
        rows[-2]["close"] = None
        a = analyze(rows, "5d")
        self.assertEqual(a.gaps, 1)
        self.assertIsNone(a.percent)
        rows[-1]["high"] = None
        self.assertIsNone(analyze(rows, "1y").indicators.k)

    def test_adjustment(self):
        result = prices(
            {
                "timestamp": [1704114000],
                "meta": {"exchangeTimezoneName": "UTC", "symbol": "A"},
                "indicators": {
                    "quote": [
                        {"close": [100], "high": [110], "low": [90], "volume": [40]}
                    ],
                    "adjclose": [{"adjclose": [50]}],
                },
            }
        )
        self.assertEqual(result["rows"][0]["high"], 55)

    def test_reports(self):
        reports = [
            {"date": f"{y}-12-31", "revenue": r, "income": i, "currency": "USD"}
            for y, r, i in [(2024, 110, 8), (2023, 100, 0), (2022, None, -5)]
        ]
        a = growth(reports)
        self.assertEqual(a, growth(reports[::-1]))
        self.assertEqual(a[0].revenueGrowth, 10)
        self.assertIsNone(a[0].incomeGrowth)
        self.assertIsNone(a[1].revenueGrowth)
        self.assertEqual(a[1].incomeChange, 5)
        self.assertIsNone(a[1].incomeGrowth)


class RouteTests(IsolatedAsyncioTestCase):
    async def test_indexed_reuters(self):
        def item(
            title,
            code,
            day=10,
            source="Reuters",
            host="www.reuters.com",
            relay="news.google.com",
        ):
            return f"""<item><title>{title} - Reuters</title>
            <link>https://{relay}/rss/articles/{code}</link>
            <source url="https://{host}">{source}</source>
            <pubDate>{day} Dec 2026 12:00:00 GMT</pubDate></item>"""

        stories = [
            item("First", "a"),
            item("Latest", "b", 12),
            item("Latest", "c", 11),
            item("Wrong publisher", "d", source="Other"),
            item("Wrong site", "e", host="www.reuters.com.example.org"),
            item("Wrong link", "f", relay="example.org"),
        ]
        rss = "<rss><channel>" + "".join(stories) + "</channel></rss>"
        with (
            patch("providers.cache", OrderedDict()),
            patch.dict("os.environ", {"REUTERS_RSS_URL": ""}),
            patch(
                "providers.fetch", return_value=httpx.Response(200, text=rss)
            ) as fetch,
        ):
            group = await headlines("Reuters", "AAPL")
            self.assertEqual(group["status"], "Available")
            self.assertEqual([i["title"] for i in group["items"]], ["Latest", "First"])
            self.assertEqual(group["items"][0]["publisher"], "Reuters via Google News")
            self.assertTrue(group["items"][0]["url"].endswith("/b"))
            await headlines("Reuters", "MSFT")
            fetch.assert_awaited_once()

    async def test_direct_reuters_override(self):
        url = "https://example.org/authorized-feed"
        rss = "<rss><channel><item><title>Report</title><link>https://www.reuters.com/business/</link></item></channel></rss>"
        with (
            patch("providers.cache", OrderedDict()),
            patch.dict("os.environ", {"REUTERS_RSS_URL": url}),
            patch(
                "providers.fetch", return_value=httpx.Response(200, text=rss)
            ) as fetch,
        ):
            group = await headlines("Reuters", "")
            self.assertEqual(group["items"][0]["publisher"], "Reuters")
            fetch.assert_awaited_once_with(url)

    async def test_reuters_empty_and_failure(self):
        for body, status in [
            ("<rss><channel/></rss>", "Empty"),
            ("<html/>", "Unavailable"),
            ("<broken", "Unavailable"),
        ]:
            with (
                patch("providers.cache", OrderedDict()),
                patch.dict("os.environ", {"REUTERS_RSS_URL": ""}),
                patch("providers.fetch", return_value=httpx.Response(200, text=body)),
            ):
                group = await headlines("Reuters", "")
                self.assertEqual(group["status"], status)
                self.assertFalse(group["items"])

    async def test_routes(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as c:
            with patch("main.history", new_callable=AsyncMock) as get:
                for path in ("AAPL?period=1h", "a!"):
                    self.assertEqual(
                        (await c.get("/api/v2/analysis/" + path)).status_code, 422
                    )
                get.assert_not_called()
                get.return_value = {
                    "rows": fixture(200),
                    "name": "Stock",
                    "zone": "UTC",
                    "currency": "USD",
                    "exchange": "test",
                    "adjusted": True,
                    "fetched": "now",
                }
                response = await c.get("/api/v2/analysis/brk-b?period=5d")
                self.assertEqual(len(response.json()["bars"]), 5)
                get.assert_awaited_once_with("BRK-B", False)
            with (
                patch(
                    "providers.search",
                    return_value={
                        "news": [{"title": "Story", "link": "https://example.com"}]
                    },
                ),
                patch("providers.fetch", side_effect=TimeoutError),
            ):
                groups = (await c.get("/api/v2/news")).json()
                self.assertEqual(
                    [g["status"] for g in groups[:2]], ["Available", "Unavailable"]
                )
                self.assertFalse(link_ok("javascript:void(0)"))

    async def test_shared_request(self):
        get = AsyncMock(return_value="ok")
        await asyncio.gather(*(cached("test", 10, get) for _ in range(5)))
        get.assert_awaited_once()
