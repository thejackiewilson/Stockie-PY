from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch

import briefs

FEED = {
    "status": "Available",
    "fetched": "2026-01-01",
    "items": [
        {
            "title": "Sales exceeded expectations.",
            "url": "https://example.org/story",
            "date": None,
            "publisher": "Test",
        }
    ],
}


class BriefTests(IsolatedAsyncioTestCase):
    async def test_news_without_model(self):
        with patch("briefs.headlines", return_value=FEED), patch("briefs.ROOT") as root:
            root.__truediv__.return_value.is_file.return_value = False
            result = await briefs.digest("OFFLINE")
        self.assertIsNone(result.model)
        self.assertIsNone(result.items[0].tone)
        self.assertEqual(result.items[0].url, FEED["items"][0]["url"])

    async def test_source_link_and_sentiment(self):
        with (
            patch("briefs.headlines", return_value=FEED),
            patch("briefs.classify", return_value=[("positive", 0.8)]),
            patch("briefs.ROOT") as root,
        ):
            root.__truediv__.return_value.is_file.return_value = True
            result = await briefs.digest("MODEL")
        self.assertEqual(result.items[0].tone, "positive")
        self.assertEqual(result.items[0].confidence, 0.8)
        self.assertEqual(result.items[0].url, FEED["items"][0]["url"])

    async def test_news_outage(self):
        with patch(
            "briefs.headlines",
            return_value={**FEED, "status": "Unavailable", "items": []},
        ):
            result = await briefs.digest("NOFEED")
        self.assertFalse(result.items)
        self.assertEqual(result.status, "Unavailable")


class LocalInference(TestCase):
    @skipUnless(
        (briefs.ROOT / "model_quantized.onnx").is_file(),
        "Optional FinBERT model not installed",
    )
    def test_local_model(self):
        outputs = briefs.classify(
            [
                "Profit rose sharply and revenue hit a record high.",
                "Shares plunged as losses widened and sales collapsed.",
                "The company will hold a meeting on Tuesday.",
            ]
        )
        self.assertEqual([o[0] for o in outputs], ["positive", "negative", "neutral"])
        self.assertTrue(all(0 <= o[1] <= 1 for o in outputs))
