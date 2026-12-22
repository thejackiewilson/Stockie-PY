from unittest import TestCase

from sec_calculations import quarterly_growth


def facts(rows):
    return {"facts": {"us-gaap": {"Revenues": {"units": {"USD": rows}}}}}


def item(start, end, filed, val, form="10-Q"):
    return {"start": start, "end": end, "filed": filed, "val": val, "form": form}


class RevenueGrowthTests(TestCase):
    def test_comparable_quarters_and_amendment(self):
        data = facts([
            item("2024-01-01", "2024-03-31", "2024-05-01", 100),
            item("2025-01-01", "2025-03-31", "2025-05-01", 110),
            item("2025-01-01", "2025-03-31", "2025-06-01", 120, "10-Q/A"),
        ])
        self.assertAlmostEqual(quarterly_growth(data), 20)

    def test_fourth_quarter_is_annual_less_nine_months(self):
        data = facts([
            item("2023-01-01", "2023-09-30", "2023-11-01", 250),
            item("2023-01-01", "2023-12-31", "2024-02-01", 350, "10-K"),
            item("2024-01-01", "2024-09-30", "2024-11-01", 300),
            item("2024-01-01", "2024-12-31", "2025-02-01", 420, "10-K"),
        ])
        self.assertAlmostEqual(quarterly_growth(data), 20)

    def test_missing_prior_zero_or_unrelated_facts_are_not_guessed(self):
        self.assertIsNone(quarterly_growth(facts([
            item("2025-01-01", "2025-03-31", "2025-05-01", 100),
        ])))
        self.assertIsNone(quarterly_growth(facts([
            item("2024-01-01", "2024-03-31", "2024-05-01", 0),
            item("2025-01-01", "2025-03-31", "2025-05-01", 100),
        ])))
        self.assertIsNone(quarterly_growth(facts([
            item("2024-01-01", "2024-03-31", "2024-05-01", 100, "8-K"),
            item("2025-01-01", "2025-03-31", "2025-05-01", 120),
        ])))

    def test_does_not_present_an_older_tag_as_the_latest_quarter(self):
        data = facts([
            item("2023-01-01", "2023-03-31", "2023-05-01", 100),
            item("2024-01-01", "2024-03-31", "2024-05-01", 120),
        ])
        data["facts"]["us-gaap"]["SalesRevenueNet"] = {"units": {"USD": [
            item("2025-01-01", "2025-03-31", "2025-05-01", 200),
        ]}}
        self.assertIsNone(quarterly_growth(data))

