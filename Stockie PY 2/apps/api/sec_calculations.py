"""Calculate fiscal-quarter revenue growth from SEC facts."""

import math
from datetime import date

REVENUE_TAGS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "Revenues",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
)


def quarterly_growth(facts):
    """Compare like-for-like fiscal quarters in the same concept and currency."""
    possibilities = []
    latest_observed = None
    for tag in REVENUE_TAGS:
        unit_sets = facts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {})
        for unit, rows in unit_sets.items():
            if len(unit) != 3 or not unit.isupper():
                continue
            periods = {}
            for row in rows:
                try:
                    if row.get("form") not in {"10-Q", "10-Q/A", "10-K", "10-K/A"}:
                        continue
                    start, end = date.fromisoformat(row["start"]), date.fromisoformat(row["end"])
                    filed = date.fromisoformat(row["filed"])
                    value = row["val"]
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        continue
                    if end > date.today() or filed > date.today() or filed < end:
                        continue
                    key = (start, end)
                    if key not in periods or filed > periods[key][0]:
                        periods[key] = (filed, float(value))
                except (KeyError, TypeError, ValueError):
                    continue
            quarters = {}
            for (start, end), (filed, value) in periods.items():
                days = (end - start).days
                if 70 <= days <= 110:
                    if end not in quarters or filed > quarters[end][0]:
                        quarters[end] = (filed, value)
            # Q4 is usually not separately tagged: derive it from FY minus 9M.
            for (start, end), (filed, value) in periods.items():
                if not 330 <= (end - start).days <= 400:
                    continue
                nine_months = [
                    (other_end, other_value)
                    for (other_start, other_end), (other_filed, other_value) in periods.items()
                    if other_start == start and 240 <= (other_end - start).days <= 300
                    and 70 <= (end - other_end).days <= 110 and other_filed <= filed
                ]
                if nine_months and end not in quarters:
                    quarters[end] = (filed, value - max(nine_months)[1])
            if not quarters:
                continue
            latest = max(quarters)
            latest_observed = max(latest_observed, latest) if latest_observed else latest
            prior = [d for d in quarters if 330 <= (latest - d).days <= 400]
            if not prior:
                continue
            previous = max(prior, key=lambda d: -abs((latest - d).days - 365))
            old = quarters[previous][1]
            new = quarters[latest][1]
            if old <= 0 or new < 0:
                continue
            change = 100 * (new / old - 1)
            if math.isfinite(change):
                possibilities.append((latest, -REVENUE_TAGS.index(tag), change))
    valid = [candidate for candidate in possibilities if candidate[0] == latest_observed]
    return max(valid)[2] if valid else None


