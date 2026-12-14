"""Daily, adjusted analytics. Input timestamps are exchange-local session dates."""

import math
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

Period = Literal["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd"]


class Bar(BaseModel):
    date: str
    close: float
    high: float | None
    low: float | None
    volume: int | None
    ma50: float | None
    ma200: float | None


class Indicators(BaseModel):
    rsi: float | None
    macd: float | None
    signal: float | None
    upper: float | None
    middle: float | None
    lower: float | None
    k: float | None
    d: float | None
    trend: str
    momentum: str
    zero: str
    strength: str


class Results(BaseModel):
    bars: list[Bar]
    previous: float | None
    high52: float | None
    low52: float | None
    change: float | None
    percent: float | None
    periodReturn: float | None
    indicators: Indicators
    edges: list[float]
    density: list[float]
    gaps: int


def num(x):
    return float(x) if pd.notna(x) and math.isfinite(float(x)) else None


def compare(x, y):
    if x is None or y is None:
        return "Unavailable"
    if math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-12):
        return "Equal"
    return "Above" if x > y else "Below"


def strength(rsi):
    if rsi is None:
        return "Unavailable"
    return "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral"


def indicators(frame):
    c = frame.close
    delta = c.diff()
    up = (
        delta.where(delta > 0, 0.0)
        .ewm(alpha=1 / 14, min_periods=14, adjust=False)
        .mean()
    )
    down = (
        -delta.where(delta < 0, 0.0)
        .ewm(alpha=1 / 14, min_periods=14, adjust=False)
        .mean()
    )
    rsi = 100.0 if down.iloc[-1] == 0 else num((100 - 100 / (1 + up / down)).iloc[-1])

    def ema(s, n):
        return s.ewm(span=n, min_periods=n, adjust=False).mean()

    line = ema(c, 12) - ema(c, 26)
    macd, signal = num(line.iloc[-1]), num(ema(line, 9).iloc[-1])
    middle = c.rolling(20).mean().iloc[-1]
    width = 2 * c.rolling(20).std(ddof=0).iloc[-1]
    low, high = frame.low.rolling(14).min(), frame.high.rolling(14).max()
    k = 100 * (c - low) / (high - low).replace(0, np.nan)
    return Indicators(
        rsi=rsi,
        strength=strength(rsi),
        macd=macd,
        signal=signal,
        upper=num(middle + width),
        middle=num(middle),
        lower=num(middle - width),
        k=num(k.iloc[-1]),
        d=num(k.rolling(3).mean().iloc[-1]),
        trend=compare(num(frame.ma50.iloc[-1]), num(frame.ma200.iloc[-1])),
        zero=compare(macd, 0),
        momentum=compare(macd, signal),
    )


def analyze(rows, period: Period):
    if not rows:
        return None
    raw = pd.DataFrame(rows).drop_duplicates("date", keep="last").sort_values("date")
    raw.index = pd.to_datetime(raw.date)
    raw["position"] = np.arange(len(raw))
    f = raw[np.isfinite(raw.close.astype(float)) & (raw.close.astype(float) > 0)].copy()
    if f.empty:
        return None
    end = f.index[-1]
    for window in (50, 200):
        f[f"ma{window}"] = f.close.rolling(window).mean()
    year = f[f.index > end - pd.DateOffset(years=1)]
    if period in ("1d", "5d"):
        view = f.tail(int(period[0]))
    elif period == "ytd":
        view = f[f.index.year == end.year]
    else:
        months = int(period[:-2]) if period.endswith("mo") else int(period[:-1]) * 12
        view = f[f.index > end - pd.DateOffset(months=months)]
    changes = (
        view.close.pct_change(fill_method=None)
        .where(view.position.diff() == 1)
        .dropna()
    )
    density, edges = [], []
    if len(changes):
        values, bins = np.histogram(changes, bins=30, density=True)
        density, edges = values.tolist(), bins.tolist()
    prev = (
        num(f.close.iloc[-2])
        if len(f) > 1 and f.position.diff().iloc[-1] == 1
        else None
    )
    last = float(f.close.iloc[-1])
    bars = [
        Bar(
            date=r.date,
            close=r.close,
            high=num(r.high),
            low=num(r.low),
            volume=num(r.volume),
            ma50=num(r.ma50),
            ma200=num(r.ma200),
        )
        for r in view.itertuples()
    ]
    return Results(
        bars=bars,
        previous=prev,
        high52=num(year.high.max()),
        low52=num(year.low.min()),
        change=last - prev if prev else None,
        percent=100 * (last / prev - 1) if prev else None,
        periodReturn=100 * (last / view.close.iloc[0] - 1) if len(view) > 1 else None,
        indicators=indicators(year),
        edges=edges,
        density=density,
        gaps=int(view.position.diff().gt(1).sum()),
    )


class Annual(BaseModel):
    date: str
    currency: str
    revenue: float | None
    income: float | None
    revenueChange: float | None
    incomeChange: float | None
    revenueGrowth: float | None
    incomeGrowth: float | None


def growth(records):
    reports = sorted(records, key=lambda r: r["date"])[-5:]
    output = []
    for i, report in enumerate(reports):
        prev = reports[i - 1] if i else None
        valid = (
            prev
            and report["currency"] == prev["currency"]
            and 300
            <= (
                date.fromisoformat(report["date"]) - date.fromisoformat(prev["date"])
            ).days
            <= 430
        )
        fields = dict(report)
        for metric in ("income", "revenue"):
            a, b = prev[metric] if valid else None, report[metric]
            diff = b - a if a is not None and b is not None else None
            fields[metric + "Change"] = diff
            fields[metric + "Growth"] = (
                100 * diff / a if diff is not None and a > 0 else None
            )
        output.append(Annual(**fields))
    return output[::-1]
