# Stockie-PY development roadmap

The original applications remain available alongside the local 2.x workspace. Development proceeds in order. Each release needs a working interface, documented data limits and reproducible checks.

**Local release 2.6 · December 13, 2026** — All six milestones are implemented in the local workspace. The production build, TypeScript checks, Ruff checks and all 31 Python tests passed. The browser test ran in a separate Chrome profile at 390, 900, 1120 and 1440 pixels. This release runs locally. Publishing the source does not deploy the website.

## 2.1 · Stockie Score and screener

- Combine technical momentum (25%), analyst sentiment (20%), earnings performance (20%), fundamental growth (20%) and price target potential (15%).
- Show component values, coverage, reasons for missing data and calculation rules. Treat scores as descriptive research summaries. Predictive claims would require separate historical validation.
- Screen a curated set or the personal watchlist by score, target upside, RSI, earnings surprise, revenue growth, moving-average trend and upcoming earnings.

**Implemented and verified.** All 25 featured companies loaded. The browser test expanded a score and confirmed that a restrictive filter and Reset changed the results. The server divides the weighted total by the available weight. Below 60% coverage it withholds the score. The score measures the chosen inputs. Its predictive value has not been tested.

| Input | Calculation before weighting |
| --- | --- |
| Technical | Average the MA50 versus MA200 and MACD versus signal comparisons. Each scores 0 below, 50 equal and 100 above. Both must be available. |
| Analysts | 100 times (Buy plus half of Hold) divided by total votes. |
| Earnings | Map the latest reported EPS surprise linearly from −10% to +10% onto 0 to 100. |
| Fundamentals | Apply the same mapping to quarterly revenue growth year over year from −20% to +20%. |
| Targets | Map mean analyst upside from −30% to +30%. |

Values outside each range stop at 0 or 100. Coverage reflects available weight, not reliability. Targets, ratings, earnings and prices can have different update times. The profile cache lasts 15 minutes. Recent EPS data is cached for one hour.

## 2.2 · Market heatmap

- Group companies by sector and let the reader switch between daily, weekly and monthly changes.
- Identify leaders and laggards, volume spikes and stocks near annual extremes. Provide keyboard navigation and a numeric alternative to color.

**Implemented and verified.** The heatmap showed 25 companies across eight hand-selected groups. Sector changes equally weight the displayed sample. Changes span 1, 5 and 21 sessions. High volume means at least twice the prior 20-session average. Near high or low means within 2% of the 52-week extreme, with a year of history available. The browser test switched periods and applied the volume filter.

## 2.3 · Research briefs

- Connect source-linked evidence for the bull case, bear case, catalysts, analyst outlook and changes since the last visit.
- Use a local financial-language model for news sentiment. Keep calculated values separate from model judgments and preserve access when the model is unavailable.

**Implemented and verified.** FinBERT classifies related headline text on the local CPU. The brief combines these labels with deterministic, source-linked financial comparisons. Model confidence refers to the text label only. Related headlines can cover several companies. Local inference and missing-model handling have independent tests. The browser test loaded two tickers.

## 2.4 · Portfolio

- Record holdings, quantities and cost basis in this browser. Calculate market value, unrealized gains, allocation and performance from available quotes.
- Expose incomplete quotes and currency boundaries. Avoid mixing currencies or treating a missing quote as zero.

**Implemented and verified.** The browser test created a sample position, edited it, checked its cost basis, reloaded the page and removed it. Quantities and cost bases are manual. Unrealized gain equals the marked value minus the recorded basis. Daily change assumes today's quantity was held at the previous close. Returns exclude dividends, fees, realized trades and taxes. No currency conversion or brokerage synchronization is performed.

## 2.5 · Intelligence center

- Create an in-app daily briefing for watchlist movements, upcoming earnings, rating changes, technical signals and news.
- Support custom thresholds, alert history, read status and local controls. Keep personal settings on this device.

**Implemented and verified.** The bell opens a watchlist summary. In-app alerts are off by default. When enabled, the open app checks every 15 minutes, subject to browser suspension and provider caches. Daily price and RSI alerts use completed sessions. Analyst and trend changes require a previous observation. The last 100 alerts are retained. The test enabled alerts in an isolated profile, received matches and verified the read state.

## 2.6 · Full S&P 500 coverage

**Implemented and verified.** Replaced the 25-stock sample in both views with a shared roster of 500 companies across 11 sectors. The first snapshot contained 503 closing prices for December 11, 2026. Of the 503 listings, 501 met the score coverage threshold. Unscored listings remain searchable. The screener retains Watchlist mode.

### Market-cap heatmap

The default heatmap now sizes each stock by market capitalization, with an equal-size grid option. Sector headings zoom in and out. The browser test checks tile area against the API market cap across sectors and verifies the tooltip, zoom and grid controls.

Run `node tests/sp500.cjs` with the local app running and the cache populated. The test compares every heatmap tile and screener page with the API roster, checks sector and company filters, verifies the three time windows and opens CMI research. It uses the same Chrome and Playwright setup as the checks below.

## Repeating the checks

Run `.\.venv\Scripts\python.exe -m unittest discover -s apps/api` from the Stockie PY 2 folder. The local inference test skips if model assets are absent. The [setup guide](README.md) covers type generation and production builds. With the local app running, Chrome and Playwright available to Node, run `node tests/desk.cjs` to exercise the five workflows. This integration test uses current market data, an isolated browser session and sample positions. It writes screenshots into the ignored `.qa` directory. It requires live provider access and at least one qualifying alert.

## Release boundary

The local app is for personal research. Paid subscriptions, public distribution, brokerage connections, trading, cloud accounts and external notifications are outside this release. Keep the original providers' timestamps visible and label missing or partial results.
