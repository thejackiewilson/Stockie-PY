# Stockie-PY 2.6

Work inside the **Stockie PY 2** folder for all commands below. On a new checkout, follow [Clean setup](#clean-setup) before opening the launcher.

A local dashboard for daily stock research. It runs separately from the original Flask and Express projects at revision `9cc12ba`. Those projects and their dependencies are unchanged.

## Explore

**Explore** opens the five tools in the [roadmap and verification record](ROADMAP.md). The bell goes straight to the daily briefing.

| Page | How to use it |
| --- | --- |
| [Screener](http://127.0.0.1:3210/screener) | Search and filter the S&P 500 or switch to Watchlist. The screener sorts all matches before splitting them into pages of 50. Select the score to inspect each component, or the ticker to open its chart. Filters persist in the browser. |
| [Heatmap](http://127.0.0.1:3210/heatmap) | Compare all 11 S&P 500 sectors, search for a company or ticker, switch time windows and isolate relative volume spikes or stocks near their annual extremes. Selecting a tile opens research. |
| [Research brief](http://127.0.0.1:3210/brief) | Enter a ticker for an evidence summary, upcoming earnings, analyst outlook, changes since your last brief and local headline analysis. |
| [Portfolio](http://127.0.0.1:3210/portfolio) | Add manual positions using the ticker's trading units. Update your quantities and average cost when they change. Export the positions to CSV to keep a separate copy. |
| [Daily briefing](http://127.0.0.1:3210/briefing) | Review watchlist news, changes and upcoming earnings. To opt in, check **Enable in-app alerts**, choose thresholds and select **Save alerts**. |

Portfolio amounts, prior snapshots, settings and alert history use browser local storage on this origin. A different browser or address has separate storage. Clearing site data removes it. Individual ticker symbols are sent to the API for market lookups. Holdings quantities and purchase costs stay in the browser. No trading or brokerage account is connected.

### S&P 500 coverage

Both pages use the same [constituent list](https://github.com/datasets/s-and-p-500-companies). The bundled copy was checked on December 13, 2026 against [State Street’s SPY holdings](https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/holdings-daily-us-en-spy.xlsx) dated December 10. It contains 500 companies and 503 listings. Alphabet, Fox and News Corp each have two listed share classes. Search accepts both BRK.B and BRK-B. The heatmap defaults to **Market cap**. Sector and tile areas reflect the displayed stocks’ relative sizes, with space reserved for sector headings. Select a sector heading to zoom in or back out. Hover over a tile for details or select it to open research. Choose **Equal tiles** for a readable grid of every ticker.

Stockie uses Yahoo Finance’s USD company market cap. For companies with two listings in the index, Stockie estimates the value of each class from the class share count and regular price. Missing sizes appear separately. Sector returns average available changes using the displayed caps as weights in Market cap mode and equal weights in Equal tiles mode. These summaries reflect the current filters and can differ from official index returns.

The server checks membership on demand once the list is a day old. It keeps the last validated roster if that check fails. The two views share a local snapshot in `.index-cache/`. Opening either view starts a background update of missing or four-hour-old records with up to three listings in progress. The first full load can take several minutes. Previously cached data stays visible with the oldest retrieval time. Quotes and fundamentals may be delayed. Heatmap dates refer to completed trading sessions. The screener shows a dash for missing metrics and excludes unknowns when applying a filter on that metric.

S&P 500 revenue growth is calculated from SEC EDGAR company facts, comparing the most recent comparable fiscal quarter with the same quarter a year earlier. When necessary, the fourth quarter is derived from the annual filing minus the first nine months. Set `SEC_USER_AGENT` to an identifying name and contact email in the backend environment, as required by the SEC's fair-access guidance; requests are paced and results cached. Unsupported or incomplete filings remain blank. Non-index watchlist profiles may still use Yahoo revenue data. The optional TradingView screener is independent of Stockie's filters, watchlist and score.

## Open the app after setup

On Windows, double-click **Start Stockie.cmd** in this folder. Keep the console open while using [the dashboard](http://127.0.0.1:3210). Press Ctrl+C in the launcher to stop the services that it started. The launcher reuses an existing session if one is already running.

- Press **Ctrl+K** or **Cmd+K** to search by ticker or company. Select a result with the arrow keys and Enter. Clear removes recent searches for this tab.
- Select a period to update the chart, its return and the distribution. Use the MA controls to hide or show averages. Hover or focus the chart and press left or right to inspect prices. The grid icon shows the same data as a table. The download button exports CSV.
- The star toggles watchlist membership. Watchlist changes and the color theme stay in this browser. The ten most recent distinct successful ticker and period pairs stay in session storage.
- Open Technicals for all indicator values, Fundamentals for annual comparisons, or Returns for the histogram and its numeric table. Market News includes a company or broad-market selector and a Federal Reserve feed.

## Earnings

Open [Earnings](http://127.0.0.1:3210/earnings) to browse Yahoo Finance's US reporting calendar in Eastern time. On weekends it opens to the coming week. Use the arrows, date picker or Today to change the week. Selecting a day narrows the timeline. Select it again to return to the whole week.

- The default screen covers companies with market capitalization of at least $1 billion. **All companies** includes smaller companies and entries without a market cap. **Watchlist** checks the symbols saved in this browser. The search box filters the selected scope. Click a company to open its dashboard or use the star to change your watchlist.
- The timeline compares estimated and reported earnings per share (EPS). Future dates and times can change. Values use the provider's reporting units, which can vary by company. A dash indicates missing data. The calendar library can also return zero values as missing. Busy weeks are limited to the first 500 provider entries by market cap across the requested window, including an extra UTC day for time zone conversion.
- **Hot** and **Cold** show up to three of the biggest positive and negative EPS surprises among companies with at least $1 billion in market cap. This panel always uses the previous seven completed Eastern calendar days, independent of the selected week. Surprise percentages come from Yahoo Finance. They can differ from calculations on rounded EPS values, especially with estimates near zero.
- Select an analyst label or **Ratings & targets** to inspect any covered ticker. The number beside the label counts ratings. The largest current group determines the label. Strong Buy and Strong Sell are grouped with Buy and Sell respectively. Ties display Mixed. No data means the provider returned no usable current breakdown. The ratings remain current even on historical calendar dates.

### Analyst price targets

Open **Dashboard → Targets** or **Earnings → Ratings & targets**. The panel shows the low, average and high analyst forecasts in the ticker's trading currency. The average comes from the provider's mean, which can differ from the midpoint of the two extremes. The number of Buy, Hold and Sell votes is independent of target coverage.

For each available target, the API calculates `100 × (target − current price) / current price` before rounding for display. The comparison uses the latest Yahoo Finance regular-session quote, which may be delayed. Outside market hours the quote may be the last close. It can differ from the dashboard's adjusted daily close. If only the provider's current price is available, the panel labels the retrieval time and flags the missing quote time. Missing or invalid prices suppress the comparison. Targets are estimates and do not include dividends or fees.

The panel requests updates every minute while open. The API caches each ticker's snapshot for 60 seconds. The read endpoint is `GET /api/v2/targets/{symbol}`.

The API reads [calendar events](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Calendars.html) and [analyst ratings](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.get_recommendations.html) through yfinance. Calendar responses are cached for 15 minutes and ratings for six hours. Reload to request data after the cache expires.

## Clean setup

Use Python 3.12, Node.js 24 and pnpm 11. Run in PowerShell from this directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r apps/api/requirements.lock
.\.venv\Scripts\python.exe apps/api/get_model.py
Set-Location apps/web
pnpm install --frozen-lockfile
pnpm run build
Set-Location ../..
.\.venv\Scripts\python.exe launch.py
```

On macOS or Linux use `.venv/bin/python`. The launcher runs the Next.js production build on 127.0.0.1 port 3210 and FastAPI on port 8765. When editing, stop the launcher and run the API and web app in separate terminals.

The optional `get_model.py` step downloads the [quantized FinBERT model](https://huggingface.co/Xenova/finbert/tree/8f269abebfdd9009d7d9b5e96af7e5c6bfe50b20) and tokenizer, about 110 MB, into an ignored folder. The script verifies the ONNX file's SHA-256 digest. The model files are excluded from Git. Without it, the brief still shows sources and calculated signals. The local classifier reads up to ten related headlines. It does not read full stories, generate price predictions or call a paid model service.

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir apps/api --host 127.0.0.1 --port 8765 --no-access-log --reload
```

```powershell
Set-Location apps/web
pnpm run dev
```

Rebuild with `pnpm run build` in apps/web after editing the UI. API routes and generated models are visible at [FastAPI docs](http://127.0.0.1:8765/docs). Use the following checks from the Stockie PY 2 folder.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s apps/api
.\.venv\Scripts\python.exe apps/api/main.py
Set-Location apps/web
pnpm run schema
pnpm run types
pnpm run build
```

## Data and operating limits

This installation is for local personal evaluation. Internet access is required. Yahoo Finance supplies delayed daily history, search results, available annual statements and news links. The Federal Reserve supplies press releases.

**Market News → Reuters** shows up to 18 recent market headlines indexed by Google News. The app checks the Reuters publisher and source domain, then links through Google News to the publisher. Coverage is market-wide and may be delayed or incomplete. Articles open externally and may require a subscription. No key is needed for this mode. If you have an authorized direct Reuters RSS feed, set `REUTERS_RSS_URL` to its HTTPS URL before starting the API. That feed takes precedence. Keep credentials outside the repository. Review feed access and redistribution rights before public use.

The API caches price series in memory for 15 minutes, search results for 5 minutes, news for 10 minutes and statements for 6 hours. Identical in-flight requests share a fetch. Reload the page for a new lookup. Check the actual session date in the quote header since suspended or inactive symbols may have old prices. Provider errors leave other panels usable. No fabricated fallback quotes are supplied.

## How to interpret the figures

- The chart uses the exchange-local date and daily adjusted close when available. High and low use the same adjustment ratio. If the provider omits adjusted prices the header says Close. The current session is excluded until its reported regular close. Intraday trading is outside the scope of this app.
- The daily change compares the last two valid consecutive closes. Selected-period return compares the first and last visible close. A one-day view contains one point. One and five days use session counts, longer ranges use calendar offsets from the last available session, and YTD starts in January. Shorter listing histories use the data available.
- Averages use the last 50 and 200 valid closes, including prior history outside the visible period. RSI uses Wilder smoothing over 14 periods. MACD uses exponential spans of 12, 26 and 9. Both start with one trailing year to match the legacy comparison. Bollinger bands use 20 observations and two population standard deviations. Stochastic uses 14 sessions and a three-session signal.
- The dashboard separates the moving-average relationship, MACD sign and MACD versus signal. Missing inputs produce unavailable readings. The tests include synthetic values captured with ta 0.11.0 and pandas 2.1.4. They check the original equations, including the divergent final close of 170, with a tolerance of 1e-8. The older pinned Flask environments were not used to run the full apps.
- Returns are fractional price changes within the visible window. The 30 density bins integrate to one. Reported invalid closes break return pairs. Annual comparisons use the later fiscal date, adjacent reports in one currency and positive percentage baselines. Providers may return fewer than five annual statements.

