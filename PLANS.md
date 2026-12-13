# Stockie-PY roadmap

**Goal** — A user can look up a ticker, understand which dates the analysis covers, and read market headlines even when one data provider is unavailable.

This is a proposed sequence. Start with the combined app in `StockiePYMarketNewsieCombo/` because it connects both user journeys. Keep the standalone Flask and Express apps usable while deciding how much code to share. See [AGENTS.md](AGENTS.md) for local commands and the app layout.

## 1. Get from a fresh checkout to a working page

- [ ] Document a tested Python version and install steps. Separate Windows-only dependencies where they block installation on other supported systems.
- [ ] Load the combined app's HTML through Flask's template directory and generate navigation links with `url_for`.
- [ ] Initialize optional data clients only when needed. Explain which features require keys and how to supply them locally.
- [ ] Add Flask client tests for `GET /` and `GET /MarketNewsie` with news requests mocked.

**Done when** a fresh installation without API keys can open both pages, follow the links in both directions and run the route tests offline.

## 2. Make stock results consistent and private

- [ ] Validate the ticker and period before fetching data. Handle empty results, timeouts and missing prices before plotting or indexing rows.
- [ ] Reuse one price history per lookup in both Flask apps. Apply the selected period to the displayed charts and label any extra history used to calculate indicators.
- [ ] Explain the MACD comparison used by each summary. Show unavailable values explicitly when a series is too short to support a calculation.
- [ ] In the combined app, compare each fiscal year with the previous year. Handle missing reports and zero denominators without losing the price results.
- [ ] Replace the combined app's global search list with bounded, session-specific history.

**Done when** fixed data verifies the charts and summaries for one month and one year. With 199 closing prices, the 200-day average and any trend based on it are marked unavailable. A rise in annual revenue from 100 to 110 appears as 10% growth in the later year. Two independent browser sessions cannot see each other's searches.

## 3. Deliver headlines when sources fail

This work can run alongside milestone 2 once the routes in milestone 1 work.

- [ ] Pass the fetched `news` into `marketnewsie.html` and verify that each source's headlines link to the correct articles.
- [ ] Set timeouts, handle missing article fields and distinguish a failed source from a source with no stories.
- [ ] In `news Comp JS/`, close Puppeteer on both success and failure and replace the placeholder `npm test` command with parser and rendering tests.

**Done when** saved HTML exercises each parser offline. One failed source leaves other headlines visible in the combined app. Both news apps show a useful message when no stories are available.

## 4. Make releases repeatable

- [ ] Run the Python and Node.js tests on pull requests using fixed data and no live credentials.
- [ ] Document the supported runtime versions, setup steps, test commands and a manual check for each app in the root README.
- [ ] Verify that debug mode is off outside local development and that provider errors reveal no credentials.

**Done when** a contributor can follow the README from a clean checkout, reproduce the automated checks and complete a ticker lookup and a news page visit with test data.

## Later decisions

- Compare the two Flask implementations once the calculation tests exist. Extract shared functions where the expected behavior matches.
- Decide whether the Express app should remain independent or serve news to Flask before adding more sources.

Mark tasks complete as changes land. Link the relevant pull request or commit and record how each milestone was verified.
