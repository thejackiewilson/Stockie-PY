# Stockie-PY roadmap

**Goal** — A user can look up a ticker, see the dates and data behind each result, and read market news even if one provider is down. Searches stay private to the user's session.

This is a proposed implementation order. The first change should make the combined Flask app start without live credentials. Keep the standalone Flask and Express apps usable throughout. See [AGENTS.md](AGENTS.md) for the current file layout, setup commands and known differences.

| Milestone | Depends on | Evidence for completion |
| --- | --- | --- |
| 1. Start and navigate | Fresh checkout | Both combined pages render offline and link to each other |
| 2. Trust the analysis | Milestone 1 | Fixed prices reproduce the displayed numbers and two sessions stay separate |
| 3. Read the news | Milestone 1, can proceed alongside 2 | Saved articles render even when another source fails |
| 4. Reproduce a release | Milestones 2 and 3 | A clean checkout passes the documented checks without credentials |

## 1. Start and navigate

**User outcome** — A contributor can open the combined app and visit both pages before configuring optional services.

### 1.1 Make startup independent of data providers

- [ ] Reproduce installation in a clean environment for each Flask app. Record the OS and Python version, run `pip check` and identify which direct imports require each dependency before removing pins.
- [ ] Isolate Windows-only dependencies with platform markers where needed. Verify installation on each platform listed as supported.
- [ ] Move optional client creation out of module import. Trace Alpha Vantage and FRED usage, remove embedded key defaults and document which features use each variable. Keep examples free of credentials.
- [ ] Add an import test with both key variables absent, no local `.env` and outbound requests blocked. A missing optional service should affect only its own panel.

### 1.2 Restore navigation in the combined app

- [ ] Put both HTML files where Flask can find them. Update the layout references in [AGENTS.md](AGENTS.md) in the same change.
- [ ] Replace literal HTML links with `url_for` calls for the registered endpoints. Check the brand link, Home and Market Newsie links, form action and referenced static files.
- [ ] Stub the news fetcher in Flask client tests. Assert HTTP 200, the expected form fields on `/` and the `Market Newsie` heading on `/MarketNewsie`. Follow the rendered links back to the opposite page.

**Completion check** — Start from a clean checkout without keys. Load Home, open Market Newsie, then return Home. Save the exact runtime versions and offline test command. Confirm the standalone Flask home page still loads.

## 2. Make stock results consistent and private

**User outcome** — Charts and summaries agree on what they measure. Missing data is clearly marked, and a second visitor cannot see the first visitor's searches.

### 2.1 Validate input and fetch prices once

- [ ] In both Flask apps, trim the ticker, reject blank input and validate the period against the form options before calling a provider. Align the preselected period with the documented default.
- [ ] Replace the repeated history requests with a single retrieval per lookup. Keep enough prior observations to calculate indicators, then trim displayed series to the chosen period. Show the first and last displayed trading dates.
- [ ] Sort rows by trading date and check required columns. Distinguish no matching prices, incomplete data and provider timeout. Skip plots that have no usable samples.
- [ ] Check the response with a mocked provider that counts calls. An invalid request makes zero calls. A valid request makes one price-history call even when both charts render.

### 2.2 Verify indicators against known values

- [ ] Separate calculations from Flask rendering so both apps can run the same price fixtures. Test returns, MA50, MA200, RSI, MACD and its signal, Bollinger Bands and the stochastic oscillator.
- [ ] Give each comparison a precise label. In the combined app, calculate moving-average text separately from MACD direction. Document the standalone summary's zero-line rule.
- [ ] Handle missing values and equal readings explicitly. Keep unavailable indicators out of directional summaries. Check the final browser text after the history script runs.
- [ ] Verify both PNGs decode and have content. Check the series passed to the plotting functions separately so a valid image cannot hide a wrong date range.

| Fixed input | Expected result |
| --- | --- |
| One closing price | Last price appears. No return distribution is inferred from one point. |
| Exactly 199 valid closes in the entire dataset | MA200 and comparisons that need it are unavailable. |
| Daily closes from 1 through 200 | Last price is 200, MA50 is 175.5 and MA200 is 100.5. |
| MA50 above MA200, MACD 1.0 and signal 1.5 | The combined page says MA50 is above MA200 and MACD is below its signal. |
| Same ticker and end date, `1mo` then `1y` | Both charts use their requested range. Earlier rows used for indicator calculations stay outside the plotted range. |

### 2.3 Protect history and handle incomplete reports

- [ ] In the combined app, order annual reports by fiscal date before computing growth. Associate the result with the later year. Handle zero denominators, missing years and nonnumeric fields separately.
- [ ] Keep price results visible when fundamentals are unavailable. Test a provider timeout and a rate-limit response with a successful price fixture.
- [ ] Replace the global history list with session-specific storage. Document the maximum number of entries, discard the oldest entry at the limit and provide a way to clear history. Store only the fields displayed in the table.

**Completion check** — Run the fixture table against both apps where applicable. Supply revenue of 100 followed by 110 in reverse chronological order and verify 10% growth in the later year. Search for different tickers in clients A and B. Each should see only its own ticker. Clear A and verify that B still has its entry.

## 3. Deliver useful news during outages

**User outcome** — Headlines open the intended articles. Readers can tell whether a source is unavailable or simply has no new stories.

### 3.1 Connect the combined Flask page

- [ ] Pass the fetched groups to `marketnewsie.html` as `news`. Keep each source name with its own articles and status.
- [ ] Give Federal Reserve, Yahoo Finance and Reuters separate, small HTML fixtures. Include relative and absolute links, a missing title, a missing link and a duplicate.
- [ ] Resolve links against the source URL, allow only HTTP and HTTPS destinations and keep titles escaped. Skip malformed items without dropping the rest of the source.
- [ ] Set finite request timeouts and handle failed HTTP responses. Show a per-source failure message while continuing to render successful groups.

### 3.2 Make the Express scraper testable

- [ ] Separate parsing from browser startup and the Express listener. Exercise the Federal Reserve fixture through the parser and the flat EJS view model.
- [ ] Close the browser in a cleanup block. Simulate failures during navigation and extraction and verify cleanup runs once after a successful launch.
- [ ] Replace the placeholder `npm test` script with offline parser and route tests. Document whether a browser installation is needed for each test group.

**Completion check** — In Flask, simulate one healthy source, one empty source and one timeout in a single request. Verify the working link and two distinct status messages. In Express, exercise success, empty and failed requests and check that no browser process is left behind.

## 4. Make releases repeatable

**User outcome** — A contributor can verify a change locally and get the same result on a pull request.

- [ ] Add separate automated checks for each Flask directory and the Express directory. Run the two Python suites in separate processes. Use pinned dependencies, fixed dates and offline fixtures.
- [ ] Run checks on pull requests without repository secrets. Demonstrate that a deliberately incorrect expected value fails the relevant check locally, then restore the correct value and rerun.
- [ ] Write a root README with supported runtimes, working directories, setup and test commands, optional variables, ports and common startup failures. Include a reproducible example lookup and news fixture.
- [ ] Make debug mode opt-in for local use. Exercise a provider failure using a dummy key and verify that neither the rendered response nor captured logs contain it.
- [ ] Walk through a ticker lookup and news visit on desktop and mobile widths. Check keyboard navigation, chart descriptions, readable tables and visible error messages.

**Completion check** — Follow the README from a new checkout. Record the revision, runtime versions, test results and manual checks. Link the passing pull request checks and list any live-provider behavior that remains unverified.

## Decisions after the first release

| Decision | Evidence to collect first |
| --- | --- |
| Share a Python analysis module across both Flask apps? | Compare the common fixture results and identify which differences are intentional. Extract only calculations with agreed behavior. |
| Keep Express independent or use it as a news service for Flask? | Compare source coverage, browser overhead, failure handling and deployment needs before adding a service dependency. |

Update each checkbox when its change lands. Add a commit or pull request link and the observed test result beside the relevant milestone. Leave unfinished checks open and describe the remaining blocker.
