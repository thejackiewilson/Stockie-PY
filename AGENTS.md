# Working on Stockie-PY

This guide covers all three apps. Use [PLANS.md](PLANS.md) for proposed improvements and their acceptance tests. A roadmap checkbox describes future work. Check the implementation before relying on it.

## Find the right code

| User-facing behavior | Working directory | Files to inspect together |
| --- | --- | --- |
| Standalone ticker lookup | `Stockie PY/` | `app.py`, `templates/index.html`, `requirements.txt` |
| Combined stock analysis, annual reports and recent searches | `StockiePYMarketNewsieCombo/` | `README.txt`, `app.py`, `index.html`, `requirements.txt` |
| Combined news page | `StockiePYMarketNewsieCombo/` | `MarketNewsie`, `fetch_and_parse_news` and the source parsers in `app.py`, plus `marketnewsie.html` |
| Standalone news page | `news Comp JS/` | `newsCompiler.js`, `views/index.ejs`, `package.json`, `package-lock.json` |

Both Flask files import as `app`. Run each Flask app and its tests in a separate process from its own directory to avoid importing the wrong module. For a shared calculation change, compare the two implementations and record which ones changed. Keep app-specific work in the requested directory.

## Set up a local checkout

Start each example at the repository root. The commands below use PowerShell. Inspect dependency changes before installing them and keep generated files out of commits.

### Flask

Choose one directory. Substitute `'Stockie PY'` on the first line for the standalone app.

```powershell
Set-Location -LiteralPath 'StockiePYMarketNewsieCombo'
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m py_compile app.py
.\.venv\Scripts\python.exe app.py
```

On macOS or Linux, use the environment's `.venv/bin/python` after creating it with `python3 -m venv .venv`. Both requirements files include Windows-specific packages such as `pywin32` and `windows-curses`. If installation fails, record the OS, Python version, first failing package and error. Avoid regenerating all pins from a developer machine.

Open the local URL printed by Flask. Both entry points enable debug mode, so keep them on loopback. Stop the first server before starting the other on the same port.

Both apps call `load_dotenv()` and construct clients during import. Missing `ALPHA_VANTAGE_API_KEY` or `FRED_API_KEY` can therefore block startup before a route runs. Use local environment variables or a verified, ignored `.env` file. For offline tests, substitute client constructors before importing the app if necessary. Keep credentials, full provider URLs containing keys and raw error payloads out of logs and fixtures.

### Express

```powershell
Set-Location -LiteralPath 'news Comp JS'
node --version
npm --version
npm ci
node --check newsCompiler.js
node newsCompiler.js
```

Open `http://localhost:3000/` unless `PORT` is set. The app resolves `./views` from the working directory. A request to `/` launches Puppeteer and visits the Federal Reserve site. Use a stubbed browser or saved HTML for offline checks.

## Trace a stock lookup

1. **Request.** Both Flask apps serve the form at `GET /` and accept `stock_name` and `period` at `POST /`. Check the form and handler together. The handler defaults to `1y` when the field is absent. The first visible period option is `1d`.
2. **History.** Trace `get_stock_data`, `get_stock_returns` and the direct `yf.Ticker(...).history` call in `index`. The selected period currently reaches the returns calculation while other paths use a year. Mock every lookup when testing the existing code.
3. **Indicators.** Keep rows ordered by date. Use `Close` for moving averages and include `High` and `Low` for the stochastic oscillator. Check missing and non-finite values before comparing, formatting or indexing the last row.
4. **Presentation.** Check `generate_summary`, the performance paragraph, both base64 PNGs and the combined app's history table. Verify the page after JavaScript runs. Close each Matplotlib figure and buffer after rendering.
5. **Annual reports.** The combined app calls `get_earnings_revenue_growth`. Check report order, fiscal year labels and missing values independently from the price charts. The standalone route does not call this helper.

### Known differences to preserve or address explicitly

| Area | Current behavior | Regression check |
| --- | --- | --- |
| Standalone trend | `success` compares MA50 with MA200. The summary compares MACD with zero. | Check each sentence against its own inputs. |
| Combined trend | `success` compares MACD with its signal, but the performance paragraph describes moving averages. | Make the two comparisons disagree in a fixture and inspect both labels. |
| Combined history | A module-level list holds searches. `updateTrendText()` parses text labels as numbers. | Use two clients and compare the rendered HTML with the final browser text. |

## Trace a news request

- **Flask** uses `GET /MarketNewsie` with that capitalization. The template expects `news` grouped by `sourceName`, each with `newsItems` containing `title` and `url`. The route currently fetches the groups but omits them from the render call.
- **Template discovery** can fail before the news data is visible. The combined HTML files sit beside `app.py`, while Flask looks in `templates/`. Check the resolved template path and navigation links before debugging the parsers.
- **Express** renders a flat `news` array in EJS. Test the array separately from browser navigation. Verify that Puppeteer releases the browser after a failed navigation or extraction as well as after success.

## Verify and report changes

| Change | Minimum useful evidence |
| --- | --- |
| Python or JavaScript | Run the syntax command above for each changed entry point. Run relevant tests if available. The current `npm test` script exits with a placeholder error. |
| Stock data or charts | Use fixed prices and a short history. Check the displayed dates, numeric results, summary and image data. |
| Templates or navigation | Exercise the affected routes, follow links in both directions and check the rendered page at narrow and desktop widths. |
| News | Test saved HTML with a valid link, a missing link, an empty response and a failed source. Confirm visible titles and destinations. |
| Documentation | Check paths, commands and links against the current tree. Distinguish proposed commands from working ones. |

Before committing, review `git status --short`, `git diff --check` and any staged diff. Exclude `.env`, `.venv/`, `__pycache__/`, `node_modules/` and downloaded browser files. In the handoff, name the affected apps, checks run, results and any unverified behavior. If a check fails, say whether the same failure occurs on the unchanged revision when you can reproduce it.
