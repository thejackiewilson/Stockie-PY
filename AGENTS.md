# Working on Stockie-PY

## Choose the app

- `Stockie PY/` contains the standalone Flask stock analysis app. Its form and results live in `templates/index.html`.
- `StockiePYMarketNewsieCombo/` contains a separate Flask app with stock analysis, search history and the `/MarketNewsie` route. Read its `README.txt` before editing.
- `news Comp JS/` contains the Express news app. `newsCompiler.js` collects headlines with Puppeteer and renders `views/index.ejs`.

Keep changes scoped to the requested app. The two copies of `app.py` differ. For shared calculation changes, check both implementations and explain which ones you updated.

## Run locally

Run commands from the chosen app's directory. Quote directory names that contain spaces.

- **Flask**. Create and activate a virtual environment, then run `python -m pip install -r requirements.txt` and `python app.py`. Both dependency lists pin Windows-specific packages, including `pywin32` and `windows-curses`. Report platform issues without rewriting unrelated pins.
- **Express**. Run `npm ci` and `node newsCompiler.js` from `news Comp JS/` so Express resolves `./views` correctly.

Keep `ALPHA_VANTAGE_API_KEY` and `FRED_API_KEY` in the local environment. Never commit credentials, virtual environments or `node_modules/`.

## Check changes

- For Python edits, run `python -m py_compile app.py`. For JavaScript edits, run `node --check newsCompiler.js`. These checks cover syntax only. The current `npm test` script is a placeholder that exits with an error.
- For stock analysis changes, check `GET /` and submit `stock_name` and `period` via `POST /`. Use fixed price data to verify indicators and charts. Include a short history with fewer than 200 observations when changing moving averages.
- For news changes, check that headlines link to the intended articles and that empty results render sensibly. Prefer saved HTML or mocked responses for repeatable tests.
- In the combined Flask app, the HTML files sit beside `app.py`, while Flask looks in `templates/` by default. Check for a pre-existing `TemplateNotFound` error when testing `/` or `/MarketNewsie`.

Report the checks you ran and any behavior you could not verify.
