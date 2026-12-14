import { useState } from "react";
import { Download, Pencil, Trash2, Wallet, X } from "lucide-react";
import { Desk, useList, Progress } from "./discover";
import { Market } from "./heatmap";
import { day, number, pct, read, tone, signed } from "./shared";
import "./portfolio.css";

type Holding = {
  symbol: string;
  shares: number;
  cost: number;
  currency: string;
};
type Marked = Holding & {
  quote: Market;
  value: number;
  basis: number;
  profit: number;
  daily: number | null;
};
const key = "stockie.portfolio.v1";
const colors = [
  "#316af5",
  "#1cb18c",
  "#805bdd",
  "#e59a2f",
  "#d65871",
  "#1399bf",
  "#687380",
];
function marked(holding: Holding, quote: Market): Marked {
  const value = quote.price * holding.shares,
    basis = holding.cost * holding.shares;
  return {
    ...holding,
    quote,
    value,
    basis,
    profit: value - basis,
    daily:
      quote.day != null && quote.day > -100
        ? (value * quote.day) / (100 + quote.day)
        : null,
  };
}
export function Portfolio({ open }: Desk) {
  const [list, update] = useState<Holding[]>(() => read(key, [], true));
  const [edit, start] = useState(""),
    [symbol, set] = useState(""),
    [qty, shares] = useState(""),
    [avg, cost] = useState("");
  const [error, show] = useState(""),
    [busy, loading] = useState(false),
    [removal, remove] = useState("");
  const request = useList<Market>(
    list.map((h) => h.symbol),
    "market",
    900000,
  );
  function persist(next: Holding[]) {
    try {
      localStorage.setItem(key, JSON.stringify(next));
      update(next);
      show("");
      return true;
    } catch {
      show("Browser storage is unavailable. Your changes could not be saved.");
      return false;
    }
  }
  function reset() {
    start("");
    set("");
    shares("");
    cost("");
    remove("");
  }
  async function add() {
    if (busy) return;
    const s = symbol.trim().toUpperCase();
    if (
      !/^[A-Z0-9][A-Z0-9.=_-]{0,19}$/.test(s) ||
      ![+qty, +avg].every((n) => Number.isFinite(n) && n > 0 && n < 1e12)
    ) {
      show("Enter a valid symbol, positive quantity and average cost.");
      return;
    }
    if (!edit && list.some((h) => h.symbol === s)) {
      show(
        "Already tracked. Use Edit to update the quantity and average cost.",
      );
      return;
    }
    if (!edit && list.length >= 50) {
      show("You can track up to 50 holdings.");
      return;
    }
    show("");
    loading(true);
    try {
      const r = await fetch("/api/v2/market/" + encodeURIComponent(s));
      if (!r.ok) throw Error();
      const quote: Market = await r.json();
      if (!quote.currency) throw Error();
      const h = {
        symbol: s,
        shares: +qty,
        cost: +avg,
        currency: quote.currency,
      };
      if (
        persist(
          edit
            ? list.map((item) => (item.symbol === s ? h : item))
            : [...list, h],
        )
      )
        reset();
    } catch {
      show(
        "Unable to verify a closing price and currency. Check the symbol and retry.",
      );
    } finally {
      loading(false);
    }
  }
  function download() {
    const body = [
      "Ticker,Shares,Average cost,Currency",
      ...list.map((h) => [h.symbol, h.shares, h.cost, h.currency].join(",")),
    ].join("\r\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([body], { type: "text/csv" }));
    a.download = "stockie-holdings.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }
  const ready = list
    .filter((h) => request.data[h.symbol]?.currency === h.currency)
    .map((h) => marked(h, request.data[h.symbol]));
  function controls(h: Holding) {
    const s = h.symbol;
    return (
      <div className="flex actions">
        {removal === s ? (
          <>
            <button
              className="down confirmDelete"
              disabled={busy}
              onClick={() => {
                if (persist(list.filter((item) => item.symbol !== s))) reset();
              }}
            >
              Remove
            </button>
            <button title="Cancel removal" onClick={() => remove("")}>
              <X size={15} />
            </button>
          </>
        ) : (
          <>
            <button
              title={"Edit " + s}
              disabled={busy}
              onClick={() => {
                show("");
                start(s);
                set(s);
                shares(String(h.shares));
                cost(String(h.cost));
                remove("");
                window.scrollTo(0, 0);
              }}
            >
              <Pencil size={15} />
            </button>
            <button
              title={"Remove " + s}
              disabled={busy}
              onClick={() => remove(s)}
            >
              <Trash2 size={15} />
            </button>
          </>
        )}
      </div>
    );
  }
  return (
    <>
      <div className="spread labTitle">
        <div>
          <h1>Portfolio</h1>
          <p>Manual positions · Stored in this browser</p>
        </div>
        {!!list.length && (
          <button onClick={download} className="outlined">
            <Download size={15} />
            Export holdings
          </button>
        )}
      </div>
      <section className="card labBlock">
        <form
          className="holdingForm"
          onSubmit={(e) => {
            e.preventDefault();
            add();
          }}
        >
          <label>
            Stock ticker
            <input
              required
              disabled={!!edit || busy}
              value={symbol}
              placeholder="AAPL"
              onChange={(e) => set(e.target.value.toUpperCase())}
            />
          </label>
          <label>
            Shares
            <input
              required
              disabled={busy}
              type="number"
              min="0"
              step="any"
              placeholder="10"
              value={qty}
              onChange={(e) => shares(e.target.value)}
            />
          </label>
          <label>
            Average cost per share
            <input
              required
              disabled={busy}
              type="number"
              min="0"
              step="any"
              placeholder="150.00"
              value={avg}
              onChange={(e) => cost(e.target.value)}
            />
          </label>
          <button className="primaryBtn" disabled={busy}>
            {busy ? "Checking…" : edit ? "Save changes" : "Add holding"}
          </button>
          {edit && (
            <button
              type="button"
              disabled={busy}
              className="outlined"
              onClick={reset}
            >
              Cancel
            </button>
          )}
        </form>
        {error && (
          <p role="alert" className="down">
            {error}
          </p>
        )}
        <p>
          Enter cost in the ticker’s trading currency. Totals use the latest
          available completed session and exclude dividends, taxes and fees.
        </p>
      </section>
      <Progress {...request} />
      {!list.length && (
        <div className="card state noHoldings">
          <Wallet size={32} />
          <h2>No holdings yet</h2>Add your first holding to track its value,
          allocation and unrealized return.
        </div>
      )}
      {list
        .filter(
          (h) =>
            (request.data[h.symbol] &&
              request.data[h.symbol].currency !== h.currency) ||
            request.failed.includes(h.symbol),
        )
        .map((h) => (
          <div className="card labBlock spread" key={h.symbol}>
            <span>
              {h.symbol} · {h.shares} shares · No matching quote. Excluded from
              totals.
            </span>
            {controls(h)}
          </div>
        ))}
      {[...new Set(ready.map((h) => h.currency))].map((unit) => {
        const items = ready
          .filter((h) => h.currency === unit)
          .sort((a, b) => b.value - a.value);
        const total = items.reduce((n, h) => n + h.value, 0);
        const basis = items.reduce((n, h) => n + h.basis, 0);
        const today = items.some((h) => h.daily == null)
          ? null
          : items.reduce((n, h) => n + h.daily!, 0);
        let left = 0;
        const segments = items
          .map((h, i) => {
            const start = left;
            left += (100 * h.value) / total;
            return colors[i % colors.length] + " " + start + "% " + left + "%";
          })
          .join(",");
        return (
          <section className="card labBlock holdings" key={unit}>
            <h2>
              {unit} holdings{" "}
              {ready.length < list.length ? "· Partial totals" : ""}
            </h2>
            <div className="allocation">
              <div
                className="ring"
                style={{ background: "conic-gradient(" + segments + ")" }}
              >
                <b>
                  {items.length} {items.length === 1 ? "stock" : "stocks"}
                </b>
              </div>
              <div>
                <small>Market value</small>
                <strong>{number(total)}</strong>
              </div>
              <div>
                <small>Cost basis</small>
                <strong>{number(basis)}</strong>
              </div>
              <div>
                <small>Daily change</small>
                <strong className={tone(today)}>{signed(today)}</strong>
              </div>
              <div>
                <small>Unrealized gain</small>
                <strong className={tone(total - basis)}>
                  {signed(total - basis)}
                </strong>
                <span className={tone(total - basis)}>
                  {pct(100 * (total / basis - 1))}
                </span>
              </div>
            </div>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "Symbol",
                      "Shares",
                      "Average cost",
                      "Close",
                      "Value",
                      "Allocation",
                      "Gain / loss",
                      "Return",
                      "Manage",
                    ].map((k) => (
                      <th key={k}>{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {items.map((h, i) => (
                    <tr key={h.symbol}>
                      <td>
                        <button onClick={() => open(h.symbol)}>
                          <i
                            style={{ background: colors[i % colors.length] }}
                          />
                          {h.symbol}
                        </button>
                        <small>{day(h.quote.date)}</small>
                      </td>
                      <td>{h.shares}</td>
                      <td>{number(h.cost)}</td>
                      <td>{number(h.quote.price)}</td>
                      <td>{number(h.value)}</td>
                      <td>{number((100 * h.value) / total, 1)}%</td>
                      <td className={tone(h.profit)}>{signed(h.profit)}</td>
                      <td className={tone(h.profit)}>
                        {pct((100 * h.profit) / h.basis)}
                      </td>
                      <td>{controls(h)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        );
      })}
    </>
  );
}
