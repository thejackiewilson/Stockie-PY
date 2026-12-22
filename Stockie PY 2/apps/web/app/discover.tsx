import {
  IndexSearch,
  includesCompany,
  allMembers,
  useIndex,
} from "./indexData";
import { useState, useEffect, useRef } from "react";
import {
  ArrowUpRight,
  ChevronDown,
  Star,
  RefreshCw,
  SlidersHorizontal,
} from "lucide-react";
import type { components } from "../api";
import {
  Status,
  OpenStock,
  day,
  number,
  pct,
  tone,
  useData,
  read,
  save,
} from "./shared";

export type Profile = components["schemas"]["Profile"];
export type Desk = {
  symbols: string[];
  current: string;
  open: OpenStock;
  toggle: (s: string) => void;
  go: (view: number, s?: string) => void;
};
export const pathFor = (s: string) => "profile/" + encodeURIComponent(s);
export const dateNY = () =>
  new Intl.DateTimeFormat("sv-SE", { timeZone: "America/New_York" }).format(
    new Date(),
  );
export const daysTo = (s: string) =>
  Math.round((Date.parse(s) - Date.parse(dateNY())) / 86400000);

export function useList<T>(tickers: string[], endpoint: string, refresh = 0) {
  const key = tickers.join(",");
  const [state, set] = useState<{
    id: string;
    values: Record<string, T>;
    failed: string[];
  }>({ id: "", values: {}, failed: [] });
  const [attempt, retry] = useState(0);
  const id = key + "|" + endpoint;
  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    let busy = false;
    async function run() {
      if (busy || controller.signal.aborted) return;
      busy = true;
      const queue = key.split(",");
      const failed: string[] = [];
      const values: Record<string, T> = {};
      const next = async () => {
        while (queue.length && !controller.signal.aborted) {
          const s = queue.shift()!;
          try {
            const r = await fetch(
              "/api/v2/" + endpoint + "/" + encodeURIComponent(s),
              { signal: controller.signal, cache: "no-store" },
            );
            if (!r.ok) throw Error();
            values[s] = await r.json();
          } catch {
            failed.push(s);
          }
          if (!controller.signal.aborted)
            set((prev) => ({
              id,
              values: { ...(prev.id === id ? prev.values : {}), ...values },
              failed: [...failed],
            }));
        }
      };
      await Promise.all([next(), next(), next()]);
      if (!controller.signal.aborted) set({ id, values, failed });
      busy = false;
    }
    run();
    const timer = refresh ? setInterval(run, refresh) : undefined;
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [key, id, attempt, endpoint, refresh]);
  const data: Record<string, T> = id === state.id ? state.values : {};
  const failed = id === state.id ? state.failed : [];
  return {
    data,
    failed,
    waiting: Math.max(
      0,
      tickers.length - Object.keys(data).length - failed.length,
    ),
    retry: () => retry((x) => x + 1),
  };
}

export function Progress({
  waiting,
  failed,
  retry,
}: {
  waiting: number;
  failed: string[];
  retry: () => void;
}) {
  if (!waiting && !failed.length) return null;
  return (
    <div className="loadLine" role="status">
      {waiting > 0 && (
        <>
          <i className="spinner" />
          Loading {waiting} more…
        </>
      )}
      {!!failed.length && (
        <button className="link" onClick={retry}>
          <RefreshCw size={13} />
          Retry {failed.join(", ")}
        </button>
      )}
    </div>
  );
}

export function Score({ p }: { p: Profile }) {
  return (
    <span
      className="score"
      title={"Stockie Score · " + p.coverage + "% coverage"}
    >
      {p.score == null ? "—" : number(p.score, 1)}
    </span>
  );
}

export function Breakdown({ p }: { p: Profile }) {
  return (
    <div className="breakdown">
      <div className="spread">
        <h3>
          Stockie Score <Score p={p} />
        </h3>
        <small>{p.coverage}% data coverage</small>
      </div>
      {p.parts.map((part, i) => (
        <div className="factor" key={part.name}>
          <div>
            <b>
              {part.name} · {part.weight}%
            </b>
            <small>
              {
                [
                  p.trend +
                    " MA50 vs MA200 · " +
                    p.momentum +
                    " MACD vs signal",
                  (p.rating || "No rating") + " · " + p.analysts + " votes",
                  pct(p.surprise) + " EPS surprise",
                  pct(p.growth) + " revenue growth",
                  pct(p.upside) + " to mean",
                ][i]
              }
            </small>
          </div>
          <div className="bar">
            <i style={{ width: (part.points ?? 0) + "%" }} />
          </div>
          <b>{number(part.points, 1)}</b>
          <small>{part.rule}</small>
        </div>
      ))}
      <p>
        Weighted average out of 100, using available inputs only. At least 60%
        of the weight is required. Scores describe current conditions and have
        no validated predictive accuracy.{" "}
        {p.session && "Close " + day(p.session) + "."}{" "}
        {p.quarter && "EPS quarter ended " + day(p.quarter) + "."}
      </p>
    </div>
  );
}

export function DashboardScore({
  symbol,
  go,
}: {
  symbol: string;
  go: Desk["go"];
}) {
  const req = useData<Profile>(pathFor(symbol));
  return (
    <section className="card dashboardScore">
      <div className="spread">
        <h2>Research</h2>
        <button className="link" onClick={() => go(6, symbol)}>
          Research brief
          <ArrowUpRight size={15} />
        </button>
      </div>
      {req.value ? <Breakdown p={req.value} /> : <Status {...req} />}
    </section>
  );
}

const defaults = {
  score: "",
  upside: "",
  rsi: "",
  growth: "",
  beat: false,
  trend: false,
  soon: false,
};
type Filters = typeof defaults;
const fields = [
  ["score", "Min. score", "70"],
  ["upside", "Upside above %", "20"],
  ["rsi", "RSI below", "30"],
  ["growth", "Growth above %", "15"],
] as const;
const checks = [
  ["beat", "Positive EPS surprise"],
  ["trend", "MA 50 above MA 200"],
  ["soon", "Earnings within 7 days"],
] as const;
export function matches(p: Profile, f: Filters) {
  return (
    (f.score === "" || (p.score != null && p.score >= +f.score)) &&
    (f.upside === "" || (p.upside != null && p.upside > +f.upside)) &&
    (f.rsi === "" || (p.rsi != null && p.rsi < +f.rsi)) &&
    (f.growth === "" || (p.growth != null && p.growth > +f.growth)) &&
    (!f.beat || (p.surprise != null && p.surprise > 0)) &&
    (!f.trend || p.trend === "Above") &&
    (!f.soon ||
      (!!p.upcoming && daysTo(p.upcoming) >= 0 && daysTo(p.upcoming) <= 7))
  );
}

function TradingViewScreener() {
  const [open, setOpen] = useState(false);
  const container = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const node = container.current;
    if (!open || !node) return;
    const holder = document.createElement("div");
    holder.className = "tradingview-widget-container__widget";
    holder.style.height = "100%";
    const script = document.createElement("script");
    script.src = "https://s3.tradingview.com/external-embedding/embed-widget-screener.js";
    script.async = true;
    script.textContent = JSON.stringify({
      width: "100%", height: "100%", defaultColumn: "overview",
      defaultScreen: "most_capitalized", showToolbar: true,
      locale: "en", market: "us", colorTheme: "light",
    });
    node.append(holder, script);
    return () => { node.replaceChildren(); };
  }, [open]);
  return (
    <details className="card tradingScreener" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>Explore more stocks with TradingView</summary>
      <p>TradingView is a separate screener. Use its column setup to add Upcoming Earnings Date.
        Its data and filters do not sync with your Stockie watchlist or score.</p>
      {open && <div ref={container} className="tradingview-widget-container tradingScreenerWidget" />}
      <p><a href="https://www.tradingview.com/screener/" target="_blank" rel="noopener noreferrer">Stock Screener by TradingView</a></p>
    </details>
  );
}

export function Screener({ symbols, open, toggle, go }: Desk) {
  const [scope, setScope] = useState("S&P 500"),
    [filter, setFilter] = useState<Filters>(() =>
      read("screen", defaults, true),
    );
  const [sort, order] = useState<
      "score" | "upside" | "growth" | "surprise" | "rsi"
    >("score"),
    [detail, expand] = useState("");
  const indexMode = scope === "S&P 500";
  const index = useIndex("profile", indexMode);
  const request = useList<Profile>(indexMode ? [] : symbols, "profile");
  const [selection, select] = useState(allMembers);
  const [page, setPage] = useState(0);
  const list = useRef<HTMLElement>(null);
  const candidates = indexMode
    ? index.members.filter((m) => includesCompany(m, selection))
    : Object.values(request.data);
  const availableProfiles = Object.values(indexMode ? index.data : request.data).filter(
    (profile): profile is Profile => !!profile,
  );
  const scoredProfiles = availableProfiles.filter((profile) => profile.score != null).length;
  const incompleteProfiles = availableProfiles.some((profile) =>
    profile.upside == null || profile.surprise == null || profile.growth == null || profile.upcoming == null,
  );
  const filtered = Object.values(filter).some(Boolean);
  const rows = candidates
    .map((m) => ({
      symbol: m.symbol,
      name: m.name,
      p: indexMode ? index.data[m.symbol] : request.data[m.symbol],
    }))
    .filter(({ p }) => (p ? matches(p, filter) : !filtered))
    .sort(
      (a, b) =>
        (sort === "rsi"
          ? (a.p?.rsi ?? Infinity) - (b.p?.rsi ?? Infinity)
          : (b.p?.[sort] ?? -Infinity) - (a.p?.[sort] ?? -Infinity)) ||
        a.symbol.localeCompare(b.symbol),
    );
  const size = 50;
  const current = Math.min(
    page,
    Math.max(0, Math.ceil(rows.length / size) - 1),
  );
  const start = current * size;
  function move(n: number) {
    setPage(n);
    list.current?.scrollIntoView({ block: "start" });
  }
  const pager = rows.length > size && (
    <div className="screenPages">
      <span>
        {start + 1}–{Math.min(start + size, rows.length)} of {rows.length}
      </span>
      <button
        className="link"
        disabled={!current}
        onClick={() => move(current - 1)}
      >
        Previous
      </button>
      <select
        aria-label="Results page"
        value={current}
        onChange={(e) => move(+e.target.value)}
      >
        {Array.from({ length: Math.ceil(rows.length / size) }, (_, i) => (
          <option value={i} key={i}>
            Page {i + 1}
          </option>
        ))}
      </select>
      <button
        className="link"
        disabled={start + size >= rows.length}
        onClick={() => move(current + 1)}
      >
        Next
      </button>
    </div>
  );
  function change(next: Filters) {
    setPage(0);
    save("screen", next, true);
    setFilter(next);
  }
  return (
    <>
      <div className="spread labTitle">
        <div>
          <h1>Stock screener</h1>
          <p>
            {indexMode
              ? index.description
              : symbols.length + " watchlist stocks"}
          </p>
        </div>
        <div className="ranges">
          {["S&P 500", "Watchlist"].map((s) => (
            <button
              key={s}
              aria-pressed={s === scope}
              onClick={() => {
                setScope(s);
                setPage(0);
              }}
            >
              {s}
            </button>
          ))}
        </div>
      </div>
      <TradingViewScreener />
      <div className="screenLayout">
        <aside className="card filterBox">
          <div className="spread">
            <h2>
              <SlidersHorizontal size={17} />
              Filters
            </h2>
            <button
              className="link"
              onClick={() => {
                change(defaults);
                select(allMembers);
              }}
            >
              Reset
            </button>
          </div>
          {fields.map(([k, label, example]) => (
            <label key={k}>
              {label}
              <input
                type="number"
                step="any"
                placeholder={"e.g. " + example}
                value={filter[k]}
                onChange={(e) => change({ ...filter, [k]: e.target.value })}
              />
            </label>
          ))}
          {checks.map(([k, label]) => (
            <label key={k}>
              <input
                type="checkbox"
                checked={filter[k]}
                onChange={(e) => change({ ...filter, [k]: e.target.checked })}
              />
              {label}
            </label>
          ))}
          <p>
            Filters are saved here. Missing inputs are excluded when filtered.
          </p>
        </aside>
        <section ref={list} className="card screenList">
          {indexMode && (
            <IndexSearch
              selection={selection}
              change={(next) => {
                select(next);
                setPage(0);
              }}
              sectors={index.sectors}
            />
          )}
          {indexMode ? index.status : <Progress {...request} />}
          {availableProfiles.length > 0 && incompleteProfiles && (
            <p role="status">
              Some analyst, earnings, or growth data is unavailable from the data provider.
              Missing values are shown as —. Scores are available for {scoredProfiles} of {availableProfiles.length} loaded stocks.
            </p>
          )}

          <div className="spread">
            <h2>
              {rows.length} {rows.length === 1 ? "match" : "matches"}
            </h2>
            <select
              aria-label="Sort matches"
              value={sort}
              onChange={(e) => {
                order(e.target.value as typeof sort);
                setPage(0);
              }}
            >
              {Object.entries({
                score: "Highest score",
                upside: "Highest upside",
                growth: "Fastest growth",
                surprise: "Biggest beat",
                rsi: "Lowest RSI",
              }).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </div>
          {pager}
          <div className="screenRow headings">
            {[
              "Company",
              "Score",
              "Upside",
              "RSI",
              "EPS surprise",
              "Growth",
              "Next report",
            ].map((k) => (
              <span key={k}>{k}</span>
            ))}
          </div>
          {rows.slice(start, start + size).map(({ symbol, name, p }) => (
            <div key={symbol} className="screenItem">
              <div className="screenRow">
                <div className="flex">
                  <button
                    className="icon"
                    title={"Toggle " + symbol + " on watchlist"}
                    aria-pressed={symbols.includes(symbol)}
                    onClick={() => toggle(symbol)}
                  >
                    <Star
                      size={15}
                      fill={symbols.includes(symbol) ? "#ffbc25" : "none"}
                    />
                  </button>
                  <button
                    className="screenCompany"
                    onClick={() => open(symbol)}
                    title={name}
                  >
                    <b>{symbol}</b>
                    <small>{name}</small>
                  </button>
                </div>
                {p ? (
                  <button
                    className="scoreBtn"
                    aria-expanded={detail === p.symbol}
                    title={"Explain " + p.symbol + " score"}
                    onClick={() => expand(detail === p.symbol ? "" : p.symbol)}
                  >
                    <Score p={p} />
                    <ChevronDown size={13} />
                  </button>
                ) : (
                  <span>—</span>
                )}
                <span className={tone(p?.upside ?? null)}>
                  <small>Upside</small>
                  {pct(p?.upside ?? null)}
                </span>
                <span>
                  <small>RSI</small>
                  {number(p?.rsi ?? null, 1)}
                </span>
                <span className={tone(p?.surprise ?? null)}>
                  <small>EPS surprise</small>
                  {pct(p?.surprise ?? null)}
                </span>
                <span className={tone(p?.growth ?? null)}>
                  <small>Growth</small>
                  {pct(p?.growth ?? null)}
                </span>
                <span>
                  <small>Next report</small>
                  {p?.upcoming
                    ? (p.estimated ? "~" : "") + p.upcoming.slice(5)
                    : "—"}
                </span>
              </div>
              {p && detail === p.symbol && (
                <div className="expanded">
                  <button className="link" onClick={() => go(6, p.symbol)}>
                    Read {p.symbol} brief <ArrowUpRight size={14} />
                  </button>
                  <Breakdown p={p} />
                </div>
              )}
            </div>
          ))}
          {pager}
          {!rows.length && !(indexMode ? index.loading : request.waiting) && (
            <div className="state">
              No matches. Adjust the filters or change the list.
            </div>
          )}
          <p>
            Select a score for its inputs and coverage. Growth is quarterly
            revenue growth year over year. S&amp;P 500 revenue growth comes from
            SEC filings; other watchlist stocks may use Yahoo Finance. Upcoming dates use month-day format.
            ~ indicates an estimate.
          </p>
        </section>
      </div>
    </>
  );
}

