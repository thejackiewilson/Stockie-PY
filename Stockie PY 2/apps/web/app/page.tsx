"use client";
import { useEffect, useState, useRef } from "react";
import {
  Search,
  Moon,
  Sun,
  LayoutDashboard,
  Star,
  Newspaper,
  CalendarDays,
  Plus,
  X,
  ArrowRight,
  ArrowUpRight,
  ArrowDownRight,
  Trash2,
  ChartNoAxesColumnIncreasing,
  Compass,
  Bell,
  LayoutGrid,
  SlidersHorizontal,
  NotebookText,
  Wallet,
} from "lucide-react";
import {
  analysis,
  Data,
  Suggestion,
  OpenStock,
  Period,
  Logo,
  periods,
  useData,
  label,
  read,
  save,
  names,
  number,
  tone,
  pct,
  day,
  Status,
} from "./shared";
import { Spark, Quote } from "./chart";
import { AnalysisPanel, News } from "./panels";
import { Earnings } from "./earnings";
import { DashboardScore, Screener } from "./discover";
import "./desk.css";
import { Heatmap } from "./heatmap";
import { ResearchBrief } from "./brief";
import { Portfolio } from "./portfolio";
import { Briefing, useAlerts } from "./briefing";
import { Account } from "./account";
import { getUser, handleAuthCallback, onAuthChange } from "@netlify/identity";
import type { User } from "@netlify/identity";

const nav = ["Dashboard", "Watchlist", "Market News", "Earnings", "Explore"];
const icons = [LayoutDashboard, Star, Newspaper, CalendarDays, Compass];
const tools = [
  "Screener",
  "Heatmap",
  "Research brief",
  "Portfolio",
  "Daily briefing",
];
const toolIcons = [SlidersHorizontal, LayoutGrid, NotebookText, Wallet, Bell];
const paths = [
  "/",
  "/watchlist",
  "/news",
  "/earnings",
  "/screener",
  "/heatmap",
  "/brief",
  "/portfolio",
  "/briefing",
];
const indices = ["^GSPC", "^IXIC", "^DJI", "BTC-USD"];
const initial = ["AAPL", "MSFT", "NVDA", "GOOGL", "TSLA", "META"];
type Recent = { symbol: string; period: Period; trend: string };
const defaultRoute = { view: 0, symbol: "AAPL", period: "1y" as Period };
function locationState() {
  const url = new URL(location.href);
  const symbol = decodeURIComponent(
    url.pathname.split("/")[2] || url.searchParams.get("symbol") || "AAPL",
  ).toUpperCase();
  const p = url.searchParams.get("period") as Period;
  return {
    symbol: /^[A-Z0-9^][A-Z0-9.^=_-]{0,19}$/.test(symbol) ? symbol : "AAPL",
    period: periods.includes(p) ? p : defaultRoute.period,
    view: Math.max(0, paths.indexOf(url.pathname)),
  };
}
function Tile({
  symbol,
  open,
  index = false,
  wide = false,
  active = false,
}: {
  symbol: string;
  open: OpenStock;
  index?: boolean;
  wide?: boolean;
  active?: boolean;
}) {
  const { value: a, error } = useData<Data>(analysis(symbol, "1mo"));
  const bar = a?.bars.at(-1);
  return (
    <button
      className={
        index
          ? "card index"
          : "tile " + (active ? "selected " : "") + (wide ? "wideTile" : "")
      }
      onClick={() => open(symbol)}
      title={
        bar
          ? symbol +
            " · Close " +
            day(bar.date) +
            " · 1 day change · 1 month chart"
          : symbol
      }
    >
      {index ? (
        <div>
          <span>{names[symbol]}</span>
          <div className="flex idxVal">
            <strong>{bar ? number(bar.close) : "—"}</strong>
            {a && (
              <small className={tone(a.percent)}>
                {a.percent !== null &&
                  (a.percent >= 0 ? (
                    <ArrowUpRight size={13} />
                  ) : (
                    <ArrowDownRight size={13} />
                  ))}
                {pct(a.percent)}
              </small>
            )}
          </div>
        </div>
      ) : (
        <>
          <Logo symbol={symbol} />
          <div className="tileName">
            <b>{symbol}</b>
            <small>{names[symbol] || a?.name || " "}</small>
          </div>
        </>
      )}
      {a ? (
        <Spark a={a} />
      ) : error ? (
        <span className="hint" title={error}>
          No data
        </span>
      ) : (
        <i className="spinner" />
      )}
      {!index && (
        <>
          {wide && a && (
            <span className="date">
              {day(bar!.date)} · {a.currency}
            </span>
          )}
          <div className="tilePrice">
            <b>{bar ? number(bar.close) : "—"}</b>
            <small className={tone(a?.percent ?? null)}>
              {pct(a?.percent ?? null)}
            </small>
          </div>
        </>
      )}
    </button>
  );
}
function Watch({
  symbols,
  open,
  add,
  more,
  remove,
  current,
}: {
  symbols: string[];
  open: OpenStock;
  add: () => void;
  more?: () => void;
  remove: (s: string) => void;
  current: string;
}) {
  return (
    <section className={"card watch " + (!more ? "wide" : "")}>
      <div className="spread">
        <h2>
          <Star size={19} />
          Watchlist
        </h2>
        <button className="icon" title="Add symbol to watchlist" onClick={add}>
          <Plus size={19} />
        </button>
      </div>
      {!symbols.length && (
        <p>Add a symbol to track its closing price and daily change.</p>
      )}
      {symbols.slice(0, more ? 6 : undefined).map((s) => (
        <div className="flex watchrow" key={s}>
          <Tile open={open} symbol={s} active={s === current} wide={!more} />
          {!more && (
            <button
              className="icon"
              title={"Remove " + s}
              onClick={() => remove(s)}
            >
              <Trash2 size={16} />
            </button>
          )}
        </div>
      ))}
      {more ? (
        <button className="all" onClick={more}>
          View watchlist <ArrowRight size={15} />
        </button>
      ) : (
        <p>
          Closing prices in the instrument’s currency · 1-day changes · 1-month
          charts · Saved in this browser
        </p>
      )}
    </section>
  );
}
function Finder({
  add,
  close,
  recents,
  clear,
  pick,
}: {
  add: boolean;
  close: () => void;
  recents: Recent[];
  clear: () => void;
  pick: OpenStock;
}) {
  const [q, set] = useState(""),
    [query, search] = useState(""),
    [cursor, move] = useState(0);
  const input = q.trim();
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  useEffect(() => {
    const t = setTimeout(() => search(input), 220);
    return () => clearTimeout(t);
  }, [input]);
  const req = useData<Suggestion[]>(
    query ? "search?q=" + encodeURIComponent(query) : "",
  );
  const found = query === input ? req.value : undefined;
  const items: { symbol: string; description: string; period?: Period }[] =
    input
      ? found?.length
        ? found.map((v) => ({ symbol: v.symbol, description: v.name }))
        : /^[A-Za-z0-9^][A-Za-z0-9.^=_-]{0,19}$/.test(input)
          ? [{ symbol: input.toUpperCase(), description: "Look up ticker" }]
          : []
      : recents.length && !add
        ? recents.map((r) => ({
            symbol: r.symbol,
            period: r.period,
            description:
              label(r.period) +
              " · MACD " +
              (r.trend === "Unavailable"
                ? "unavailable"
                : r.trend.toLowerCase() + " signal"),
          }))
        : [...initial, "AMZN", "NFLX", "AMD"].map((symbol) => ({
            symbol,
            description: names[symbol] || symbol,
          }));
  const index = Math.min(items.length - 1, cursor);
  return (
    <dialog
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
      aria-label={add ? "Add to watchlist" : "Search symbols"}
    >
      <div className="finder">
        <div className="flex">
          <Search size={19} />
          <input
            autoFocus
            value={q}
            maxLength={50}
            placeholder={
              add ? "Add ticker to watchlist" : "Search by company or ticker"
            }
            aria-label="Ticker or company name"
            onChange={(e) => {
              set(e.target.value);
              move(0);
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && items[index])
                pick(items[index].symbol, items[index].period);
              if (["ArrowDown", "ArrowUp"].includes(e.key)) {
                e.preventDefault();
                move(
                  Math.max(
                    0,
                    Math.min(
                      items.length - 1,
                      index + (e.key === "ArrowUp" ? -1 : 1),
                    ),
                  ),
                );
              }
            }}
          />
          <button className="icon" title="Close search" onClick={close}>
            <X size={18} />
          </button>
        </div>
        <div className="spread">
          {input
            ? "Search results"
            : recents.length && !add
              ? "Recent searches"
              : "Popular symbols"}
          {!input && !!recents.length && !add && (
            <button className="link" onClick={clear}>
              Clear
            </button>
          )}
        </div>
        {items.map((r, i) => (
          <button
            className={"result " + (index === i ? "selected" : "")}
            key={r.symbol + i}
            onClick={() => pick(r.symbol, r.period)}
          >
            <Logo symbol={r.symbol} />
            <b>{r.symbol}</b>
            <small>{r.description}</small>
            {add ? <Plus size={16} /> : <ArrowRight size={16} />}
          </button>
        ))}
        {!items.length && (
          <p>
            {req.error ||
              (!found
                ? "Searching…"
                : "No matching company. Check the name or enter a ticker.")}
          </p>
        )}
      </div>
    </dialog>
  );
}

export default function Home() {
  const [route, setRoute] = useState(defaultRoute),
    [ready, mount] = useState(false);
  const { view, symbol, period } = route;
  const [dark, theme] = useState(false),
    [finder, find] = useState("");
  const [symbols, watch] = useState<string[]>(initial),
    [recent, history] = useState<Recent[]>([]);
  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [syncBusy, setSyncBusy] = useState(false);
  const [recovery, setRecovery] = useState(false);
  const currentUser = useRef<string | null>(null);
  const busyRef = useRef(false);
  const mutationVersion = useRef(0);
  const [notice, notify] = useState("");
  const data = useData<Data>(
    ready && view === 0 ? analysis(symbol, period) : "",
  );
  const [previous, setPrevious] = useState<Data>();
  const a =
    data.value ??
    (!data.error && previous?.symbol === symbol ? previous : undefined);
  useEffect(() => {
    if (data.value) setPrevious(data.value);
  }, [data.value]);
  useEffect(() => {
    function pop() {
      setRoute(locationState());
    }
    function keys(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        find("search");
      }
    }
    pop();
    mount(true);
    watch(read("watch", initial, true));
    theme(read("dark", false, true));
    history(read("recent", []));
    window.addEventListener("popstate", pop);
    window.addEventListener("keydown", keys);
    return () => {
      window.removeEventListener("popstate", pop);
      window.removeEventListener("keydown", keys);
    };
  }, []);
  useEffect(() => {
    const id = user?.id;
    if (!id || !authReady) return;
    let active = true;
    async function refresh() {
      if (document.visibilityState !== "visible" || busyRef.current) return;
      const version = mutationVersion.current;
      try {
        const response = await fetch("/api/account/watchlist", { cache: "no-store" });
        if (!response.ok) return;
        const data = await response.json();
        if (active && currentUser.current === id && !busyRef.current && mutationVersion.current === version) watch(data.symbols);
      } catch { /* Keep the last saved list and retry on the next refresh. */ }
    }
    window.addEventListener("focus", refresh);
    const timer = window.setInterval(refresh, 30000);
    return () => { active = false; window.removeEventListener("focus", refresh); window.clearInterval(timer); };
  }, [user?.id, authReady]);
  useEffect(() => {
    let active = true;
    async function setSession(next: User | null) {
      if (!active) return;
      const id = next?.id ?? null;
      if (currentUser.current === id && authReady) return;
      currentUser.current = id;
      setUser(next);
      setAuthReady(false);
      if (!id) {
        watch(read("watch", initial, true));
        setAuthReady(true);
        return;
      }
      watch([]);
      try {
        const response = await fetch("/api/account/watchlist", { cache: "no-store" });
        if (!response.ok) throw new Error();
        const data = await response.json();
        if (active && currentUser.current === id) {
          watch(data.symbols);
          setAuthReady(true);
        }
      } catch {
        if (active && currentUser.current === id) notify("Could not load your account watchlist. Refresh to retry.");
      }
    }
    const unsubscribe = onAuthChange((event, next) => {
      if (event === "recovery") setRecovery(true);
      if (event === "login" || event === "logout" || event === "recovery") void setSession(next);
    });
    async function initialize() {
      try {
        const result = await handleAuthCallback();
        if (result?.type === "recovery") setRecovery(true);
        await setSession(result?.user ?? await getUser());
      } catch {
        notify("Unable to complete the account link. Please sign in again.");
        await setSession(null);
      }
    }
    void initialize();
    return () => { active = false; unsubscribe(); };
  }, []);
  useEffect(() => {
    if (!a) return;
    const list = [
      { symbol: a.symbol, period: a.period, trend: a.indicators.momentum },
      ...read<Recent[]>("recent", []).filter(
        (r) => r.symbol !== a.symbol || r.period !== a.period,
      ),
    ].slice(0, 10);
    save("recent", list);
    history(list);
  }, [a]);
  useEffect(() => {
    if (notice) {
      const id = setTimeout(() => notify(""), 3500);
      return () => clearTimeout(id);
    }
  }, [notice]);
  function go(view: number, s = symbol, p = period) {
    find("");
    const path =
      view === 0 ? "/research/" + encodeURIComponent(s) : paths[view];
    window.history.pushState(
      {},
      "",
      path + "?period=" + p + (view ? "&symbol=" + encodeURIComponent(s) : ""),
    );
    setRoute({ view, symbol: s, period: p });
    if (view !== route.view || symbol !== s) window.scrollTo(0, 0);
  }
  const open: OpenStock = (s, p = period) => go(0, s, p);
  async function accountChange(action: "add" | "remove", changes: string[]) {
    if (!authReady || busyRef.current) return false;
    busyRef.current = true;
    mutationVersion.current++;
    setSyncBusy(true);
    const id = currentUser.current;
    try {
      const response = await fetch("/api/account/watchlist", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, symbols: changes }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not save watchlist.");
      if (currentUser.current === id) watch(data.symbols);
      return true;
    } catch (e) {
      notify(e instanceof Error ? e.message : "Could not save watchlist.");
      return false;
    } finally {
      busyRef.current = false;
      mutationVersion.current++;
      setSyncBusy(false);
    }
  }
  async function toggle(s: string, onlyAdd = false) {
    find("");
    if (onlyAdd && symbols.includes(s)) {
      notify(s + " is already on your watchlist");
      return;
    }
    const list = symbols.includes(s)
      ? symbols.filter((v) => v !== s)
      : [s, ...symbols];
    if (list.length > 30) {
      notify("Your watchlist holds up to 30 symbols.");
      return;
    }
    if (user) {
      if (!await accountChange(list.includes(s) ? "add" : "remove", [s])) return;
    } else {
      if (!authReady) return;
      watch(list);
      save("watch", list, true);
    }
    notify(
      s +
        (list.includes(s) ? " added to" : " removed from") +
        " your watchlist",
    );
  }
  async function add(s: string) {
    find("");
    try {
      const r = await fetch("/api/v2/" + analysis(s, "1mo"));
      if (!r.ok) throw Error();
      toggle(s, true);
    } catch {
      notify("Could not verify " + s + ". Check the ticker and try again.");
    }
  }
  const watchProps = {
    open,
    add: () => find("add"),
    symbols,
    remove: toggle,
    current: symbol,
  };
  const desk = { open, symbols, current: symbol, toggle, go };
  const alerts = useAlerts(symbols, view === 8, ready);
  return (
    <div className={dark ? "app dark" : "app"}>
      <header>
        <div className="wrap head">
          <button className="brand" onClick={() => go(0)}>
            <span className="mark">
              <i />
              <i />
              <i />
            </span>
            Stockie<span>PY</span>
          </button>
          <nav>
            {nav.map((name, i) => {
              const Icon = icons[i];
              return (
                <button
                  key={name}
                  aria-current={Math.min(view, 4) === i ? "page" : undefined}
                  onClick={() => go(i)}
                >
                  <Icon size={17} />
                  {name}
                </button>
              );
            })}
          </nav>
          <button
            className="search"
            onClick={() => find("search")}
            title="Search stocks"
          >
            <Search size={17} />
            <span>Search stocks…</span>
            <kbd>Ctrl K</kbd>
          </button>
          <button
            title={dark ? "Light mode" : "Dark mode"}
            className="mode icon"
            onClick={() => {
              theme(!dark);
              save("dark", !dark, true);
            }}
          >
            {dark ? <Sun size={20} /> : <Moon size={20} />}
          </button>
          <button
            className="icon inbox"
            title="Daily briefing and alerts"
            onClick={() => go(8)}
          >
            <Bell size={19} />
            {alerts.unread > 0 && <i />}
          </button>
          <Account user={user} recovery={recovery} onRecoveryDone={() => setRecovery(false)} busy={syncBusy || !authReady} onImport={() => {
            void accountChange("add", read("watch", [], true)).then((ok) => {
              if (ok) notify("Browser watchlist added to your account.");
            });
          }} />
        </div>
      </header>
      <main className="wrap">
        {view >= 4 && (
          <div className="deskNav">
            {tools.map((name, i) => {
              const Icon = toolIcons[i];
              return (
                <button
                  key={name}
                  aria-pressed={view === i + 4}
                  onClick={() => go(i + 4)}
                >
                  <Icon size={16} />
                  {name}
                </button>
              );
            })}
          </div>
        )}
        {view < 3 && (
          <div className="indices">
            {indices.map((s) => (
              <Tile key={s} symbol={s} index open={open} />
            ))}
          </div>
        )}
        {!view ? (
          <div className="dashboard">
            <div className="column">
              {a ? (
                <>
                  <Quote
                    a={a}
                    pending={period}
                    watched={symbols.includes(symbol)}
                    toggle={() => toggle(symbol)}
                    choose={(p) => go(0, symbol, p)}
                  />
                  <AnalysisPanel a={a} />
                  <DashboardScore symbol={symbol} go={go} />
                </>
              ) : (
                <section className="card missing">
                  <h2>
                    <ChartNoAxesColumnIncreasing />
                    {symbol}
                  </h2>
                  <Status {...data} />
                  {data.error && (
                    <button className="link" onClick={() => find("search")}>
                      Search for another symbol
                    </button>
                  )}
                </section>
              )}
            </div>
            <aside className="column">
              <Watch {...watchProps} more={() => go(1)} />
              <News symbol={symbol} more={() => go(2)} />
            </aside>
          </div>
        ) : view === 4 ? (
          <Screener {...desk} />
        ) : view === 5 ? (
          <Heatmap {...desk} />
        ) : view === 6 ? (
          <ResearchBrief key={symbol} {...desk} />
        ) : view === 7 ? (
          <Portfolio {...desk} />
        ) : view === 8 ? (
          <Briefing desk={desk} alerts={alerts} />
        ) : view === 1 ? (
          <Watch {...watchProps} />
        ) : view === 3 ? (
          <Earnings
            open={open}
            symbols={symbols}
            toggle={toggle}
            current={symbol}
          />
        ) : (
          <News symbol={symbol} />
        )}
        <footer>
          Stockie-PY 2.6 <em>·</em> Daily market data from Yahoo Finance{" "}
          <em>·</em> Personal research only
        </footer>
      </main>
      {finder && (
        <Finder
          add={finder === "add"}
          close={() => find("")}
          recents={recent}
          clear={() => {
            save("recent", []);
            history([]);
          }}
          pick={finder === "add" ? add : open}
        />
      )}
      {notice && (
        <div role="status" className="notice">
          {notice}
        </div>
      )}
    </div>
  );
}
