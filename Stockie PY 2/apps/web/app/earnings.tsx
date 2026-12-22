import { useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  CalendarDays,
  ChartNoAxesColumn,
  ChevronLeft,
  ChevronRight,
  Clock3,
  Flame,
  Moon,
  Search,
  Snowflake,
  Star,
  Sun,
  X,
} from "lucide-react";
import type { components } from "../api";
import {
  day,
  Logo,
  number,
  OpenStock,
  pct,
  Status,
  tone,
  useData,
} from "./shared";
import "./earnings.css";
import { PriceTargets } from "./targets";

type Models = components["schemas"];
type EventRow = Models["Event"];
type Votes = Models["Votes"];
type Props = {
  current: string;
  open: OpenStock;
  symbols: string[];
  toggle: (s: string) => void;
};
const dateOf = (s: string) => new Date(s + "T12:00:00Z");
const shift = (s: string, n: number) =>
  new Date(dateOf(s).getTime() + n * 86400000).toISOString().slice(0, 10);
const fmt = (s: string, options: Intl.DateTimeFormatOptions) =>
  dateOf(s).toLocaleDateString("en-US", { timeZone: "UTC", ...options });
const short = (s: string) => fmt(s, { month: "short", day: "numeric" });
const monday = (s: string) => shift(s, -((dateOf(s).getUTCDay() + 6) % 7));
const ratingsUrl = (s: string) => "ratings/" + encodeURIComponent(s);
const scopeNames = ["$1B+ cap", "All companies", "Watchlist"];
const opinionColor = (r: string) =>
  r === "Buy" ? "up" : r === "Sell" ? "down" : r === "Hold" ? "hold" : "";

function AnalystDialog({
  initial,
  open,
  close,
}: {
  initial: string;
  open: OpenStock;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [symbol, setSymbol] = useState(initial);
  const [query, search] = useState(initial);
  const { value: v, error, retry } = useData<Votes>(ratingsUrl(symbol));
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  const counts = v ? [v.buy, v.hold, v.sell] : [];
  const total = counts.reduce((a, b) => a + b, 0);
  return (
    <dialog
      className="analysts"
      ref={dialog}
      aria-label="Analyst ratings"
      onCancel={close}
      onClick={(e) => {
        if (e.target === dialog.current) close();
      }}
    >
      <div className="analystBody">
        <div className="spread">
          <h2>Analyst ratings &amp; targets</h2>
          <button className="icon" onClick={close} title="Close ratings">
            <X size={18} />
          </button>
        </div>
        <form
          className="flex"
          onSubmit={(e) => {
            e.preventDefault();
            setSymbol(query.trim().toUpperCase());
          }}
        >
          <label className="earnSearch">
            <Search size={16} />
            <input
              autoFocus
              aria-label="Ticker for ratings"
              required
              pattern="[A-Za-z0-9\^][A-Za-z0-9.=_\^\-]{0,19}"
              value={query}
              onChange={(e) => search(e.target.value.toUpperCase())}
              onFocus={(e) => e.target.select()}
              placeholder="Ticker"
            />
          </label>
          <button className="outlined" type="submit">
            Look up
          </button>
        </form>
        <div className="spread">
          <h3>
            <Logo symbol={symbol} />
            {symbol}
          </h3>
          {v?.rating && (
            <span className={"vote " + opinionColor(v.rating)}>
              {v.rating} · {total} {total === 1 ? "rating" : "ratings"}
            </span>
          )}
        </div>
        <PriceTargets symbol={symbol} />
        {!v ? (
          <Status error={error} retry={retry} />
        ) : (
          <>
            {total ? (
              <>
                <div className="voteBar">
                  {counts.map((n, i) => (
                    <div key={i} style={{ width: (100 * n) / total + "%" }} />
                  ))}
                </div>
                {["Buy", "Hold", "Sell"].map((k, i) => (
                  <div key={k} className="voteLine">
                    <i />
                    {k}
                    <b>{counts[i]}</b>
                    <span>{number((counts[i] * 100) / total, 1)}%</span>
                  </div>
                ))}
                <p>
                  The most common current rating sets the label. Strong buys and
                  strong sells count with buys and sells. Ties are marked Mixed.
                </p>
              </>
            ) : (
              <p>
                No current analyst votes were returned for {symbol}. Check the
                ticker or try another company.
              </p>
            )}
            <p>Yahoo Finance · Retrieved {day(v.fetched.slice(0, 10))} UTC</p>
          </>
        )}
        <button className="link" onClick={() => open(symbol)}>
          Research {symbol} <ArrowUpRight size={15} />
        </button>
      </div>
    </dialog>
  );
}

function Rating({
  symbol,
  inspect,
}: {
  symbol: string;
  inspect: (s: string) => void;
}) {
  const { value: v, error } = useData<Votes>(ratingsUrl(symbol));
  return (
    <button
      className={"ratingCell " + (v?.rating ? opinionColor(v.rating) : "")}
      onClick={() => inspect(symbol)}
      aria-label={"Analyst breakdown for " + symbol}
      title={
        v?.rating
          ? v.buy + " buy · " + v.hold + " hold · " + v.sell + " sell"
          : "Current analyst ratings"
      }
    >
      {error ? (
        "Details"
      ) : !v ? (
        <i className="spinner" />
      ) : v.rating ? (
        <>
          <span className="vote">{v.rating}</span>
          <small>{v.buy + v.hold + v.sell}</small>
        </>
      ) : (
        <small>No data</small>
      )}
    </button>
  );
}

function SurpriseList({ open }: { open: OpenStock }) {
  const {
    value: h,
    error,
    retry,
  } = useData<Models["Highlights"]>("earnings/highlights");
  if (!h)
    return (
      <aside className="card streaks">
        <h2>Recent results</h2>
        <Status error={error} retry={retry} />
      </aside>
    );
  return (
    <aside className="card streaks">
      <div className="spread">
        <h2>Recent results</h2>
        <small>
          {short(h.start)} – {short(h.end)}
        </small>
      </div>
      {(["hot", "cold"] as const).map((key) => (
        <section key={key} className={key}>
          <h3>
            {key === "hot" ? (
              <>
                <Flame />
                Hot
              </>
            ) : (
              <>
                <Snowflake />
                Cold
              </>
            )}
            <small>
              {key === "hot" ? "Biggest EPS beats" : "Biggest EPS misses"}
            </small>
          </h3>
          {h[key].map((e) => (
            <button
              key={e.symbol + e.date}
              className="surpriseLink"
              onClick={() => open(e.symbol)}
              title={e.company + " · " + day(e.date)}
            >
              <Logo symbol={e.symbol} />
              <span>
                <b>{e.symbol}</b>
                <small>{e.company}</small>
              </span>
              <span>
                <b className={tone(e.surprise)}>{pct(e.surprise)}</b>
                <small>
                  {number(e.actual)} vs {number(e.estimate)}
                </small>
              </span>
            </button>
          ))}
          {!h[key].length && <p>No qualifying results.</p>}
        </section>
      ))}
      <p>
        Reported EPS vs. estimates over the last seven completed days. Ranked by
        surprise for companies with a market cap of $1B or more.
        {h.limited ? " Only the largest available reports are included." : ""}
      </p>
    </aside>
  );
}

function Report({
  e,
  open,
  watched,
  toggle,
  inspect,
}: {
  e: EventRow;
  open: OpenStock;
  watched: boolean;
  toggle: (s: string) => void;
  inspect: (s: string) => void;
}) {
  const Time =
    e.timing === "Before open"
      ? Sun
      : e.timing === "After close"
        ? Moon
        : Clock3;
  return (
    <div className="reportLine">
      <div className="firm">
        <button
          className="icon"
          aria-pressed={watched}
          title={
            (watched ? "Remove " : "Add ") +
            e.symbol +
            (watched ? " from watchlist" : " to watchlist")
          }
          onClick={() => toggle(e.symbol)}
        >
          <Star
            size={16}
            fill={watched ? "#ffbe39" : "none"}
            color={watched ? "#e8a21b" : undefined}
          />
        </button>
        <button
          className="companyLink"
          onClick={() => open(e.symbol)}
          title={"Research " + e.company}
        >
          <Logo symbol={e.symbol} />
          <span>
            <b>{e.symbol}</b>
            {e.quarter && <small>{e.quarter}</small>}
            <small>{e.company}</small>
          </span>
        </button>
      </div>
      <span className="session">
        <Time size={14} />
        {e.timing}
      </span>
      <span className="eps">
        <small>Est. EPS</small>
        {number(e.estimate)}
      </span>
      <span className="eps">
        <small>Actual</small>
        {number(e.actual)}
      </span>
      <span className={"eps " + tone(e.surprise)}>
        <small>Surprise</small>
        {pct(e.surprise)}
      </span>
      <Rating symbol={e.symbol} inspect={inspect} />
    </div>
  );
}

export function Earnings({ current, symbols, open, toggle }: Props) {
  const today = new Intl.DateTimeFormat("sv-SE", {
    timeZone: "America/New_York",
  }).format(new Date());
  const home = monday(
    shift(today, dateOf(today).getUTCDay() % 6 === 0 ? 2 : 0),
  );
  const [start, setStart] = useState(() => {
    const param = new URLSearchParams(window.location.search).get("week");
    return param &&
      /^20\d\d-\d\d-\d\d$/.test(param) &&
      Number.isFinite(+dateOf(param))
      ? monday(param)
      : home;
  });
  const [selected, select] = useState("");
  const [scope, filter] = useState(0);
  const [query, search] = useState("");
  const [limit, more] = useState(10);
  const [inspect, setInspect] = useState("");
  const {
    value: result,
    error,
    retry,
  } = useData<Models["Calendar"]>("earnings?start=" + start);
  const days = Array.from({ length: 7 }, (_, i) => shift(start, i));
  const keyword = query.trim().toLowerCase();
  const events = (result?.events ?? []).filter(
    (e) =>
      (scope === 0
        ? (e.cap ?? 0) >= 1e9
        : scope === 1 || symbols.includes(e.symbol)) &&
      (e.symbol + " " + e.company).toLowerCase().includes(keyword),
  );
  const visible = events.filter((e) => !selected || selected === e.date);
  function move(to: string, focus = "") {
    setStart(to);
    select(focus);
    more(10);
    const url = new URL(location.href);
    url.searchParams.set("week", to);
    window.history.replaceState(window.history.state, "", url);
  }
  return (
    <div className="earn">
      <div className="spread earnIntro">
        <div>
          <h1>Earnings</h1>
          <p>U.S. reporting calendar · Eastern time</p>
        </div>
        <button className="outlined" onClick={() => setInspect(current)}>
          <ChartNoAxesColumn size={17} />
          Ratings &amp; targets
        </button>
      </div>
      <section className="card weekBox" aria-label="Earnings calendar">
        <div className="spread weekTools">
          <div className="flex weekNav">
            <button
              className="icon"
              title="Previous week"
              onClick={() => move(shift(start, -7))}
            >
              <ChevronLeft size={18} />
            </button>
            <button
              className="icon"
              title="Next week"
              onClick={() => move(shift(start, 7))}
            >
              <ChevronRight size={18} />
            </button>
            <label className="dateJump" title="Go to date">
              <CalendarDays size={17} />
              {short(start)} – {day(days[6])}
              <input
                type="date"
                aria-label="Go to date"
                min="2001-01-01"
                max="2099-12-31"
                value={selected || start}
                onChange={(e) => {
                  const d = e.target.value;
                  if (d && e.target.validity.valid) move(monday(d), d);
                }}
              />
            </label>
            <button
              className="outlined"
              onClick={() => move(monday(today), today)}
            >
              Today
            </button>
          </div>
          <div className="ranges">
            {scopeNames.map((name, i) => (
              <button
                key={i}
                aria-pressed={scope === i}
                onClick={() => {
                  filter(i);
                  more(10);
                }}
              >
                {name}
              </button>
            ))}
          </div>
        </div>
        <div className="weekDays">
          {["", ...days].map((d) => {
            const count = d
              ? events.filter((e) => e.date === d).length
              : events.length;
            return (
              <button
                key={d}
                aria-pressed={selected === d}
                aria-label={
                  (d ? day(d) : "All week") + " · " + count + " reports"
                }
                className={d === today ? "today" : ""}
                onClick={() => {
                  select(d === selected ? "" : d);
                  more(10);
                }}
              >
                <span>{d ? fmt(d, { weekday: "short" }) : "All"}</span>
                <b>{d ? Number(d.slice(-2)) : "Week"}</b>
                <small>
                  {result ? count : "–"}{" "}
                  <span>{count === 1 ? "report" : "reports"}</span>
                </small>
              </button>
            );
          })}
        </div>
      </section>
      <div className="dashboard">
        <section className="card timeline">
          <div className="spread timelineTop">
            <h2>Company timeline</h2>
            <label className="earnSearch">
              <Search size={16} />
              <input
                type="search"
                aria-label="Filter this week"
                value={query}
                placeholder="Filter by ticker or name"
                onChange={(e) => {
                  search(e.target.value);
                  more(10);
                }}
              />
            </label>
          </div>
          {!result ? (
            <>
            <Status error={error} retry={retry} />
              {error && (
              <div>
              <p className="coverage">Stockie's calendar is unavailable. ATLAS shows up to 15 confirmed US earnings from the current week, regardless of the selected date or filters.</p>
              <iframe src="https://www.atlas-stocks.com/embed/earnings/week?market=US&amp;lang=en&amp;theme=dark&amp;rows=15" width="100%" height="1065" loading="lazy" title="Earnings calendar by ATLAS" style={{ border: 0, maxWidth: 640 }}>
              <a href="https://www.atlas-stocks.com/calendar/earnings">Earnings calendar by ATLAS</a>
              </iframe>
              <p><a href="https://www.atlas-stocks.com/calendar/earnings">Open ATLAS earnings calendar</a></p>
              </div>
            )}
            </>
          ) : (
            <>
              {result.limited && (
                <p className="coverage">
                  Busy week. Coverage is limited to the largest 500 entries in
                  the provider window.
                </p>
              )}
              {!visible.length ? (
                <div className="state">
                  <Clock3 />
                  No matching reports{" "}
                  {selected ? "on " + day(selected) : "this week"}.
                  <button
                    className="link"
                    onClick={() => {
                      filter(1);
                      search("");
                      select("");
                      more(10);
                    }}
                  >
                    Show all companies this week
                  </button>
                </div>
              ) : (
                <>
                  <div className="reportLine reportHead">
                    <span>Company</span>
                    <span>Time (ET)</span>
                    <span>Est. EPS</span>
                    <span>Actual</span>
                    <span>Surprise</span>
                    <span>Analysts</span>
                  </div>
                  {days.map((d) => {
                    const rows = visible
                      .slice(0, limit)
                      .filter((e) => e.date === d);
                    return !rows.length ? null : (
                      <section key={d} className="reportGroup">
                        <h3>
                          {fmt(d, {
                            weekday: "long",
                            month: "long",
                            day: "numeric",
                          })}
                          {d === today && <span>Today</span>}
                        </h3>
                        {rows.map((e) => (
                          <Report
                            key={e.symbol}
                            e={e}
                            open={open}
                            watched={symbols.includes(e.symbol)}
                            toggle={toggle}
                            inspect={setInspect}
                          />
                        ))}
                      </section>
                    );
                  })}
                  {limit < visible.length && (
                    <button className="all" onClick={() => more(limit + 10)}>
                      Show more · {visible.length - limit} remaining
                    </button>
                  )}
                </>
              )}
              <p className="coverage">
                Yahoo Finance ·{" "}
                {new Date(result.fetched).toLocaleString("en-US", {
                  timeZone: "America/New_York",
                  month: "short",
                  day: "numeric",
                  hour: "numeric",
                  minute: "2-digit",
                })}{" "}
                ET. Dates and times may change. EPS is shown as reported. A dash
                means no value is available. Select a rating to see current
                analyst votes.
              </p>
            </>
          )}
        </section>
        <SurpriseList open={open} />
      </div>
      {inspect && (
        <AnalystDialog
          initial={inspect}
          open={open}
          close={() => setInspect("")}
        />
      )}
    </div>
  );
}
