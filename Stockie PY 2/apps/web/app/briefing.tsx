import { useEffect, useState } from "react";
import { Bell, ArrowUpRight, CalendarDays, Newspaper } from "lucide-react";
import { changes } from "./brief";
import { dateNY, daysTo, Desk, Profile, Progress, useList } from "./discover";
import { day, Feed, number, pct, read, save, tone, Logo } from "./shared";
import "./briefing.css";

type Alert = {
  id: string;
  symbol: string;
  message: string;
  time: string;
  seen: boolean;
};
const defaults = {
  enabled: false,
  move: 3,
  days: 7,
  ratings: true,
  technicals: true,
};
type Settings = typeof defaults;
const configKey = "desk.alerts",
  historyKey = "desk.history",
  snapshotKey = "desk.lastVisit",
  observedKey = "desk.observed";
const interval = 15 * 60 * 1000;
type Snapshots = Record<string, Profile>;

export function events(
  p: Profile,
  prev: Profile | undefined,
  c: Settings,
  today: string,
) {
  const messages: string[] = [];
  if (p.daily != null && Math.abs(p.daily) >= c.move)
    messages.push("Daily move " + pct(p.daily) + " · " + p.session);
  if (p.upcoming && daysTo(p.upcoming) >= 0 && daysTo(p.upcoming) <= c.days)
    messages.push(
      "Earnings " + (p.estimated ? "estimated " : "") + day(p.upcoming),
    );
  const changed = changes(p, prev);
  messages.push(
    ...changed.filter(
      (text) =>
        (c.ratings && text.startsWith("Analysts")) ||
        (c.technicals && /^(MA50|MACD)/.test(text)),
    ),
  );
  if (c.technicals && p.rsi != null && (p.rsi > 70 || p.rsi < 30))
    messages.push(
      "RSI " + number(p.rsi, 1) + (p.rsi > 70 ? " above 70" : " below 30"),
    );
  return messages.map((message) => ({
    symbol: p.symbol,
    message,
    time: new Date().toISOString(),
    seen: false,
    id: [
      p.symbol,
      message.startsWith("Earnings") ? today : p.session || today,
      message,
    ].join("|"),
  }));
}

export function useAlerts(symbols: string[], active: boolean, ready: boolean) {
  const [config, configure] = useState(defaults),
    [history, update] = useState<Alert[]>([]);
  useEffect(() => {
    configure(read(configKey, defaults, true));
    update(read(historyKey, [], true));
  }, []);
  const req = useList<Profile>(
    ready && (active || config.enabled) ? symbols : [],
    "profile",
    interval,
  );
  useEffect(() => {
    if (!config.enabled || !Object.keys(req.data).length) return;
    const previous = read<Snapshots>(observedKey, {}, true);
    const items = Object.values(req.data).flatMap((p) =>
      events(p, previous[p.symbol], config, dateNY()),
    );
    const existing = read<Alert[]>(historyKey, [], true);
    const unique = items.filter(
      (alert) => !existing.some((old) => old.id === alert.id),
    );
    save(observedKey, { ...previous, ...req.data }, true);
    if (unique.length) {
      const next = [...unique, ...existing].slice(0, 100);
      save(historyKey, next, true);
      update(next);
    }
  }, [config, req.data]);
  const set = (next: Settings) => {
    configure(next);
    save(configKey, next, true);
  };
  function markRead() {
    const result = history.map((h) => ({ ...h, seen: true }));
    update(result);
    save(historyKey, result, true);
  }
  return {
    config,
    set,
    history,
    markRead,
    req,
    unread: history.filter((h) => !h.seen).length,
  };
}

function WatchNews({ symbols }: { symbols: string[] }) {
  const req = useList<Feed>(symbols, "headline", interval);
  const articles = Object.entries(req.data)
    .flatMap(([symbol, f]) =>
      f.items.slice(0, 2).map((n) => ({ ...n, symbol })),
    )
    .sort((a, b) => Date.parse(b.date || "1970") - Date.parse(a.date || "1970"))
    .filter((n, i, all) => all.findIndex((m) => m.url === n.url) === i)
    .slice(0, 8);
  return (
    <section className="card labBlock">
      <h2>
        <Newspaper size={18} />
        Watchlist news
      </h2>
      <Progress {...req} />
      {articles.map((n) => (
        <a
          className="article"
          key={n.url}
          href={n.url}
          target="_blank"
          rel="noreferrer"
        >
          <small>
            {n.symbol} · {n.publisher} ·{" "}
            {n.date ? new Date(n.date).toLocaleString() : "Undated"}
          </small>
          <span>
            {n.title}
            <ArrowUpRight size={15} />
          </span>
        </a>
      ))}
      {!articles.length && !req.waiting && <p>No headlines available.</p>}
    </section>
  );
}

export function Briefing({
  desk,
  alerts,
}: {
  desk: Desk;
  alerts: ReturnType<typeof useAlerts>;
}) {
  const { symbols, go, open } = desk;
  const { config, set, history, req, unread, markRead } = alerts;
  const [prev] = useState<Snapshots>(() => read(snapshotKey, {}, true));
  const [draft, edit] = useState(config);
  useEffect(() => {
    edit(config);
  }, [config]);
  useEffect(() => {
    if (Object.keys(req.data).length)
      save(snapshotKey, { ...prev, ...req.data }, true);
  }, [req.data, prev]);
  const rows = Object.values(req.data).sort(
    (a, b) => Math.abs(b.daily || 0) - Math.abs(a.daily || 0),
  );
  const up = rows.filter((p) => p.daily != null && p.daily > 0).length,
    down = rows.filter((p) => p.daily != null && p.daily < 0).length;
  const soon = rows
    .filter(
      (p) =>
        p.upcoming &&
        daysTo(p.upcoming) >= 0 &&
        daysTo(p.upcoming) <= config.days,
    )
    .sort((a, b) => a.upcoming!.localeCompare(b.upcoming!));
  const watched = rows.map((p) => ({ p, what: changes(p, prev[p.symbol]) }));
  return (
    <>
      <div className="spread labTitle">
        <div>
          <h1>Daily briefing</h1>
          <p>
            {day(dateNY())} · Personal watchlist · Latest available sessions
          </p>
        </div>
        <button className="outlined" onClick={() => go(1)}>
          Manage watchlist <ArrowUpRight size={15} />
        </button>
      </div>
      <div className="briefStats">
        {[
          ["Advancing", up],
          ["Declining", down],
          ["Reports in " + config.days + " days", soon.length],
          ["Unread alerts", unread],
        ].map(([s, n]) => (
          <div className="card" key={s}>
            <small>{s}</small>
            <strong>{n}</strong>
          </div>
        ))}
      </div>
      <div className="dashboard">
        <div className="column">
          <section className="card labBlock">
            <div className="spread">
              <h2>Since your last visit</h2>
              <small>
                {rows.length} of {symbols.length} loaded
              </small>
            </div>
            <Progress {...req} />
            {!symbols.length && (
              <p>Add stocks to your watchlist to start tracking changes.</p>
            )}
            {watched.map(({ p, what }) => (
              <div className="dailyRow" key={p.symbol}>
                <button onClick={() => open(p.symbol)}>
                  <Logo symbol={p.symbol} />
                  {p.symbol}
                </button>
                <div>
                  <b className={tone(p.daily)}>{pct(p.daily)}</b>
                  <small>{p.session ? day(p.session) : "No close"}</small>
                </div>
                <div>
                  <b>
                    {p.rating || "Unrated"} · RSI {number(p.rsi, 1)}
                  </b>
                  <small>
                    {!prev[p.symbol]
                      ? "First snapshot saved"
                      : what.length
                        ? what.join(" · ")
                        : "No comparable changes"}
                  </small>
                </div>
                <button className="link" onClick={() => go(6, p.symbol)}>
                  Brief <ArrowUpRight size={14} />
                </button>
              </div>
            ))}
            <p>
              Daily moves compare consecutive closes. Other changes compare this
              visit with the previous briefing saved in this browser.
            </p>
          </section>
          <section className="card labBlock">
            <h2>
              <CalendarDays size={18} />
              Upcoming earnings
            </h2>
            {soon.map((p) => (
              <button
                className="spread soon"
                key={p.symbol}
                onClick={() => go(6, p.symbol)}
              >
                <b>{p.symbol}</b>
                <span>
                  {p.estimated ? "Estimated · " : ""}
                  {day(p.upcoming!)}
                </span>
              </button>
            ))}
            {!soon.length && (
              <p>
                No reported dates within the next {config.days} days for the
                loaded companies.
              </p>
            )}
          </section>
          {!!symbols.length && <WatchNews symbols={symbols} />}
        </div>
        <aside className="column">
          <section className="card labBlock">
            <h2>
              <Bell size={18} />
              Watchlist alerts
            </h2>
            <form
              className="alertForm"
              onSubmit={(e) => {
                e.preventDefault();
                set(draft);
              }}
            >
              <label>
                <input
                  type="checkbox"
                  checked={draft.enabled}
                  onChange={(e) =>
                    edit({ ...draft, enabled: e.target.checked })
                  }
                />
                Enable in-app alerts
              </label>
              <label>
                Daily move ± %
                <input
                  aria-label="Daily move threshold"
                  type="number"
                  min=".1"
                  max="1000"
                  step=".1"
                  required
                  value={draft.move || ""}
                  onChange={(e) => edit({ ...draft, move: +e.target.value })}
                />
              </label>
              <label>
                Earnings window in days
                <input
                  aria-label="Earnings window"
                  type="number"
                  min="1"
                  max="90"
                  required
                  value={draft.days || ""}
                  onChange={(e) => edit({ ...draft, days: +e.target.value })}
                />
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={draft.ratings}
                  onChange={(e) =>
                    edit({ ...draft, ratings: e.target.checked })
                  }
                />
                Analyst rating changes
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={draft.technicals}
                  onChange={(e) =>
                    edit({ ...draft, technicals: e.target.checked })
                  }
                />
                MA, MACD and RSI signals
              </label>
              <button className="primaryBtn">Save alerts</button>
            </form>
            <p role="status">
              {config.enabled
                ? "Active · Checks every 15 minutes while Stockie is open."
                : "Alerts are off."}{" "}
              Price moves and technical signals use completed sessions.
            </p>
          </section>
          <section className="card labBlock">
            <div className="spread">
              <h2>Alert history</h2>
              {!!unread && (
                <button className="link" onClick={markRead}>
                  Mark all read
                </button>
              )}
            </div>
            {history.slice(0, 100).map((a) => (
              <button
                className="alertItem"
                key={a.id}
                onClick={() => go(6, a.symbol)}
              >
                <b>
                  {!a.seen ? "● " : ""}
                  {a.symbol}
                </b>{" "}
                {a.message}
                <small>{new Date(a.time).toLocaleString()}</small>
              </button>
            ))}
            {!history.length && (
              <p>No alerts yet. New matches will appear here.</p>
            )}
          </section>
        </aside>
      </div>
    </>
  );
}
