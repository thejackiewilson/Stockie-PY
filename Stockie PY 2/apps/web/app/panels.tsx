import { useState } from "react";
import { PriceTargets } from "./targets";
import {
  ArrowRight,
  ArrowUpRight,
  ChartNoAxesCombined,
  Newspaper,
} from "lucide-react";
import {
  Data,
  Annuals,
  Feed,
  Status,
  day,
  number,
  signed,
  pct,
  tone,
  compact,
  useData,
} from "./shared";

function Reports({ symbol }: { symbol: string }) {
  const { value, error, retry } = useData<Annuals>(
    "fundamentals/" + encodeURIComponent(symbol),
  );
  if (!value) return <Status error={error} retry={retry} />;
  if (!value.reports.length)
    return <p>No annual statements were returned for {symbol}.</p>;
  return (
    <>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Fiscal year end</th>
              <th>Revenue</th>
              <th>YoY</th>
              <th>Net income</th>
              <th>YoY</th>
            </tr>
          </thead>
          <tbody>
            {value.reports.map((r) => (
              <tr key={r.date}>
                <td>
                  {r.date} · {r.currency}
                </td>
                <td>
                  {compact(r.revenue)}
                  <small>Δ {compact(r.revenueChange)}</small>
                </td>
                <td className={tone(r.revenueGrowth)}>
                  {pct(r.revenueGrowth)}
                </td>
                <td>
                  {compact(r.income)}
                  <small>Δ {compact(r.incomeChange)}</small>
                </td>
                <td className={tone(r.incomeGrowth)}>{pct(r.incomeGrowth)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Year-over-year growth requires a positive prior-year amount in the same
        currency. Δ shows the absolute change. {value.source} · Retrieved{" "}
        {day(value.fetched.slice(0, 10))}
      </p>
    </>
  );
}

function Distribution({ a }: { a: Data }) {
  const [show, set] = useState(false);
  if (!a.density.length)
    return (
      <p>
        Choose a period with at least two consecutive closes to compare daily
        returns.
      </p>
    );
  return (
    <>
      <div className="spread">
        <h3>Daily return density</h3>
        <button className="link" onClick={() => set(!show)}>
          {show ? "Show chart" : "Show table"}
        </button>
      </div>
      {show ? (
        <div className="scroll plot">
          <table>
            <thead>
              <tr>
                <th>From</th>
                <th>To</th>
                <th>Density</th>
              </tr>
            </thead>
            <tbody>
              {a.density.map((n, i) => (
                <tr key={i}>
                  <td>{pct(a.edges[i] * 100)}</td>
                  <td>{pct(a.edges[i + 1] * 100)}</td>
                  <td>{number(n)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <>
          <div className="hist">
            {a.density.map((n, i) => (
              <div
                key={i}
                title={
                  pct(100 * a.edges[i]) +
                  " to " +
                  pct(100 * a.edges[i + 1]) +
                  " · Density " +
                  number(n)
                }
                style={{
                  height: (100 * n) / Math.max(...a.density) + "%",
                  background: a.edges[i] < 0 ? "var(--red)" : "var(--green)",
                }}
              />
            ))}
          </div>
          <div className="spread">
            <small>{pct(a.edges[0] * 100)}</small>
            <small>Daily return</small>
            <small>{pct(a.edges.at(-1)! * 100)}</small>
          </div>
        </>
      )}
      <p>
        30 equal-width bins of close-to-close returns within the selected
        period. Density is measured per unit of fractional return.
      </p>
    </>
  );
}
export function AnalysisPanel({ a }: { a: Data }) {
  const [tab, set] = useState("Overview");
  const i = a.indicators,
    b = a.bars.at(-1)!;
  const info = [
    [
      "Moving averages (50 / 200)",
      number(b.ma50) + " / " + number(b.ma200),
      i.trend,
    ],
    ["RSI (14)", number(i.rsi), i.strength],
    ["MACD vs. zero", number(i.macd), i.zero],
    [
      "MACD vs. signal (12, 26, 9)",
      number(i.macd) + " / " + number(i.signal),
      i.momentum,
    ],
    [
      "Bollinger bands (20, 2)",
      [i.lower, i.middle, i.upper].map((v) => number(v)).join(" / "),
      "Lower · Mid · Upper",
    ],
    ["Stochastic (14, 3)", number(i.k) + " / " + number(i.d), "%K · %D"],
  ];
  const relation = (term: string, x: string, target: string) =>
    x === "Unavailable"
      ? term + " comparison is unavailable."
      : term +
        " is " +
        (x === "Equal" ? "equal to" : x.toLowerCase()) +
        " " +
        target +
        ".";
  return (
    <section className="card details">
      <div className="tabs">
        {["Overview", "Technicals", "Targets", "Fundamentals", "Returns"].map(
          (name) => (
            <button
              key={name}
              aria-pressed={tab === name}
              onClick={() => set(name)}
            >
              {name}
            </button>
          ),
        )}
      </div>
      <div className="inside">
        {tab === "Overview" ? (
          <>
            <div className="stats">
              {[
                ["Previous close", number(a.previous)],
                ["Day range", number(b.low) + " – " + number(b.high)],
                ["52-week range", number(a.low52) + " – " + number(a.high52)],
                ["Volume", compact(b.volume)],
              ].map(([k, v]) => (
                <div key={k}>
                  <small>{k}</small>
                  <strong>{v}</strong>
                </div>
              ))}
            </div>
            <h3>
              <ChartNoAxesCombined />
              Technical summary
            </h3>
            <div className="signals">
              {[
                ["MA 50 vs. MA 200", i.trend],
                ["RSI (14)", i.strength],
                ["MACD vs. signal", i.momentum],
              ].map(([k, v]) => (
                <div key={k}>
                  {k}
                  <span className={"tag " + v}>{v}</span>
                </div>
              ))}
            </div>
            <p>
              {relation(
                "The 50-session average",
                i.trend,
                "the 200-session average",
              )}{" "}
              {i.rsi == null
                ? "RSI is unavailable."
                : "RSI is " +
                  number(i.rsi) +
                  " (" +
                  i.strength.toLowerCase() +
                  ")."}{" "}
              {relation("MACD", i.zero, "zero")}{" "}
              {relation("MACD", i.momentum, "its signal line")}
            </p>
          </>
        ) : tab === "Technicals" ? (
          <>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Indicator</th>
                    <th>Value</th>
                    <th>Reading</th>
                  </tr>
                </thead>
                <tbody>
                  {info.map(([k, v, t]) => (
                    <tr key={k}>
                      <td>{k}</td>
                      <td>{v}</td>
                      <td>
                        <span className={"tag " + t}>{t}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p>
              As of {day(b.date)}. RSI and MACD use one trailing year of daily
              closes. A dash indicates insufficient history or an undefined
              result. RSI above 70 is overbought and below 30 is oversold.
            </p>
          </>
        ) : tab === "Targets" ? (
          <PriceTargets symbol={a.symbol} />
        ) : tab === "Fundamentals" ? (
          <Reports symbol={a.symbol} />
        ) : (
          <Distribution a={a} />
        )}
      </div>
    </section>
  );
}

export function News({ symbol, more }: { symbol: string; more?: () => void }) {
  const [filter, setFilter] = useState("All"),
    [grouped, setGroup] = useState(false);
  const [market, setMarket] = useState(false);
  const { value, error, retry } = useData<Feed[]>(
    "news?symbol=" + encodeURIComponent(market ? "" : symbol),
  );
  const groups = (value ?? []).filter(
    (g) => filter === "All" || g.source === filter,
  );
  const articles = groups
    .flatMap((g) => g.items)
    .sort(
      (a, b) => Date.parse(b.date || "1970") - Date.parse(a.date || "1970"),
    );
  const list = (items: Feed["items"]) =>
    items.map((n) => (
      <a
        key={n.url}
        href={n.url}
        target="_blank"
        rel="noopener noreferrer"
        className="article"
      >
        <small>
          {n.publisher}
          {n.date &&
            "  ·  " +
              new Date(n.date).toLocaleString("en-US", {
                day: "numeric",
                month: "short",
                hour: "numeric",
                minute: "2-digit",
              })}
        </small>
        <span>
          {n.title}
          <ArrowUpRight size={15} />
        </span>
      </a>
    ));
  return (
    <section className={"card news " + (more ? "" : "wide")}>
      <div className="spread">
        <h2>
          <Newspaper size={19} />
          Market news
        </h2>
        {more ? (
          <button className="link" onClick={more}>
            View all <ArrowRight size={14} />
          </button>
        ) : (
          <button className="outlined" onClick={() => setGroup(!grouped)}>
            {grouped ? "Latest first" : "Group by source"}
          </button>
        )}
      </div>
      {!more && (
        <div className="spread">
          <small>Yahoo Finance coverage</small>
          <div className="ranges">
            {[symbol, "Broad market"].map((name, j) => (
              <button
                key={name}
                aria-pressed={market === Boolean(j)}
                onClick={() => setMarket(Boolean(j))}
              >
                {name}
              </button>
            ))}
          </div>
        </div>
      )}
      {!more && (
        <div className="tabs">
          {["All", "Yahoo Finance", "Federal Reserve", "Reuters"].map((s) => (
            <button
              key={s}
              aria-pressed={filter === s}
              onClick={() => setFilter(s)}
            >
              {s}
            </button>
          ))}
        </div>
      )}
      {!value ? (
        <Status error={error} retry={retry} />
      ) : (
        <>
          {grouped
            ? groups.map((g) => (
                <div key={g.source}>
                  <h3>{g.source}</h3>
                  {list(g.items)}
                </div>
              ))
            : list(more ? articles.slice(0, 4) : articles)}
          {groups
            .filter(
              (g) =>
                !g.items.length &&
                (!more || g.source !== "Reuters" || !articles.length),
            )
            .map((g) => (
              <p key={g.source}>
                {g.source} ·{" "}
                {g.status === "Empty"
                  ? "No headlines"
                  : g.status === "Not configured"
                    ? "Connect an authorized RSS feed to enable this source."
                    : g.status}{" "}
                {g.status === "Unavailable" && (
                  <button className="link" onClick={retry}>
                    Retry
                  </button>
                )}
              </p>
            ))}
        </>
      )}
    </section>
  );
}
