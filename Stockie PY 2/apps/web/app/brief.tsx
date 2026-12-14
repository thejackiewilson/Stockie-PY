import { useState, useEffect } from "react";
import { ArrowUpRight, Newspaper } from "lucide-react";
import type { components } from "../api";
import { Desk, Breakdown, Profile, pathFor } from "./discover";
import { day, number, pct, Status, useData, read, save, Logo } from "./shared";
import "./brief.css";

type Digest = components["schemas"]["Digest"];
export const source = (s: string, section = "") =>
  "https://finance.yahoo.com/quote/" + encodeURIComponent(s) + "/" + section;
export function changes(p: Profile, prev: Profile | undefined) {
  if (!prev) return [];
  const rows: string[] = [];
  if (
    prev.price &&
    p.price &&
    prev.currency === p.currency &&
    p.price !== prev.price
  )
    rows.push(
      "Price " +
        pct(100 * (p.price / prev.price - 1)) +
        " since " +
        number(prev.price) +
        " " +
        (prev.currency || ""),
    );
  if (p.score != null && prev.score != null && p.score !== prev.score)
    rows.push(
      "Score " +
        prev.score +
        " → " +
        p.score +
        " (" +
        p.coverage +
        "% coverage)",
    );
  if (p.rating && prev.rating && p.rating !== prev.rating)
    rows.push("Analysts " + prev.rating + " → " + p.rating);
  if (
    p.target &&
    prev.target &&
    prev.currency === p.currency &&
    p.target !== prev.target
  )
    rows.push(
      "Average target " + number(prev.target) + " → " + number(p.target),
    );
  if (p.trend !== prev.trend && ![prev.trend, p.trend].includes("Unavailable"))
    rows.push("MA50 moved " + p.trend.toLowerCase() + " MA200");
  if (
    p.momentum !== prev.momentum &&
    ![prev.momentum, p.momentum].includes("Unavailable")
  )
    rows.push("MACD moved " + p.momentum.toLowerCase() + " its signal");
  if (p.upcoming && prev.upcoming !== p.upcoming)
    rows.push("Next earnings " + day(p.upcoming));
  return rows;
}

function Evidence({ p }: { p: Profile }) {
  const key = "lastBrief." + p.symbol;
  const [prev] = useState<Profile | undefined>(() =>
    read(key, undefined, true),
  );
  useEffect(() => {
    save(key, p, true);
  }, [key, p]);
  const differences = changes(p, prev);
  const stats: { good: boolean; text: string; url: string }[] = [];
  function add(value: number | null, text: string, path: string) {
    if (value != null && value !== 0)
      stats.push({ good: value > 0, text, url: source(p.symbol, path) });
  }
  add(
    p.growth,
    "Quarterly revenue changed " + pct(p.growth) + " year over year.",
    "financials/",
  );
  add(
    p.surprise,
    "EPS surprise was " +
      pct(p.surprise) +
      " for the quarter ended " +
      (p.quarter ? day(p.quarter) : "most recently") +
      ".",
    "analysis/",
  );
  if (["Above", "Below"].includes(p.trend))
    add(
      p.trend === "Above" ? 1 : -1,
      "The 50-session average is " +
        p.trend.toLowerCase() +
        " the 200-session average.",
      "history/",
    );
  if (["Above", "Below"].includes(p.momentum))
    add(
      p.momentum === "Above" ? 1 : -1,
      "MACD is " + p.momentum.toLowerCase() + " its signal line.",
      "history/",
    );
  add(
    p.upside,
    "The mean analyst target implies " +
      pct(p.upside) +
      " from the last quote.",
    "analysis/",
  );
  return (
    <>
      <div className="card labBlock">
        <div className="spread">
          <h2>
            <Logo symbol={p.symbol} />
            {p.symbol} · {p.name}
          </h2>
          <a
            className="link"
            target="_blank"
            rel="noreferrer"
            href={source(p.symbol)}
          >
            Quote <ArrowUpRight size={14} />
          </a>
        </div>
        <p>
          {number(p.price)} {p.currency} ·{" "}
          {p.quoted
            ? new Date(p.quoted).toLocaleString()
            : "Quote time unavailable"}{" "}
          · Daily indicators through {p.session || "—"}
        </p>
        <div className="cases">
          {[true, false].map((good) => (
            <div key={String(good)}>
              <h3 className={good ? "up" : "down"}>
                {good ? "Bull case" : "Bear case"}
              </h3>
              {stats
                .filter((s) => s.good === good)
                .map((s) => (
                  <a key={s.text} href={s.url} target="_blank" rel="noreferrer">
                    {s.text}
                    <ArrowUpRight size={13} />
                  </a>
                ))}
              {!stats.some((s) => s.good === good) && (
                <p>No matching signals among the available metrics.</p>
              )}
            </div>
          ))}
        </div>
        <div className="briefFact">
          <b>Upcoming catalyst</b>
          <a
            href={source(p.symbol, "analysis/")}
            target="_blank"
            rel="noreferrer"
          >
            {p.upcoming
              ? "Earnings " +
                (p.estimated ? "estimated for " : "scheduled for ") +
                day(p.upcoming)
              : "No upcoming date returned"}{" "}
            <ArrowUpRight size={14} />
          </a>
        </div>
        <div className="briefFact">
          <b>Analyst outlook</b>
          <a
            href={source(p.symbol, "analysis/")}
            target="_blank"
            rel="noreferrer"
          >
            {p.rating || "No rating"} · {p.analysts} votes · Mean target{" "}
            {number(p.target)} {p.currency} <ArrowUpRight size={14} />
          </a>
        </div>
        <div className="briefFact">
          <b>Since your last brief</b>
          <span>
            {!prev
              ? "First visit. This snapshot is saved in this browser."
              : differences.length
                ? differences.join(" · ")
                : "No changes in comparable metrics."}
          </span>
        </div>
      </div>
      <div className="card labBlock">
        <Breakdown p={p} />
      </div>
    </>
  );
}

export function ResearchBrief({ current, symbols, go, open }: Desk) {
  const [query, set] = useState(current);
  const req = useData<Profile>(pathFor(current));
  const news = useData<Digest>("brief/" + encodeURIComponent(current));
  const digest = news.value;
  const titles = digest?.items ?? [];
  const ranked = [...titles].sort(
    (a, b) => (b.confidence ?? 0) - (a.confidence ?? 0),
  );
  const counts = ["positive", "neutral", "negative"].map(
    (k) => titles.filter((n) => n.tone === k).length,
  );
  return (
    <>
      <div className="spread labTitle">
        <div>
          <h1>Research brief</h1>
          <p>Market signals and source-linked headlines for {current}</p>
        </div>
        <form
          className="briefForm"
          onSubmit={(e) => {
            e.preventDefault();
            go(6, query.toUpperCase());
          }}
        >
          <input
            aria-label="Research ticker"
            required
            maxLength={20}
            pattern="[A-Za-z0-9\^][A-Za-z0-9.=_\^\-]{0,19}"
            list="watchSymbols"
            value={query}
            onFocus={(e) => e.target.select()}
            onChange={(e) => set(e.target.value.toUpperCase())}
          />
          <datalist id="watchSymbols">
            {symbols.map((s) => (
              <option key={s} value={s} />
            ))}
          </datalist>
          <button className="primaryBtn">Get brief</button>
          <button
            className="outlined"
            type="button"
            onClick={() => open(current)}
          >
            Chart <ArrowUpRight size={15} />
          </button>
        </form>
      </div>
      <div className="dashboard">
        <div className="column">
          {req.value ? (
            <Evidence key={current} p={req.value} />
          ) : (
            <div className="card">
              <Status {...req} />
            </div>
          )}
        </div>
        <aside className="card labBlock">
          <h2>
            <Newspaper size={18} />
            Headline analysis
          </h2>
          {!digest ? (
            <Status {...news} />
          ) : !titles.length ? (
            <p>
              {digest.status === "Unavailable"
                ? "News unavailable"
                : "No recent headlines returned."}
            </p>
          ) : (
            <>
              {digest.model ? (
                <>
                  <p>
                    FinBERT classified {titles.length} related headlines
                    locally. The labels reflect headline wording and can be
                    wrong.
                  </p>
                  <div className="voteBar">
                    {counts.map((n, i) => (
                      <div
                        key={i}
                        style={{ width: (100 * n) / titles.length + "%" }}
                      />
                    ))}
                  </div>
                  <div className="spread">
                    <small>{counts[0]} positive</small>
                    <small>{counts[1]} neutral</small>
                    <small>{counts[2]} negative</small>
                  </div>
                  <p>
                    {counts[0] === counts[2]
                      ? "Positive and negative headlines are balanced."
                      : counts[0] > counts[2]
                        ? "Positive coverage outnumbers negative coverage."
                        : "Negative coverage outnumbers positive coverage."}{" "}
                    {counts[1] > titles.length / 2
                      ? "Most coverage is neutral."
                      : ""}
                  </p>
                </>
              ) : (
                <p>Local model unavailable. Showing original headlines.</p>
              )}
              {ranked.map((n) => (
                <a
                  key={n.url}
                  className="article"
                  target="_blank"
                  rel="noreferrer"
                  href={n.url}
                >
                  <small>
                    {n.publisher} ·{" "}
                    {n.date ? day(n.date.slice(0, 10)) : "Undated"}
                  </small>
                  <span>
                    {n.title}
                    <ArrowUpRight size={14} />
                  </span>
                  {n.tone && (
                    <small
                      className={
                        n.tone === "positive"
                          ? "up"
                          : n.tone === "negative"
                            ? "down"
                            : ""
                      }
                    >
                      {n.tone} · {number(100 * n.confidence!, 0)}% model
                      confidence
                    </small>
                  )}
                </a>
              ))}
            </>
          )}
        </aside>
      </div>
    </>
  );
}
