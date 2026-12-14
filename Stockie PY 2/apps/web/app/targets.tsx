import { ArrowDownRight, ArrowUpRight } from "lucide-react";
import type { components } from "../api";
import { number, pct, Status, tone, useData } from "./shared";
import "./targets.css";

type Snapshot = components["schemas"]["PriceTargets"];

function price(value: number | null, unit: string | null) {
  if (value == null) return "—";
  const digits = Math.max(2, Math.min(8, 2 - Math.floor(Math.log10(value))));
  return (unit === "USD" ? "$" : "") + number(value, digits);
}

function time(iso: string) {
  return new Date(iso).toLocaleString("en-US", {
    timeZone: "America/New_York",
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
    timeZoneName: "short",
  });
}

export function PriceTargets({ symbol }: { symbol: string }) {
  const {
    value: quote,
    error,
    retry,
  } = useData<Snapshot>("targets/" + encodeURIComponent(symbol), 60000);
  const change = quote?.average?.changePct;
  const targets = [quote?.low, quote?.average, quote?.high];
  return (
    <section className="priceTargets" aria-label="Analyst price targets">
      <div className="spread targetHeader">
        <h3>Analyst price targets</h3>
        {quote?.currency && <small>{quote.currency}</small>}
      </div>
      {!quote ? (
        <Status
          error={error ? "Price targets are unavailable." : undefined}
          retry={retry}
        />
      ) : (
        <>
          <div className="targetQuote">
            <div>
              <small>Current price</small>
              <strong>{price(quote.current, quote.currency)}</strong>
            </div>
            {change != null && (
              <span className={"potential " + tone(change)}>
                {change > 0 ? (
                  <ArrowUpRight size={16} />
                ) : change < 0 ? (
                  <ArrowDownRight size={16} />
                ) : null}
                {change === 0
                  ? "At average target"
                  : number(Math.abs(change)) +
                    "% " +
                    (change > 0 ? "upside" : "downside") +
                    " to average"}
              </span>
            )}
          </div>
          {targets.some(Boolean) ? (
            <div className="targetGrid">
              {targets.map((target, i) => (
                <div key={i}>
                  <small>{["Low", "Average", "High"][i]}</small>
                  <b>{price(target?.price ?? null, quote.currency)}</b>
                  <span className={tone(target?.changePct ?? null)}>
                    {pct(target?.changePct ?? null)}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p>No analyst price targets were returned for {symbol}.</p>
          )}
          {quote.current == null && targets.some(Boolean) && (
            <p>No current price is available to calculate potential changes.</p>
          )}
          <small className="targetSource">
            Yahoo Finance ·{" "}
            {quote.quotedAt
              ? "Regular session, " + time(quote.quotedAt)
              : "Retrieved " +
                time(quote.fetched) +
                " · Quote time unavailable"}
            . Prices may be delayed.
          </small>
        </>
      )}
    </section>
  );
}
