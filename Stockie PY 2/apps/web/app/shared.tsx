import { useEffect, useState } from "react";
import { CircleAlert, RotateCw } from "lucide-react";
import {
  siApple,
  siTesla,
  siMeta,
  siNvidia,
  siNetflix,
  siAmd,
  siBitcoin,
} from "simple-icons";
import type { components } from "../api";
type Types = components["schemas"];
export type Data = Types["Analysis"];
export type Period = Data["period"];
export type Feed = Types["Feed"];
export type Annuals = Types["Financials"];
export type Suggestion = Types["Suggestion"];
export type OpenStock = (symbol: string, period?: Period) => void;
export const periods: Period[] = [
  "1d",
  "5d",
  "1mo",
  "3mo",
  "6mo",
  "ytd",
  "1y",
  "2y",
  "5y",
  "10y",
];
export const label = (p: Period) => p.replace("mo", "m").toUpperCase();
export const number = (v: number | null, d = 2) =>
  v == null
    ? "—"
    : v.toLocaleString("en-US", {
        minimumFractionDigits: d,
        maximumFractionDigits: d,
      });
export const compact = (n: number | null) =>
  n == null
    ? "—"
    : n.toLocaleString("en-US", {
        notation: "compact",
        maximumFractionDigits: 2,
      });
export const signed = (n: number | null) =>
  n == null ? "—" : (n > 0 ? "+" : "") + number(n);
export const pct = (n: number | null) => (n == null ? "—" : signed(n) + "%");
export const tone = (n: number | null) => (!n ? "" : n > 0 ? "up" : "down");
export const day = (date: string) =>
  new Date(date + "T12:00:00").toLocaleDateString("en-US", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
export const analysis = (symbol: string, period: Period) =>
  "analysis/" + encodeURIComponent(symbol) + "?period=" + period;
export const names: Record<string, string> = {
  AAPL: "Apple",
  MSFT: "Microsoft",
  NVDA: "NVIDIA",
  AMZN: "Amazon",
  GOOGL: "Alphabet",
  GOOG: "Alphabet",
  TSLA: "Tesla",
  META: "Meta",
  NFLX: "Netflix",
  "^GSPC": "S&P 500",
  "^IXIC": "Nasdaq",
  "^DJI": "Dow Jones",
  "BTC-USD": "Bitcoin",
};
const logos: Record<string, typeof siApple> = {
  AAPL: siApple,
  NVDA: siNvidia,
  TSLA: siTesla,
  META: siMeta,
  NFLX: siNetflix,
  AMD: siAmd,
  "BTC-USD": siBitcoin,
};
export function Logo({ symbol }: { symbol: string }) {
  const logo = logos[symbol];
  return (
    <span className={"logo " + (symbol === "AAPL" ? "apple" : "")} aria-hidden>
      {logo ? (
        <svg
          viewBox="0 0 24 24"
          fill={symbol === "AAPL" ? "currentColor" : "#" + logo.hex}
        >
          <path d={logo.path} />
        </svg>
      ) : symbol === "MSFT" ? (
        <svg viewBox="0 0 21 21">
          {["#f25022", "#7fba00", "#00a4ef", "#ffb900"].map((c, i) => (
            <rect
              key={c}
              x={(i % 2) * 11}
              y={i > 1 ? 11 : 0}
              width="10"
              height="10"
              fill={c}
            />
          ))}
        </svg>
      ) : /^GOOGL?$/.test(symbol) ? (
        <b className="google">G</b>
      ) : symbol === "AMZN" ? (
        <b className="amazon">a</b>
      ) : (
        symbol.slice(0, 2)
      )}
    </span>
  );
}
export function useData<T>(path: string, refreshMs?: number) {
  const [item, set] = useState<{ path: string; value?: T; error?: string }>({
    path: "",
  });
  const [count, bump] = useState(0);
  useEffect(() => {
    if (!path) return;
    const c = new AbortController();
    fetch("/api/v2/" + path, { signal: c.signal, cache: "no-store" })
      .then(async (r) => {
        const result = await r.json();
        if (!r.ok)
          throw Error(
            typeof result.detail === "string"
              ? result.detail
              : "This request could not be completed.",
          );
        if (!c.signal.aborted) set({ path, value: result });
      })
      .catch((e) => {
        if (!c.signal.aborted)
          set({
            path,
            error:
              e instanceof SyntaxError || e instanceof TypeError
                ? "Unable to reach the data service."
                : e.message,
          });
      });
    const timer = refreshMs
      ? setTimeout(() => bump((n) => n + 1), refreshMs)
      : undefined;
    return () => {
      c.abort();
      clearTimeout(timer);
    };
  }, [path, count, refreshMs]);
  return {
    ...(path === item.path ? item : {}),
    retry: () => {
      set({ path: "" });
      bump((n) => n + 1);
    },
  };
}
export function Status({
  error,
  retry,
}: {
  error?: string;
  retry: () => void;
}) {
  return error ? (
    <div className="state" role="alert">
      <CircleAlert size={21} />
      {error}
      <button className="outlined" onClick={retry}>
        <RotateCw size={14} />
        Retry
      </button>
    </div>
  ) : (
    <div className="state" role="status">
      <i className="spinner" />
      Loading…
    </div>
  );
}
export function read<T>(key: string, fallback: T, local = false): T {
  try {
    return (
      JSON.parse(
        (local ? localStorage : sessionStorage).getItem(key) ?? "null",
      ) ?? fallback
    );
  } catch {
    return fallback;
  }
}
export function save(key: string, value: unknown, local = false) {
  try {
    (local ? localStorage : sessionStorage).setItem(key, JSON.stringify(value));
  } catch {
    /* storage may be disabled */
  }
}
