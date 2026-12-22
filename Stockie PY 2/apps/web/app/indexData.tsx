import { useEffect, useState } from "react";
import { Search } from "lucide-react";
import type { components } from "../api";
import { Status, day } from "./shared";

type IndexView = components["schemas"]["IndexView"];
type Data = {
  market: components["schemas"]["Market"];
  profile: components["schemas"]["Profile"];
};

export function useIndex<K extends keyof Data>(view: K, enabled = true) {
  const [value, set] = useState<IndexView>();
  const [error, fail] = useState(false);
  const [attempt, bump] = useState(0);
  useEffect(() => {
    if (!enabled) return;
    const c = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function load() {
      let interval = 60000;
      try {
        const response = await fetch("/api/v2/sp500?view=" + view, {
          cache: "no-store",
          signal: c.signal,
        });
        if (!response.ok) throw Error();
        const result: IndexView = await response.json();
        if (c.signal.aborted) return;
        set(result);
        fail(false);
        interval = result.refreshing ? 5000 : 900000;
      } catch {
        if (!c.signal.aborted) fail(true);
      }
      if (!c.signal.aborted) timer = setTimeout(load, interval);
    }
    load();
    return () => {
      c.abort();
      clearTimeout(timer);
    };
  }, [enabled, view, attempt]);
  const members = value?.members ?? [];
  const sectors = [...new Set(members.map((m) => m.sector))].sort();
  const companies = new Set(members.map((m) => m.issuer)).size;
  const description = value
    ? `S&P 500 · ${companies} companies · ${members.length} listings · ${sectors.length} sectors`
    : "S&P 500";
  const data = (value?.values ?? {}) as Partial<Record<string, Data[K]>>;
  const count = Object.keys(data).length;
  const status = value ? (
    <div className="loadLine indexStatus" role="status">
      <span
        title={"Constituent list checked " + day(value.checked.slice(0, 10))}
      >
        {count} / {members.length} {view === "profile" ? "profiles" : "stocks"} loaded
      </span>
      {value.oldest && (
        <span>
          Oldest snapshot{" "}
          {new Date(value.oldest).toLocaleString("en-US", {
            month: "short",
            day: "numeric",
            hour: "numeric",
            minute: "2-digit",
          })}
        </span>
      )}
      {!!value.stale && <span>{value.stale} older than 4 hours</span>}
      {error ? (
        <button className="link" onClick={() => bump((x) => x + 1)}>
          Offline · Retry
        </button>
      ) : value.refreshing ? (
        <span>
          <i className="spinner" /> Updating · {value.remaining} left
        </span>
      ) : value.limited ? (
        <span>Provider limit reached · retrying later</span>
      ) : count < members.length ? (
        <span>Missing data shown as — · retrying later</span>
      ) : null}
    </div>
  ) : (
    <Status
      error={error ? "Unable to load the S&P 500." : undefined}
      retry={() => bump((x) => x + 1)}
    />
  );
  return {
    members,
    sectors,
    description,
    data,
    status,
    loading: !value || value.refreshing,
  };
}

export const allMembers = { query: "", sector: "" };
export function includesCompany(
  m: { symbol: string; name: string; sector?: string },
  selection: typeof allMembers,
) {
  const q = selection.query.trim().toUpperCase();
  return (
    (!selection.sector || m.sector === selection.sector) &&
    (m.symbol.includes(q.replaceAll(".", "-")) ||
      m.name.toUpperCase().includes(q))
  );
}
export function IndexSearch({
  selection,
  change,
  sectors,
}: {
  selection: typeof allMembers;
  change: (s: typeof allMembers) => void;
  sectors: string[];
}) {
  return (
    <div className="indexSearch">
      <label>
        <Search size={15} />
        <input
          aria-label="Find company or ticker"
          placeholder="Find company or ticker"
          type="search"
          value={selection.query}
          onChange={(e) => change({ ...selection, query: e.target.value })}
        />
      </label>
      <select
        aria-label="Sector"
        value={selection.sector}
        onChange={(e) => change({ ...selection, sector: e.target.value })}
      >
        <option value="">All sectors</option>
        {sectors.map((s) => (
          <option key={s}>{s}</option>
        ))}
      </select>
      {(selection.query || selection.sector) && (
        <button className="link" onClick={() => change(allMembers)}>
          Clear
        </button>
      )}
    </div>
  );
}

