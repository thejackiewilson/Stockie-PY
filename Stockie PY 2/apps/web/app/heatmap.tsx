import { useState, useRef, useLayoutEffect, useEffect } from "react";
import { LayoutGrid, PanelsTopLeft, Maximize2, Minimize2 } from "lucide-react";
import type { Desk } from "./discover";
import {
  IndexSearch,
  includesCompany,
  allMembers,
  useIndex,
} from "./indexData";
import type { components } from "../api";
import { day, number, pct, compact, tone } from "./shared";
import { columns, pack } from "./treemap";
import "./map.css";

export type Market = components["schemas"]["Market"];
type Span = "day" | "week" | "month";
type Listing = components["schemas"]["Member"] & {
  quote?: Market;
  weight: number;
};
type Sector = {
  name: string;
  members: Listing[];
  weight: number;
  avg: number | null;
};
const range = { day: 3, week: 7, month: 15 };
const palette = [
  "#cf344d",
  "#ad3c52",
  "#81404f",
  "#534050",
  "#343f53",
  "#285058",
  "#226558",
  "#157956",
  "#098651",
];

function color(move: number | null, span: Span) {
  if (move === null) return "#566378";
  const v = Math.min(4, Math.ceil((4 * Math.abs(move)) / range[span]));
  return palette[4 + Math.sign(move) * v];
}
function bySector(list: Listing[], span: Span, weighted: boolean): Sector[] {
  const result = new Map<string, Listing[]>();
  for (const m of list) {
    if (!result.has(m.sector)) result.set(m.sector, []);
    result.get(m.sector)!.push(m);
  }
  return [...result]
    .map(([name, members]) => {
      let num = 0,
        den = 0,
        weight = 0;
      for (const m of members) {
        const move = m.quote?.[span];
        const w = weighted ? m.weight : 1;
        weight += w;
        if (move != null) {
          num += w * move;
          den += w;
        }
      }
      return {
        name,
        members: members.sort((a, b) => a.symbol.localeCompare(b.symbol)),
        weight,
        avg: den ? num / den : null,
      };
    })
    .sort((a, b) => (b.avg ?? -Infinity) - (a.avg ?? -Infinity));
}
function capText(cap?: number | null) {
  return cap ? "$" + compact(cap) : "Unavailable";
}

function Tile({
  m,
  span,
  open,
  box,
}: {
  m: Listing;
  span: Span;
  open: Desk["open"];
  box?: { x: number; y: number; width: number; height: number };
}) {
  const { symbol, name, quote } = m;
  const move = quote?.[span] ?? null;
  const size = box
    ? Math.floor(
        Math.min(
          36,
          box.width / (symbol.length * 0.75 + 0.6),
          box.height * 0.5,
          Math.sqrt(box.width * box.height) * 0.36,
        ),
      )
    : 12;
  const percent =
    !box ||
    (box.width >= (Math.abs(move ?? 0) >= 10 ? 53 : 47) && box.height >= 36);
  const showCap = box && box.width >= 116 && box.height >= 108;
  const info = [
    symbol,
    name,
    m.sector,
    pct(move),
    "Market cap " + capText(m.weight),
    quote
      ? day(quote.date) +
        " · " +
        number(quote.price) +
        " " +
        quote.currency +
        " · Relative volume " +
        number(quote.relativeVolume, 1) +
        "×"
      : "No quote",
  ].join(" · ");
  return (
    <button
      onClick={() => open(symbol)}
      aria-label={info}
      data-symbol={symbol}
      data-cap={m.weight || undefined}
      style={{
        background: color(move, span),
        ...(box
          ? { left: box.x, top: box.y, width: box.width, height: box.height }
          : {}),
      }}
    >
      <b style={{ fontSize: size, display: size < 9 ? "none" : undefined }}>
        {symbol}
      </b>
      {percent && (
        <span
          style={{
            fontSize: box
              ? Math.min(
                  18,
                  Math.floor(box.width / 4.6),
                  Math.max(10, Math.floor(box.height * 0.23)),
                )
              : undefined,
          }}
        >
          {pct(move)}
        </span>
      )}
      {showCap && <small>{capText(m.weight)}</small>}
    </button>
  );
}
const shortNames: Record<string, string> = {
  "Information Technology": "Technology",
  "Communication Services": "Communication",
  "Consumer Discretionary": "Discretionary",
  "Consumer Staples": "Staples",
};
const header = 26;
function CapMap({
  groups,
  open,
  span,
  zoom,
  focused,
}: {
  groups: Sector[];
  open: Desk["open"];
  span: Span;
  zoom: (name: string) => void;
  focused: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, resize] = useState(0);
  useLayoutEffect(() => {
    const observer = new ResizeObserver((entries) =>
      resize(Math.floor(entries[0].contentRect.width)),
    );
    observer.observe(ref.current!);
    return () => observer.disconnect();
  }, []);
  const count = groups.reduce((n, g) => n + g.members.length, 0);
  const height =
    count <= 3
      ? 220
      : Math.max(
          focused ? 510 : 260 + groups.length * header,
          Math.min(840, width * 0.61),
          Math.min(width < 500 ? 1080 : 750, count * 4),
        );
  const cols = width ? columns(groups, width, height, header) : [];
  return (
    <div ref={ref} className="sectorGrid capMap">
      {cols.map((col, i) => (
        <div key={i} style={{ width: col.width }}>
          {col.rows.map(({ group: g, height: h }) => (
            <section key={g.name}>
              <h3>
                <button
                  aria-label={focused ? "Show all sectors" : "Focus " + g.name}
                  onClick={() => {
                    zoom(focused ? "" : g.name);
                    if (
                      ref.current &&
                      ref.current.getBoundingClientRect().top < 0
                    )
                      ref.current.scrollIntoView({ block: "start" });
                  }}
                  title={
                    g.name +
                    " · " +
                    g.members.length +
                    " listings · " +
                    capText(g.weight) +
                    " · " +
                    pct(g.avg)
                  }
                >
                  {focused ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
                  <span>
                    {col.width < 240 ? shortNames[g.name] || g.name : g.name}
                  </span>
                  <small
                    style={{
                      color:
                        g.avg == null || g.avg === 0
                          ? "#a5b4c7"
                          : g.avg > 0
                            ? "#6ce2b1"
                            : "#ff8492",
                    }}
                  >
                    {pct(g.avg)}
                  </small>
                </button>
              </h3>
              <div className="mapTiles" style={{ height: h }}>
                {pack(g.members, col.width, h).map(({ item, ...box }) => (
                  <Tile
                    key={item.symbol}
                    m={item}
                    span={span}
                    box={box}
                    open={open}
                  />
                ))}
              </div>
            </section>
          ))}
        </div>
      ))}
    </div>
  );
}
function Grid({
  groups,
  span,
  open,
}: {
  groups: Sector[];
  span: Span;
  open: Desk["open"];
}) {
  return (
    <div className="sectorGrid equalMap">
      {groups.map((g) => (
        <section key={g.name}>
          <h3>
            {g.name}
            <small>{g.members.length}</small>
            <span>{pct(g.avg)}</span>
          </h3>
          <div className="mapTiles">
            {g.members.map((m) => (
              <Tile key={m.symbol} m={m} span={span} open={open} />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}

export function Heatmap({ open }: Desk) {
  const [span, set] = useState<Span>("day");
  const [filter, select] = useState("All stocks");
  const index = useIndex("market");
  const [weighted, weightByCap] = useState(true);
  const tip = useRef<HTMLDivElement>(null);
  function inspect(target: EventTarget, x?: number, y?: number) {
    const tile =
      target instanceof Element
        ? target.closest<HTMLButtonElement>(".mapTiles button")
        : null;
    const el = tip.current;
    if (!el) return;
    if (!tile) {
      el.hidden = true;
      return;
    }
    const rect = tile.getBoundingClientRect();
    const m = listings.find((m) => m.symbol === tile.dataset.symbol);
    if (!m) return;
    const px = x ?? rect.left + rect.width / 2,
      py = y ?? rect.top + rect.height / 2;
    if (el.dataset.symbol !== m.symbol || el.hidden) {
      el.dataset.symbol = m.symbol;
      el.textContent =
        m.symbol +
        "   " +
        pct(m.quote?.[span] ?? null) +
        "\n" +
        m.name +
        "\n" +
        m.sector +
        "\nMarket cap   " +
        capText(m.weight) +
        (m.quote
          ? "\n" +
            day(m.quote.date) +
            "   " +
            number(m.quote.price) +
            " " +
            m.quote.currency +
            "\nRelative volume   " +
            number(m.quote.relativeVolume, 1) +
            "×"
          : "");
    }
    el.hidden = false;
    el.style.left =
      Math.max(8, Math.min(px + 14, innerWidth - el.offsetWidth - 8)) + "px";
    el.style.top =
      (py + el.offsetHeight + 22 > innerHeight
        ? Math.max(8, py - el.offsetHeight - 12)
        : py + 14) + "px";
  }
  function dismiss() {
    if (tip.current) tip.current.hidden = true;
  }

  const [selection, choose] = useState(allMembers);
  const flags: Record<string, (m: Market) => boolean> = {
    "All stocks": () => true,
    "High volume": (m) => (m.relativeVolume ?? 0) >= 2,
    "Near high": (m) => m.nearHigh,
    "Near low": (m) => m.nearLow,
  };
  useEffect(() => {
    window.addEventListener("scroll", dismiss, true);
    return () => window.removeEventListener("scroll", dismiss, true);
  }, []);
  const listings = index.members
    .filter((m) => includesCompany(m, selection))
    .map((m) => ({
      ...m,
      quote: index.data[m.symbol],
      weight: index.data[m.symbol]?.marketCap ?? 0,
    }))
    .filter(
      (m) => filter === "All stocks" || (m.quote && flags[filter](m.quote)),
    );
  const rows = listings.flatMap((m) => (m.quote ? [m.quote] : []));
  const scored = rows
    .filter((m) => m[span] != null)
    .sort((a, b) => b[span]! - a[span]!);
  const mapped = weighted ? listings.filter((m) => m.weight > 0) : listings;
  const missing = weighted ? listings.filter((m) => !m.weight) : [];
  const groups = bySector(mapped, span, weighted);
  const dates = rows.map((r) => r.date).sort();
  const scale = range[span];
  return (
    <>
      <div className="spread labTitle">
        <div>
          <h1>Market heatmap</h1>
          <p>
            {index.description}{" "}
            <span className="marketDates">
              <em>· </em>
              {dates.length
                ? day(dates[0]) +
                  (dates[0] !== dates.at(-1) ? " – " + day(dates.at(-1)!) : "")
                : "Completed sessions"}
            </span>
          </p>
        </div>
        <div className="ranges">
          {(["day", "week", "month"] as Span[]).map((p, i) => (
            <button key={p} onClick={() => set(p)} aria-pressed={p === span}>
              {["1 day", "1 week", "1 month"][i]}
            </button>
          ))}
        </div>
      </div>
      <div className="marketLayout">
        <section className="card labBlock mapPanel">
          <div className="mapControls">
            <IndexSearch
              selection={selection}
              change={choose}
              sectors={index.sectors}
            />
            <div className="mapSwitch">
              <button aria-pressed={weighted} onClick={() => weightByCap(true)}>
                <PanelsTopLeft size={15} />
                Market cap
              </button>
              <button
                aria-pressed={!weighted}
                onClick={() => weightByCap(false)}
              >
                <LayoutGrid size={15} />
                Equal tiles
              </button>
            </div>
          </div>
          <div className="mapActions">
            <div className="mapTools">
              {Object.keys(flags).map((k) => (
                <button
                  key={k}
                  aria-pressed={filter === k}
                  onClick={() => select(k)}
                >
                  {k}
                </button>
              ))}
            </div>
            {index.status}
          </div>
          <div className="breadth">
            <strong>
              {listings.length} {listings.length === 1 ? "listing" : "listings"}
            </strong>
            <span className="up">
              {scored.filter((m) => m[span]! > 0).length} up
            </span>
            <span className="down">
              {scored.filter((m) => m[span]! < 0).length} down
            </span>
            <span>{scored.filter((m) => m[span] === 0).length} flat</span>
            {listings.length > scored.length && (
              <span>{listings.length - scored.length} unavailable</span>
            )}
            <div className="mapLegend" aria-label="Percentage change scale">
              <span>−{scale}%</span>
              {palette.map((c) => (
                <i key={c} style={{ background: c }} />
              ))}
              <span>+{scale}%</span>
            </div>
          </div>
          <div
            onPointerMove={(e) => {
              if (e.pointerType !== "touch")
                inspect(e.target, e.clientX, e.clientY);
            }}
            onPointerLeave={dismiss}
            onFocus={(e) => {
              if (e.target.matches(":focus-visible")) inspect(e.target);
            }}
            onBlur={dismiss}
            onKeyDown={(e) => {
              if (e.key === "Escape") dismiss();
            }}
          >
            {groups.length > 0 &&
              (weighted ? (
                <CapMap
                  groups={groups}
                  open={open}
                  span={span}
                  focused={!!selection.sector}
                  zoom={(sector) => choose({ ...selection, sector })}
                />
              ) : (
                <Grid groups={groups} span={span} open={open} />
              ))}
            {!!missing.length && (
              <>
                <p>
                  {missing.length} listings without market cap · shown
                  separately
                </p>
                <Grid
                  groups={bySector(missing, span, false)}
                  span={span}
                  open={open}
                />
              </>
            )}
            <div ref={tip} role="tooltip" className="capTip" hidden />
          </div>
          {!listings.length && !index.loading && (
            <div className="state">No stocks match these filters.</div>
          )}
          <p>
            {weighted
              ? "Tile area and sector returns use market cap. Select a sector heading to zoom."
              : "Tiles and sector returns have equal weights."}{" "}
            Color shows change over 1, 5 or 21 sessions. High volume starts at
            twice the prior 20-session average. Near means within 2% of the
            52-week extreme.
          </p>
        </section>
        <aside className="mapRanks">
          {["Top gainers", "Top decliners", "Relative volume"].map(
            (name, i) => {
              const items = (
                i === 0
                  ? scored.filter((m) => m[span]! > 0)
                  : i === 1
                    ? [...scored].reverse().filter((m) => m[span]! < 0)
                    : rows
                        .filter((m) => m.relativeVolume != null)
                        .sort((a, b) => b.relativeVolume! - a.relativeVolume!)
              ).slice(0, 5);
              return (
                <div key={name} className="card labBlock ranking">
                  <h2>{name}</h2>
                  {items.map((m) => (
                    <button
                      className="spread"
                      key={m.symbol}
                      onClick={() => open(m.symbol)}
                    >
                      <b>{m.symbol}</b>
                      <span className={i === 2 ? "" : tone(m[span])}>
                        {i === 2
                          ? number(m.relativeVolume, 2) + "×"
                          : pct(m[span])}
                      </span>
                    </button>
                  ))}
                  {!items.length && <p>No results</p>}
                </div>
              );
            },
          )}
        </aside>
      </div>
    </>
  );
}
