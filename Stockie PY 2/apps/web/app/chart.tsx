import { useState, useRef, useEffect, useId } from "react";
import {
  Check,
  Download,
  Maximize2,
  Minimize2,
  Table2,
  ChartSpline,
  Star,
  ArrowUpRight,
  ArrowDownRight,
} from "lucide-react";
import {
  Data,
  Period,
  day,
  number,
  signed,
  tone,
  pct,
  compact,
  label,
  periods,
  Logo,
  names,
} from "./shared";

export function Spark({ a }: { a: Data }) {
  const values = a.bars.map((b) => b.close);
  const min = Math.min(...values),
    range = Math.max(...values) - min || 1;
  const points = values
    .map((v, i) =>
      [
        (i * 100) / Math.max(1, values.length - 1),
        30 - (26 * (v - min)) / range,
      ].join(","),
    )
    .join(" ");
  const id = useId();
  return (
    <svg
      aria-hidden
      className={"spark " + tone(a.percent)}
      viewBox="0 0 100 36"
      preserveAspectRatio="none"
    >
      <defs>
        <linearGradient id={id} x2="0" y2="1">
          <stop stopColor="currentColor" stopOpacity=".17" />
          <stop offset="1" stopColor="currentColor" stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon
        points={"0,36 " + points + " 100,36"}
        fill={"url(#" + id + ")"}
      />
      <polyline
        points={points}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.7"
        vectorEffect="non-scaling-stroke"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  );
}
type Line = "close" | "ma50" | "ma200";
const colors = { close: "var(--blue)", ma50: "#e4972a", ma200: "#9464ee" };
const lines: Line[] = ["close", "ma50", "ma200"];
const titles = { close: "Price", ma50: "MA 50", ma200: "MA 200" };

function Plot({ a, show }: { a: Data; show: Record<Line, boolean> }) {
  const [hover, setHover] = useState<number | null>(null);
  const container = useRef<HTMLDivElement>(null);
  const [[w, h], size] = useState([800, 300]);
  useEffect(() => {
    const obs = new ResizeObserver(([e]) =>
      size([e.contentRect.width, e.contentRect.height]),
    );
    obs.observe(container.current!);
    return () => obs.disconnect();
  }, []);
  const b = a.bars,
    n = b.length,
    last = b[n - 1],
    active = hover === null ? null : Math.min(hover, n - 1);
  const visible = lines.filter((k) => show[k]);
  const values = b.flatMap((r) =>
    visible.map((k) => r[k]).filter((v) => v != null),
  );
  const lo = Math.min(...values),
    hi = Math.max(...values),
    span = hi - lo || hi * 0.06;
  const precision = Math.max(2, Math.min(8, 2 - Math.floor(Math.log10(span))));
  const fmt = (v: number) => number(v, precision);
  const tick = 10 ** Math.floor(Math.log10(span / 4));
  const step =
    ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((i) => i * tick >= span / 5) ??
      10) * tick;
  const bottom = Math.floor((lo - span * 0.05) / step) * step,
    top = Math.ceil((hi + span * 0.05) / step) * step;
  const right = Math.max(60, w - Math.max(64, fmt(hi).length * 7.6 + 15)),
    base = h - 30;
  const x = (i: number) =>
    n === 1 ? right / 2 : 5 + ((right - 11) * i) / (n - 1);
  const y = (v: number) => 12 + ((base - 12) * (top - v)) / (top - bottom);
  const lastY = y(last.close);
  const labels = Math.min(n, w < 500 ? 4 : 7);
  const idx = Array.from({ length: labels }, (_, j) =>
    Math.round((j * (n - 1)) / Math.max(1, labels - 1)),
  );
  const dateLabel = (date: string) =>
    new Date(date + "T12:00:00").toLocaleDateString(
      "en-US",
      n > 180
        ? { year: "numeric", month: "short" }
        : { month: "short", day: "numeric" },
    );
  const paths = visible.map((key) => ({
    key,
    d: b
      .map((r, i) =>
        r[key] == null
          ? ""
          : (i && b[i - 1][key] != null ? "L" : "M") +
            x(i).toFixed(2) +
            "," +
            y(r[key]).toFixed(2),
      )
      .join(" "),
  }));
  return (
    <div
      className="plot"
      ref={container}
      tabIndex={0}
      role="group"
      aria-label="Price chart. Use left and right arrow keys to inspect sessions."
      onKeyDown={(e) => {
        if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          e.preventDefault();
          setHover(
            Math.max(
              0,
              Math.min(
                n - 1,
                (active ?? n - 1) + (e.key === "ArrowLeft" ? -1 : 1),
              ),
            ),
          );
        }
        if (e.key === "Escape") setHover(null);
      }}
      onPointerMove={(e) =>
        setHover(
          Math.max(
            0,
            Math.min(
              n - 1,
              Math.round(
                ((e.clientX -
                  e.currentTarget.getBoundingClientRect().left -
                  5) /
                  (right - 11)) *
                  (n - 1),
              ),
            ),
          ),
        )
      }
      onPointerLeave={() => setHover(null)}
      onBlur={() => setHover(null)}
    >
      <svg width="100%" height="100%" aria-hidden>
        <defs>
          <linearGradient id="area" x2="0" y2="1">
            <stop stopColor="var(--blue)" stopOpacity=".19" />
            <stop offset="1" stopColor="var(--blue)" stopOpacity=".01" />
          </linearGradient>
        </defs>
        {Array.from(
          { length: Math.round((top - bottom) / step) + 1 },
          (_, j) => {
            const v = bottom + j * step,
              yy = y(v);
            return (
              <g key={j}>
                <path
                  d={`M5 ${yy}H${right}`}
                  stroke="var(--line)"
                  strokeDasharray="4 4"
                />
                {Math.abs(lastY - yy) > 21 && (
                  <text x={w - 2} y={yy + 4} textAnchor="end">
                    {number(
                      v,
                      Math.min(
                        8,
                        Math.max(0, 1 - Math.floor(Math.log10(step))),
                      ),
                    ).replace(/\.0+$/, "")}
                  </text>
                )}
              </g>
            );
          },
        )}
        {idx.map((i, j) => (
          <text
            key={i}
            x={x(i)}
            y={h - 4}
            textAnchor={
              n === 1
                ? "middle"
                : j === 0
                  ? "start"
                  : j === idx.length - 1
                    ? "end"
                    : "middle"
            }
          >
            {dateLabel(b[i].date)}
          </text>
        ))}
        {n > 1 && (
          <path
            d={paths[0].d + ` L${x(n - 1)} ${base} H5Z`}
            fill="url(#area)"
          />
        )}
        {paths.map(({ key, d }) => (
          <path
            key={key}
            d={d}
            fill="none"
            stroke={colors[key]}
            strokeWidth={key === "close" ? 2.3 : 1.65}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        ))}
        <path
          d={`M${x(n - 1)} ${lastY} H${right + 3}`}
          stroke={colors.close}
          strokeDasharray="3 3"
        />
        <circle
          cx={x(n - 1)}
          cy={lastY}
          r={4.6}
          stroke="var(--card)"
          strokeWidth={2}
          fill={colors.close}
        />
        <rect
          x={right + 3}
          y={lastY - 11}
          width={w - right - 3}
          height={22}
          rx={5}
          fill={colors.close}
        />
        <text
          x={(right + w + 3) / 2}
          y={lastY + 4}
          textAnchor="middle"
          style={{ fill: "white", fontWeight: 650 }}
        >
          {fmt(last.close)}
        </text>
        {active !== null && (
          <g>
            <path
              d={`M${x(active)} 5V${base}`}
              stroke="var(--muted)"
              strokeDasharray="4 3"
            />
            <circle
              cx={x(active)}
              cy={y(b[active].close)}
              r="5"
              stroke="var(--card)"
              strokeWidth="2"
              fill={colors.close}
            />
          </g>
        )}
      </svg>
      {active !== null && (
        <div
          className="tip"
          aria-live="polite"
          style={{
            left: Math.max(
              0,
              Math.min(w - 164, x(active) + (x(active) > w * 0.55 ? -171 : 14)),
            ),
          }}
        >
          <strong>{day(b[active].date)}</strong>
          {visible.map((k) => (
            <div key={k}>
              {titles[k]}{" "}
              <b>{b[active][k] == null ? "—" : fmt(b[active][k]!)}</b>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export function Quote({
  a,
  choose,
  watched,
  toggle,
  pending,
}: {
  pending: Period;
  a: Data;
  choose: (p: Period) => void;
  watched: boolean;
  toggle: () => void;
}) {
  const [table, setTable] = useState(false),
    [full, setFull] = useState(false);
  const [show, update] = useState({ close: true, ma50: true, ma200: true });
  const last = a.bars.at(-1)!;
  useEffect(() => {
    if (!full) return;
    function key(e: KeyboardEvent) {
      if (e.key === "Escape") setFull(false);
    }
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, [full]);
  function download() {
    const csv = [
      "Date,Close,MA50,MA200,High,Low,Volume",
      ...a.bars.map((r) =>
        [r.date, r.close, r.ma50, r.ma200, r.high, r.low, r.volume].join(","),
      ),
    ].join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const el = document.createElement("a");
    el.href = url;
    el.download = a.symbol + "-" + a.period + ".csv";
    el.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  }
  return (
    <section className={"card quote " + (full ? "full" : "")}>
      <div className="spread">
        <div className="company flex">
          <Logo symbol={a.symbol} />
          <div>
            <h1>
              {names[a.symbol] && a.symbol.startsWith("^")
                ? names[a.symbol]
                : a.name}
            </h1>
            <span>
              {a.symbol} <em>·</em> {a.exchange} <em>·</em> {a.currency}
            </span>
          </div>
        </div>
        <div className="actions flex">
          <button
            title={watched ? "Remove from watchlist" : "Add to watchlist"}
            aria-pressed={watched}
            onClick={toggle}
          >
            <Star
              size={18}
              color={watched ? "#e8a21b" : undefined}
              fill={watched ? "#ffbe39" : "none"}
            />
          </button>
          <button title="Download CSV" onClick={download}>
            <Download size={17} />
          </button>
          <button
            title={full ? "Exit full screen" : "Expand chart"}
            onClick={() => setFull(!full)}
          >
            {full ? <Minimize2 size={17} /> : <Maximize2 size={17} />}
          </button>
        </div>
      </div>
      <div className="priceRow flex">
        <strong>
          {a.currency === "USD" && !a.symbol.startsWith("^") ? "$" : ""}
          {number(last.close, last.close < 1 ? 6 : 2)}
        </strong>
        <span className={"change " + tone(a.percent)}>
          {a.percent != null &&
            (a.percent > 0 ? (
              <ArrowUpRight size={16} />
            ) : a.percent < 0 ? (
              <ArrowDownRight size={16} />
            ) : null)}
          {signed(a.change)} ({pct(a.percent)})
        </span>
        <small>1D</small>
      </div>
      <div className="asof">
        {a.adjusted ? "Adjusted close" : "Close"} · {day(last.date)} · {a.zone}{" "}
        · {a.source}
      </div>
      <div className="spread toolbar">
        <div className="ranges">
          {periods.map((p) => (
            <button
              key={p}
              onClick={() => choose(p)}
              aria-pressed={p === a.period}
            >
              {label(p)}
            </button>
          ))}
        </div>
        <button
          className="icon"
          title={table ? "Show price chart" : "Show price table"}
          onClick={() => setTable(!table)}
        >
          {table ? <ChartSpline size={18} /> : <Table2 size={17} />}
        </button>
      </div>
      {pending !== a.period ? (
        <div className="plot state" role="status">
          <i className="spinner" />
          Loading {label(pending)}…
        </div>
      ) : table ? (
        <div className="plot scroll">
          <table>
            <thead>
              <tr>
                {["Date", "Close", "MA 50", "MA 200", "Volume"].map((t) => (
                  <th key={t}>{t}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {a.bars
                .slice()
                .reverse()
                .map((b) => (
                  <tr key={b.date}>
                    <td>{b.date}</td>
                    <td>{number(b.close)}</td>
                    <td>{number(b.ma50)}</td>
                    <td>{number(b.ma200)}</td>
                    <td>{compact(b.volume)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      ) : (
        <Plot a={a} show={show} />
      )}
      <div className="legend flex">
        {lines.map((k) => (
          <button
            key={k}
            disabled={k === "close" || table}
            aria-pressed={show[k]}
            onClick={() => update({ ...show, [k]: !show[k] })}
          >
            <i style={{ background: show[k] ? colors[k] : "transparent" }}>
              {show[k] && <Check size={11} strokeWidth={3} />}
            </i>
            {titles[k]}
          </button>
        ))}
        {a.periodReturn !== null && (
          <span>
            {label(a.period)} return{" "}
            <b className={tone(a.periodReturn)}>{pct(a.periodReturn)}</b>
          </span>
        )}
      </div>
      {a.gaps > 0 && (
        <small>
          {a.gaps} gaps in reported closes. Returns across gaps are excluded.
        </small>
      )}
    </section>
  );
}
