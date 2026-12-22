import type { OpenStock } from "./shared";
import "./earnings.css";

type Props = {
  current: string;
  open: OpenStock;
  symbols: string[];
  toggle: (s: string) => void;
};

export function Earnings(_props: Props) {
  return (
    <div className="earn" style={{ maxWidth: 720, marginInline: "auto" }}>
      <h1 style={{ marginBottom: 16 }}>Earnings</h1>
      <iframe
        src="https://www.atlas-stocks.com/embed/earnings/week?market=US&lang=en&theme=dark&rows=15"
        width="100%"
        height="1065"
        title="Earnings calendar by ATLAS"
        style={{ display: "block", border: 0, borderRadius: 12 }}
      >
        <a href="https://www.atlas-stocks.com/calendar/earnings">
          Open the ATLAS earnings calendar
        </a>
      </iframe>
      <p style={{ textAlign: "center", marginTop: 12 }}>
        <a href="https://www.atlas-stocks.com/calendar/earnings">
          Open the ATLAS earnings calendar
        </a>
      </p>
    </div>
  );
}
