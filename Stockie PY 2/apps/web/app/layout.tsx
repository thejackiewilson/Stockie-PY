import "@fontsource-variable/inter";
import "./style.css";
export const metadata = {
  title: "Stockie PY — Market research",
  description:
    "Daily equity research, charts, technical indicators and company news.",
};
export default function Root({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
