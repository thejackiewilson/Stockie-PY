export default {
  devIndicators: false,
  poweredByHeader: false,
  async rewrites() {
    return [
      {
        source: "/api/v2/:path*",
        destination: `${process.env.STOCKIE_API_URL || "http://127.0.0.1:8765"}/api/v2/:path*`,
      },
      { source: "/research/:symbol", destination: "/" },
      { source: "/watchlist", destination: "/" },
      { source: "/news", destination: "/" },
      { source: "/earnings", destination: "/" },
      ...["screener", "heatmap", "brief", "portfolio", "briefing"].map(
        (name) => ({ source: "/" + name, destination: "/" }),
      ),
    ];
  },
  async redirects() {
    return [
      { source: "/MarketNewsie", destination: "/news", permanent: false },
    ];
  },
};
