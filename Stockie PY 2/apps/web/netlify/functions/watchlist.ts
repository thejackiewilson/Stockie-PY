import { getStore } from "@netlify/blobs";
import { getUser, verifyRequestOrigin } from "@netlify/identity";

const ticker = /^[A-Z0-9^][A-Z0-9.=_^\-]{0,19}$/;
const headers = { "Cache-Control": "no-store" };

export function makeWatchlistHandler(deps: {
  getUser: typeof getUser;
  getStore: typeof getStore;
  verifyRequestOrigin: typeof verifyRequestOrigin;
}) {
  return async function handler(request: Request) {
    try {
      const user = await deps.getUser();
      if (!user) return Response.json({ error: "Sign in required." }, { status: 401, headers });
      const store = deps.getStore({ name: "watchlists", consistency: "strong" });
      const key = user.id;
      if (request.method === "GET") {
        const entry = await store.get(key, { type: "json" }) as string[] | null;
        return Response.json({ symbols: entry ?? [] }, { headers });
      }
      if (request.method !== "POST") return new Response(null, { status: 405, headers });
      try { deps.verifyRequestOrigin(request); }
      catch { return Response.json({ error: "Invalid request origin." }, { status: 403, headers }); }
      let input: { action?: string; symbols?: unknown };
      try {
        if (Number(request.headers.get("content-length")) > 4096) throw new Error();
        const body = await request.text();
        if (body.length > 4096) throw new Error();
        input = JSON.parse(body);
        if (!input || typeof input !== "object") throw new Error();
      } catch {
        return Response.json({ error: "Invalid request." }, { status: 400, headers });
      }
      if (!Array.isArray(input.symbols) || input.symbols.length > 30 ||
          !input.symbols.every((s: unknown) => typeof s === "string" && ticker.test(s)) ||
          !["add", "remove"].includes(input.action ?? "")) {
        return Response.json({ error: "Invalid symbols." }, { status: 400, headers });
      }
      for (let attempt = 0; attempt < 5; attempt++) {
        const current = await store.getWithMetadata(key, { type: "json" });
        const existing = (current?.data ?? []) as string[];
        const symbols = input.action === "add"
          ? [...new Set([...(input.symbols as string[]), ...existing])]
          : existing.filter((s) => !(input.symbols as string[]).includes(s));
        if (symbols.length > 30) return Response.json({ error: "Watchlist limit is 30 symbols." }, { status: 400, headers });
        const result = await store.setJSON(key, symbols, current ? { onlyIfMatch: current.etag } : { onlyIfNew: true });
        if (result.modified) return Response.json({ symbols }, { headers });
      }
      return Response.json({ error: "Watchlist changed. Please try again." }, { status: 409, headers });
    } catch {
      return Response.json({ error: "Account storage is unavailable. Please try again." }, { status: 503, headers });
    }
  };
}

export default makeWatchlistHandler({ getUser, getStore, verifyRequestOrigin });
export const config = { path: "/api/account/watchlist" };
