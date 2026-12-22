import test from "node:test";
import assert from "node:assert/strict";
import { makeWatchlistHandler } from "../netlify/functions/watchlist.ts";

function setup(user = "alice") {
  const items = new Map();
  const store = {
    async get(key) { return items.get(key)?.data ?? null; },
    async getWithMetadata(key) { return items.get(key) ?? null; },
    async setJSON(key, data, condition) {
      const previous = items.get(key);
      if ((condition.onlyIfNew && previous) || (condition.onlyIfMatch && previous?.etag !== condition.onlyIfMatch)) return { modified: false };
      items.set(key, { data, etag: String(Number(previous?.etag ?? 0) + 1) });
      return { modified: true };
    },
  };
  const handler = makeWatchlistHandler({ getUser: async () => user ? { id: user } : null, getStore: () => store, verifyRequestOrigin: (req) => { if (req.headers.get("origin") !== "https://example.com") throw Error(); } });
  return { handler, items };
}
const request = (body, origin = "https://example.com") => new Request("https://example.com/api/account/watchlist", { method: "POST", headers: { origin }, body: JSON.stringify(body) });
const read = () => new Request("https://example.com/api/account/watchlist");

test("requires a signed-in user and rejects cross-origin writes", async () => {
  assert.equal((await setup(null).handler(read())).status, 401);
  assert.equal((await setup().handler(request({ action: "add", symbols: ["AAPL"] }, "https://other.com"))).status, 403);
});
test("persists changes and isolates accounts", async () => {
  const { handler, items } = setup();
  items.set("bob", { data: ["MSFT"], etag: "1" });
  assert.deepEqual(await (await handler(read())).json(), { symbols: [] });
  await handler(request({ action: "add", symbols: ["AAPL", "NVDA"] }));
  await handler(request({ action: "remove", symbols: ["AAPL"] }));
  const result = await handler(read());
  assert.equal(result.headers.get("cache-control"), "no-store");
  assert.deepEqual(await result.json(), { symbols: ["NVDA"] });
  assert.deepEqual(items.get("bob").data, ["MSFT"]);
});
test("validates symbols, actions, payload size and list limit", async () => {
  const { handler } = setup();
  for (const body of [{ action: "add", symbols: ["bad ticker"] }, { action: "replace", symbols: [] }, { action: "add", symbols: Array(31).fill("A") }, { action: "add", symbols: [], extra: "x".repeat(5000) }]) {
    assert.equal((await handler(request(body))).status, 400);
  }
  assert.equal((await handler(request({ action: "add", symbols: Array.from({ length: 30 }, (_, i) => `S${i}`) }))).status, 200);
  assert.equal((await handler(request({ action: "add", symbols: ["ONE"] }))).status, 400);
});
test("concurrent device updates do not overwrite one another", async () => {
  const { handler } = setup();
  const responses = await Promise.all([handler(request({ action: "add", symbols: ["AAPL"] })), handler(request({ action: "add", symbols: ["MSFT"] }))]);
  assert.deepEqual(responses.map((r) => r.status), [200, 200]);
  assert.deepEqual(new Set((await (await handler(read())).json()).symbols), new Set(["AAPL", "MSFT"]));
});
