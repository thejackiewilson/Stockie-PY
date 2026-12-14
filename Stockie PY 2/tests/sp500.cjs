// Against the local app. All browser storage is ephemeral.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const { mkdirSync } = require("node:fs");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const base = "http://127.0.0.1:3210";
  const p = await browser.newPage({ viewport: { width: 1440, height: 960 } });
  const errors = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.setDefaultTimeout(12000);
  mkdirSync(".qa", { recursive: true });
  const click = (name) =>
    p.getByRole("button", { name, exact: true }).first().click();
  const search = (q) => p.getByLabel("Find company or ticker").fill(q);
  const sector = (s) => p.getByLabel("Sector", { exact: true }).selectOption(s);
  const check = async (name) => {
    for (const width of [1440, 390, 900, 1120]) {
      await p.setViewportSize({ width, height: 950 });
      await p.waitForTimeout(130);
      if (width === 1440 || width === 390)
        await p.screenshot({ path: ".qa/" + name + width + ".png" });
      assert.ok(
        await p.evaluate(() => document.body.scrollWidth <= innerWidth + 1),
        name + " overflow " + width,
      );
    }
    await p.setViewportSize({ width: 1440, height: 960 });
  };
  try {
    const index = await (
      await p.request.get(base + "/api/v2/sp500?view=profile")
    ).json();
    const { members, values } = index;
    const symbols = members.map((m) => m.symbol).sort();
    const total = symbols.length;
    assert.equal(new Set(members.map((m) => m.issuer)).size, 500);
    assert.equal(new Set(symbols).size, total);
    assert.equal(new Set(members.map((m) => m.sector)).size, 11);
    console.log(
      total,
      "listings",
      Object.keys(values).length,
      "profiles",
      Object.values(values).filter((p) => p.score != null).length,
      "scored",
    );
    await p.goto(base + "/screener");
    const items = p.locator(".screenItem");
    await items.first().waitFor();
    await check("indexScreen");
    await p.locator(".scoreBtn").first().click();
    assert.equal(await p.locator(".factor").count(), 5);
    const all = [];
    for (let i = 0; i < Math.ceil(total / 50); i++) {
      if (i) await click("Next");
      all.push(
        ...(await p.locator(".screenItem .screenCompany b").allTextContents()),
      );
    }
    assert.deepEqual(all.sort(), symbols);
    await search("brk.b");
    assert.equal(await items.count(), 1);
    assert.match(await items.first().innerText(), /BRK-B/);
    await search("alphabet");
    assert.equal(await items.count(), 2);
    await search("");
    await sector("Utilities");
    assert.equal(
      await items.count(),
      members.filter((m) => m.sector === "Utilities").length,
    );
    await click("Reset");
    await p.getByLabel("Min. score").fill("101");
    assert.equal(await items.count(), 0);
    await click("Reset");
    await p.getByLabel("Sort matches").selectOption("rsi");
    const min = Object.values(values)
      .filter((m) => m.rsi != null)
      .sort((a, b) => a.rsi - b.rsi || a.symbol.localeCompare(b.symbol))[0];
    if (min)
      assert.equal(
        await items.first().locator(".screenCompany b").innerText(),
        min.symbol,
      );
    await p
      .locator(".labTitle")
      .getByText("Watchlist", { exact: true })
      .click();
    assert.equal(await p.locator(".indexSearch").count(), 0);
    await click("S&P 500");
    await items.first().waitFor();
    console.log("All result pages, filters, score, watchlist, sorting OK");
    await click("Heatmap");
    const tiles = p.locator(".mapTiles button");
    await tiles.first().waitFor();
    assert.deepEqual(
      (await tiles.locator("b").allTextContents()).sort(),
      symbols,
    );
    assert.equal(await p.locator(".sectorGrid h3").count(), 11);
    await check("indexMap");
    await p.locator(".capMap").screenshot({ path: ".qa/treemap.png" });
    const capTiles = p.locator(".capMap .mapTiles button");
    const boxes = await capTiles.evaluateAll((tiles) =>
      tiles.map((b) => {
        const { width, height } = b.getBoundingClientRect();
        return {
          symbol: b.dataset.symbol,
          cap: Number(b.dataset.cap),
          area: width * height,
          clipped:
            b.scrollWidth > b.clientWidth + 1 ||
            b.scrollHeight > b.clientHeight + 1,
        };
      }),
    );
    assert.ok(boxes.length > 0);
    const proportions = boxes.map((b) => b.area / b.cap);
    console.log(
      "Sized",
      boxes.length,
      "largest/smallest area per dollar",
      Math.max(...proportions) / Math.min(...proportions),
      "clipped labels",
      boxes.filter((b) => b.clipped).length,
    );
    assert.ok(Math.max(...proportions) / Math.min(...proportions) < 1.015);
    const apple = p.locator('.capMap button[data-symbol="AAPL"]');
    await apple.hover();
    await p.locator(".capTip").waitFor();
    assert.match(
      await p.locator(".capTip").innerText(),
      /AAPL.*Market cap +\$/s,
    );
    await click("Focus Information Technology");
    assert.equal(await p.locator(".sectorGrid h3").count(), 1);
    await click("Show all sectors");
    await click("Equal tiles");
    assert.equal(await p.locator(".equalMap button").count(), total);
    await click("Market cap");
    await apple.waitFor();
    await p.setViewportSize({ width: 390, height: 844 });
    await p.waitForTimeout(200);
    await p.locator(".capMap").screenshot({ path: ".qa/treemapMobile.png" });
    await p.setViewportSize({ width: 1440, height: 960 });
    const market = await (
      await p.request.get(base + "/api/v2/sp500?view=market")
    ).json();
    const quotes = Object.values(market.values);
    for (const box of boxes)
      assert.equal(box.cap, market.values[box.symbol].marketCap);
    console.log(
      quotes.length,
      "market rows",
      new Set(quotes.map((q) => q.date)),
    );
    for (const [range, field] of [
      ["1 day", "day"],
      ["1 week", "week"],
      ["1 month", "month"],
    ]) {
      await click(range);
      const best = quotes
        .filter((q) => q[field] > 0)
        .sort((a, b) => b[field] - a[field])[0];
      if (best)
        assert.equal(
          await p
            .locator(".ranking")
            .first()
            .locator("button b")
            .first()
            .innerText(),
          best.symbol,
        );
    }
    await click("High volume");
    assert.equal(
      await tiles.count(),
      quotes.filter((m) => m.relativeVolume >= 2).length,
    );
    await click("All stocks");
    await sector("Industrials");
    assert.equal(
      await tiles.count(),
      members.filter((m) => m.sector === "Industrials").length,
    );
    await search("cummins");
    assert.equal(await tiles.count(), 1);
    await tiles.first().click();
    await p.waitForURL("**/research/CMI*");
    assert.deepEqual(errors, []);
    console.log(
      "All tiles, ranges, rankings, volume, sector filter, CMI link and viewport checks OK",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
