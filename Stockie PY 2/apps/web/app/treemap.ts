// Each row fills the short edge of the remaining rectangle. Add entries
// while doing so improves the worst aspect ratio in the row.
type Weighted = { weight: number };
type Rect = { x: number; y: number; width: number; height: number };
export function pack<T extends Weighted>(
  items: T[],
  width: number,
  height: number,
) {
  const result: (Rect & { item: T })[] = [];
  const sorted = items.slice().sort((a, b) => b.weight - a.weight);
  let total = sorted.reduce((n, d) => n + d.weight, 0);
  let x = 0,
    y = 0,
    first = 0;
  while (first < sorted.length && total > 0 && width > 0 && height > 0) {
    const vertical = width >= height;
    const edge = vertical ? height : width;
    const scale = (width * height) / total;
    const big = sorted[first].weight * scale;
    let sum = 0,
      end = first,
      worst = Infinity;
    while (end < sorted.length) {
      const next = sum + sorted[end].weight;
      const depth = (next * scale) / edge;
      const ratio = Math.max(
        big / (depth * depth),
        (depth * depth) / (sorted[end].weight * scale),
      );
      if (ratio > worst) break;
      sum = next;
      worst = ratio;
      end++;
    }
    const depth =
      end === sorted.length
        ? vertical
          ? width
          : height
        : (sum * scale) / edge;
    let pos = 0;
    for (let i = first; i < end; i++) {
      const item = sorted[i];
      const length = i === end - 1 ? edge - pos : (edge * item.weight) / sum;
      result.push({
        item,
        x: vertical ? x : x + pos,
        y: vertical ? y + pos : y,
        width: vertical ? depth : length,
        height: vertical ? length : depth,
      });
      pos += length;
    }
    if (vertical) {
      x += depth;
      width -= depth;
    } else {
      y += depth;
      height -= depth;
    }
    first = end;
    total -= sum;
  }
  return result;
}

// The column widths account for the space used by sector headings. This
// keeps one dollar worth the same tile area across all sectors.
export function columns<T extends Weighted>(
  groups: T[],
  width: number,
  height: number,
  heading: number,
) {
  const maxCols = Math.min(
    groups.length,
    width < 500 ? 1 : width < 800 ? 2 : width < 1150 ? 3 : 4,
  );
  for (let count = maxCols; count > 0; count--) {
    const cols = Array.from({ length: count }, () => ({
      groups: [] as T[],
      total: 0,
      units: 0,
    }));
    for (const group of groups.slice().sort((a, b) => b.weight - a.weight)) {
      const col = cols.reduce((a, b) => (a.units <= b.units ? a : b));
      col.groups.push(group);
      col.total += group.weight;
      col.units = col.total / (height - heading * col.groups.length);
    }
    const unitSum = cols.reduce((n, c) => n + c.units, 0);
    if (
      count > 1 &&
      cols.some((c) => ((width - 4 * (count - 1)) * c.units) / unitSum < 165)
    )
      continue;
    return cols.map((col) => ({
      width: ((width - 4 * (count - 1)) * col.units) / unitSum,
      rows: col.groups.map((group) => ({
        group,
        height: group.weight / col.units,
      })),
    }));
  }
  return [];
}
