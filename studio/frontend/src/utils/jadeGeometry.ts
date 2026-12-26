import type { Point } from '../services/segmentation'

const epsilon = 1e-6
const side = (a: Point, b: Point, c: Point) =>
  (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
const sign = (value: number) => Math.abs(value) < epsilon ? 0 : Math.sign(value)
const between = (a: Point, p: Point, b: Point) =>
  (p[0] - a[0]) * (p[0] - b[0]) + (p[1] - a[1]) * (p[1] - b[1]) <= 0

function intersects(a: Point, b: Point, c: Point, d: Point) {
  const cSide = sign(side(a, b, c)), dSide = sign(side(a, b, d))
  const aSide = sign(side(c, d, a)), bSide = sign(side(c, d, b))
  return (!cSide && between(a, c, b)) || (!dSide && between(a, d, b)) ||
    (!aSide && between(c, a, d)) || (!bSide && between(c, b, d)) ||
    (aSide * bSide < 0 && cSide * dSide < 0)
}

export function checkOutline(points: Point[]): string {
  const n = points.length
  if (n < 3 || n > 256) return '每个轮廓需要 3 至 256 个顶点。'
  let area = 0
  for (let i = 0; i < n; i++) {
    const a = points[i], b = points[(i + 1) % n], c = points[(i + 2) % n]
    if (a[0] === b[0] && a[1] === b[1]) return '相邻顶点不能重合。'
    if (!sign(side(a, b, c)) && !between(a, b, c)) return '轮廓边重叠，请调整顶点。'
    area += a[0] * b[1] - a[1] * b[0]
    for (let j = i + 2; j < n; j++) {
      if (!i && j === n - 1) continue
      if (intersects(a, b, points[j], points[(j + 1) % n])) return '轮廓自交，请调整顶点。'
    }
  }
  return Math.abs(area) < 2 ? '轮廓面积不足 1 像素。' : ''
}

// Only accept a single cut across the selected instance. Joining disconnected
// regions on either side of a concave outline would silently invent a mask.
export function splitOutline(points: Point[], start: Point, end: Point): [Point[], Point[]] | null {
  const left: Point[] = [], right: Point[] = []
  let hits = 0
  for (let i = 0; i < points.length; i++) {
    const a = points[i], b = points[(i + 1) % points.length]
    const da = side(start, end, a), db = side(start, end, b)
    const sa = sign(da), sb = sign(db)
    if (!sa && !sb) return null
    if (sa >= 0) left.push(a)
    if (sa <= 0) right.push(a)
    if (!sa) hits++
    if (sa * sb < 0) {
      const t = da / (da - db)
      const p: Point = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
      left.push(p)
      right.push(p)
      hits++
    }
  }
  if (hits !== 2 || checkOutline(left) || checkOutline(right)) return null
  return [left, right]
}

export function insertVertex(points: Point[], point: Point): Point[] {
  let nearest = Infinity, index = -1
  for (let i = 0; i < points.length; i++) {
    const [x, y] = points[i], [x2, y2] = points[(i + 1) % points.length]
    const dx = x2 - x, dy = y2 - y
    const fraction = ((point[0] - x) * dx + (point[1] - y) * dy) / (dx * dx + dy * dy)
    const t = Math.min(1, Math.max(0, fraction))
    const distance = Math.hypot(x + dx * t - point[0], y + dy * t - point[1])
    if (distance < nearest) {
      nearest = distance
      index = i
    }
  }
  return [...points.slice(0, index + 1), point, ...points.slice(index + 1)]
}
