import { strict as assert } from 'node:assert'
import { test } from 'node:test'
import { checkOutline, insertVertex, splitOutline } from '../src/utils/jadeGeometry.ts'

const rect = [[0, 0], [10, 0], [10, 8], [0, 8]]
test('cut conserves boundaries through edges and existing vertices', () => {
  assert.deepEqual(splitOutline(rect, [4, -1], [4, 10]), [
    [[0, 0], [4, 0], [4, 8], [0, 8]],
    [[4, 0], [10, 0], [10, 8], [4, 8]],
  ])
  const halves = splitOutline(rect, [0, 0], [10, 8])
  assert.deepEqual(halves.map(points => points.length), [3, 3])
})
test('reject cuts that touch only, miss, or create more than two pieces', () => {
  for (const [a, b] of [[[0, 0], [0, 8]], [[-1, -1], [-1, 7]], [[-1, 1], [1, -1]], [[2, 3], [2, 3]]]) {
    assert.equal(splitOutline(rect, a, b), null)
  }
  const u = [[0, 0], [10, 0], [10, 9], [7, 9], [7, 3], [3, 3], [3, 9], [0, 9]]
  assert.equal(splitOutline(u, [0, 6], [10, 6]), null)
})
test('nearest edge insertion retains original; repeated, overlapping and crossing points fail', () => {
  const points = insertVertex(rect, [1, 3])
  assert.deepEqual(points, [...rect, [1, 3]])
  assert.equal(rect.length, 4)
  assert.equal(checkOutline(points), '')
  assert.ok(checkOutline([...rect, rect[0]]))
  assert.ok(checkOutline([[0, 0], [8, 0], [5, 0], [5, 8]]))
  assert.ok(checkOutline([[0, 0], [8, 8], [0, 8], [6, 0]]))
})
