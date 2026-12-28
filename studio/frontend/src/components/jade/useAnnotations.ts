import { computed, reactive, ref, watch, type ComputedRef } from 'vue'
import { segmentation, type Point, type Polygon, type Sample, type Shade, type Task } from '../../services/segmentation'
import { checkOutline, insertVertex, splitOutline } from '../../utils/jadeGeometry'

interface Draft {
  revision: number
  masks: Polygon[]
  path: Point[]
  selected: number
  color: Shade
  tool: 'draw' | 'edit' | 'cut'
  empty: boolean
  undo: { masks: Polygon[]; selected: number }[]
}

export function useAnnotations(current: ComputedRef<Sample | undefined>, task: Task, saved: (sample: Sample) => void) {
  const drafts = reactive(new Map<string, Draft>())
  const warning = ref('')
  const dirty = (id: string) => {
    const d = drafts.get(id)
    return !!(d?.undo.length || d?.path.length || d?.empty)
  }
  function reset(s: Sample) {
    drafts.set(s.id, {
      revision: s.revision, masks: s.polygons, color: s.polygons[0]?.color ?? 'green',
      selected: s.polygons.length ? 0 : -1, undo: [], path: [], empty: false, tool: 'edit',
    })
    warning.value = ''
  }
  watch(current, s => {
    warning.value = ''
    if (s && !dirty(s.id)) reset(s)
  }, { immediate: true, flush: 'sync' })
  const draft = computed(() => current.value ? drafts.get(current.value.id) : undefined)
  const changed = computed(() => !!current.value && dirty(current.value.id))
  const conflict = computed(() => draft.value?.revision !== current.value?.revision)
  const color = computed(() => {
    const d = draft.value
    return d?.tool === 'edit' ? d.masks[d.selected]?.color ?? d.color : d?.color ?? 'green'
  })
  const inProgress = computed(() => !!draft.value?.path.length)

  function commit(masks: Polygon[], selected: number) {
    const d = draft.value!
    if (masks.length > 64) {
      warning.value = '每张图最多标注 64 个轮廓。'
      return
    }
    d.undo.push({ masks: d.masks, selected: d.selected })
    if (d.undo.length > 80) d.undo.shift()
    Object.assign(d, { masks, selected, path: [], tool: 'edit', empty: false })
    warning.value = ''
  }
  function cancel() {
    Object.assign(draft.value!, { tool: 'edit', path: [] })
    warning.value = ''
  }
  function undo() {
    const d = draft.value!
    if (d.path.length) d.path.pop()
    else {
      const prev = d.undo.pop()
      if (prev) Object.assign(d, prev, { tool: 'edit', empty: false })
    }
    warning.value = ''
  }
  function toggle(tool: 'draw' | 'cut') {
    const d = draft.value!
    if (inProgress.value) return
    d.color = color.value
    d.tool = d.tool === tool ? 'edit' : tool
    warning.value = ''
  }
  function setColor(value: Shade) {
    const d = draft.value!
    if (d.tool === 'edit' && d.selected >= 0 && value !== color.value) {
      commit(d.masks.map((m, i) => i === d.selected ? { ...m, color: value } : m), d.selected)
    }
    d.color = value
  }
  function removeMask() {
    const d = draft.value!
    if (d.selected < 0) return
    commit(d.masks.filter((_, i) => i !== d.selected), Math.min(d.selected, d.masks.length - 2))
  }
  function close() {
    const d = draft.value!
    warning.value = checkOutline(d.path)
    if (!warning.value) commit([...d.masks, { color: d.color, points: d.path }], d.masks.length)
  }
  function point(p: Point) {
    const d = draft.value!
    warning.value = ''
    if (d.tool === 'cut' && d.path.length) {
      const mask = d.masks[d.selected]
      const parts = splitOutline(mask.points, d.path[0], p)
      if (!parts) {
        warning.value = '切线需穿过轮廓两次。请重选切线两端。'
        d.path = []
        return
      }
      const masks = d.masks.slice()
      masks.splice(d.selected, 1, ...parts.map(points => ({ color: mask.color, points })))
      commit(masks, d.selected + 1)
      warning.value = '已拆成两个轮廓，请分别核对类别和边界。'
    } else if (d.path.length < 256) d.path.push(p)
    else warning.value = '已达 256 点，请先闭合轮廓。'
  }
  function edit(index: number, p?: Point) {
    const d = draft.value!
    const mask = d.masks[d.selected]
    if (!mask) return
    const points = index < 0 && p ? insertVertex(mask.points, p) : mask.points.slice()
    if (index >= 0) {
      if (p) points[index] = p
      else points.splice(index, 1)
    }
    warning.value = checkOutline(points)
    if (!warning.value) commit(d.masks.map((m, i) => i === d.selected ? { ...mask, points } : m), d.selected)
  }
  function suggest(model: string) {
    if (!current.value || inProgress.value) return
    const id = current.value.id
    return task('正在预标注', async () => {
      const { polygons } = await segmentation.suggest(id, model)
      if (current.value?.id !== id) return
      if (polygons.length) commit(polygons, 0)
      else warning.value = '未检测到目标。请手动标注，或确认画面为空板。'
    })
  }
  function save(reviewed: boolean) {
    const d = draft.value, s = current.value
    if (!d || !s || inProgress.value || conflict.value) return
    return task(reviewed ? '正在审核' : '正在保存', async () => {
      const sample = await segmentation.save(s.id, d.revision, d.masks, reviewed, reviewed && !d.masks.length && d.empty)
      reset(sample)
      saved(sample)
      return reviewed ? '已审核 · ' + (sample.polygons.length ? sample.polygons.length + ' 个轮廓' : '空板') : '已保存草稿，审核后可加入数据版本。'
    })
  }
  return { draft, color, warning, dirty, changed, conflict, inProgress, toggle, setColor, undo, cancel, close,
    point, edit, removeMask, reset, save, suggest }
}
