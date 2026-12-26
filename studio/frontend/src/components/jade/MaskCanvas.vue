<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Maximize, Minus, Plus } from 'lucide-vue-next'
import { segmentation, shades, type Point, type Polygon, type Sample, type Shade } from '../../services/segmentation'

const props = withDefaults(defineProps<{
  sample: Sample
  masks: Polygon[]
  selected?: number
  tool?: 'edit' | 'draw' | 'cut' | 'view'
  path?: Point[]
  color?: Shade
  disabled?: boolean
  testId?: string
}>(), { selected: -1, tool: 'view', color: 'green', path: () => [] })
const emit = defineEmits<{
  select: [index: number]
  insert: [point: Point]
  point: [point: Point]
  close: []
  move: [index: number, point: Point]
  remove: [index: number]
}>()

const svg = ref<SVGSVGElement>()
const image = ref<SVGGElement>()
const ratio = ref(1)
const zoom = ref(1)
const dx = ref(0), dy = ref(0)
const failed = ref(false)
const cursor = ref<Point>()
const drawing = computed(() => props.tool === 'draw' || props.tool === 'cut')
const unit = computed(() => 1 / (ratio.value * zoom.value))
const stroke = computed(() => props.tool === 'cut' ? '#fff' : shades[props.color].ink)
const outline = (points: Point[]) => points.map(point => point.join(',')).join(' ')
type Gesture = { pointer: number; x: number; y: number; start: Point; vertex: number }
const drag = ref<Gesture>()
const shapes = computed(() => props.masks.map((poly, i) => {
  if (i !== props.selected || drag.value == null || drag.value.vertex < 0 || !cursor.value) return poly
  const points = poly.points.slice()
  points[drag.value.vertex] = cursor.value
  return { color: poly.color, points }
}))
const labels = computed(() => shapes.value.map(({points, color}) => {
  const x = Math.min(...points.map(p => p[0]))
  const y = Math.min(...points.map(p => p[1]))
  const scale = unit.value
  return {
    ink: shades[color].ink,
    transform: 'translate(' + Math.min(x, props.sample.width - 25 * scale) + ' ' + Math.max(0, y - 23 * scale) + ') scale(' + scale + ')',
  }
}))

function reset() {
  dx.value = dy.value = 0
  zoom.value = 1
  drag.value = cursor.value = undefined
}

function fit() {
  const rect = svg.value?.getBoundingClientRect()
  if (rect?.width && rect.height) ratio.value = Math.min(rect.width / props.sample.width, rect.height / props.sample.height)
}
let observer: ResizeObserver
onMounted(() => {
  observer = new ResizeObserver(fit)
  observer.observe(svg.value!)
  fit()
})
onBeforeUnmount(() => observer?.disconnect())
watch(() => props.sample.id, () => { failed.value = false; reset(); fit() })
watch(() => props.tool, () => { cursor.value = drag.value = undefined })

function clamp(value: number, limit: number) {
  return Math.max(-limit, Math.min(limit, value))
}

function shift(x: number, y: number) {
  dx.value = clamp(x, props.sample.width * (zoom.value - 1) / 2)
  dy.value = clamp(y, props.sample.height * (zoom.value - 1) / 2)
}
function scale(factor: number, e?: WheelEvent) {
  if (drag.value || !svg.value) return
  const rect = svg.value.getBoundingClientRect()
  const x = e ? (e.clientX - rect.left - rect.width / 2) / ratio.value : 0
  const y = e ? (e.clientY - rect.top - rect.height / 2) / ratio.value : 0
  const next = Math.max(1, Math.min(24, zoom.value * factor))
  const f = next / zoom.value
  zoom.value = next
  shift(x - (x - dx.value) * f, y - (y - dy.value) * f)
}
function locate(e: MouseEvent, clip = false): Point | undefined {
  const matrix = image.value?.getScreenCTM()
  if (!matrix) return
  const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(matrix.inverse())
  if (!clip && (p.x < 0 || p.x >= props.sample.width || p.y < 0 || p.y >= props.sample.height)) return
  return [Math.max(0, Math.min(props.sample.width - 1, p.x)), Math.max(0, Math.min(props.sample.height - 1, p.y))]
}
function down(e: PointerEvent) {
  if (props.disabled || drag.value || e.button > 1 || failed.value) return
  svg.value?.focus({ preventScroll: true })
  const target = (e.target as SVGElement).dataset
  let vertex = -1
  if (e.button === 0 && !e.shiftKey) {
    if (drawing.value) {
      const p = locate(e)
      if (p && props.tool === 'draw' && props.path.length >= 3 &&
          Math.hypot(props.path[0][0] - p[0], props.path[0][1] - p[1]) <= 9 * unit.value) emit('close')
      else if (p) emit('point', p)
      return
    }
    if (props.tool === 'edit') {
      if (target.vertex != null) vertex = Number(target.vertex)
      else if (target.mask != null) {
        emit('select', Number(target.mask))
        return
      }
    }
  }
  drag.value = { pointer: e.pointerId, x: e.clientX, y: e.clientY, start: [dx.value, dy.value], vertex }
  svg.value?.setPointerCapture(e.pointerId)
  cursor.value = undefined
}

function move(e: PointerEvent) {
  const g = drag.value
  if (g && e.pointerId !== g.pointer) return
  if (g && g.vertex < 0) {
    shift(g.start[0] + (e.clientX - g.x) / ratio.value, g.start[1] + (e.clientY - g.y) / ratio.value)
  } else if (g || drawing.value) cursor.value = locate(e, true)
}
function release(e: PointerEvent) {
  const g = drag.value
  if (!g || e.pointerId !== g.pointer) return
  drag.value = undefined
  if (g.vertex >= 0 && cursor.value && !props.disabled) emit('move', g.vertex, cursor.value)
}
function addVertex(e: MouseEvent) {
  const p = locate(e)
  if (p && !props.disabled && props.tool === 'edit' && (e.target as SVGElement).dataset.mask != null) emit('insert', p)
}
</script>

<template>
  <div class="mask-board">
    <svg ref="svg" tabindex="0" :viewBox="'0 0 ' + sample.width + ' ' + sample.height" class="surface" :class="{ drawing, panning: drag?.vertex === -1 }"
         :aria-label="sample.name + ' · 原图与轮廓'" :data-testid="testId ?? 'jade-canvas'" @wheel.prevent="scale($event.deltaY < 0 ? 1.2 : 1/1.2, $event)"
         @pointerdown.prevent="down" @pointermove="move" @pointerup="release" @pointercancel="drag = undefined"
         @pointerleave="!drag && (cursor = undefined)" @dblclick="addVertex" @contextmenu.prevent>
      <g ref="image" :transform="'translate(' + (dx + (1-zoom)*sample.width/2) + ' ' + (dy + (1-zoom)*sample.height/2) + ') scale(' + zoom + ')'">
        <image :width="sample.width" :height="sample.height" :href="segmentation.image(sample.id)" @error="failed = true"/>
        <polygon v-for="(mask, i) in shapes" :key="i" :data-mask="i" :points="outline(mask.points)"
                 :fill="shades[mask.color].ink" :fill-opacity="selected===i ? .29 : .14"
                 :stroke="shades[mask.color].ink" :stroke-width="selected===i ? 2.8 : 2"
                 :class="{ editable: tool==='edit' }" vector-effect="non-scaling-stroke"/>
        <g v-if="tool!=='view'" pointer-events="none">
          <g v-for="(label,i) of labels" :key="i" :transform="label.transform">
            <rect width="24" height="17" rx="3" :fill="selected===i ? label.ink : '#111b26'" :stroke="label.ink"/>
            <text x="12" y="12" text-anchor="middle" :fill="selected===i ? '#0e1925' : label.ink">{{ String(i+1).padStart(2,'0') }}</text>
          </g>
        </g>
        <g v-if="tool==='edit' && selected >= 0">
          <circle v-for="(point, i) of shapes[selected]?.points" :key="i" :data-vertex="i" :cx="point[0]" :cy="point[1]"
                  :r="unit*4.1" fill="#f9fdff" stroke="#154579" :stroke-width="unit*1.4"
                  @contextmenu.prevent="!disabled && emit('remove', i)"/>
        </g>
        <g v-if="drawing && path.length" :stroke="stroke" :stroke-width="unit*2">
          <polyline :points="outline(path)" fill="none"/>
          <line v-if="cursor" :x1="path[path.length-1][0]" :y1="path[path.length-1][1]" :x2="cursor[0]" :y2="cursor[1]" :stroke-dasharray="unit*5"/>
          <circle v-for="(p, i) in path" :key="i" :cx="p[0]" :cy="p[1]" :r="unit*(i===0 ? 5 : 3)" fill="#10263d"/>
        </g>
      </g>
    </svg>
    <p v-if="failed" role="alert" class="err">无法加载原图，请检查网关后刷新。</p>
    <div class="scale">
      <button title="缩小" :disabled="zoom===1" @click="scale(1/1.3)"><Minus/></button>
      <span>{{ Math.round(zoom * 100) }}%</span>
      <button title="放大" :disabled="zoom===24" @click="scale(1.3)"><Plus/></button>
      <button title="适应窗口" @click="reset"><Maximize/></button>
    </div>
  </div>
</template>

<style scoped>
.mask-board { position: relative; flex: 1; min-height: 160px; background: #0e1217; overflow: hidden; }
.surface { position: absolute; width: 100%; height: 100%; touch-action: none; cursor: grab; }
.surface.panning { cursor: grabbing; }
.surface text { font: 600 12px var(--mono); }
.drawing { cursor: crosshair; }
.editable { cursor: pointer; }
.editable:hover { fill-opacity: .34; }
circle[data-vertex] { cursor: move; }
circle[data-vertex]:hover { fill: #77b1ff; }
.scale { position: absolute; right: 10px; bottom: 10px; display: flex; align-items: center; gap: 4px; border: 1px solid #536071; border-radius: 6px; background: #101822e8; }
.scale span { font: 12px var(--mono); }
.scale button { padding: 0 7px; min-height: 28px; }
.scale button svg { width: 15px; }
.err { position: absolute; top: 45%; width: 100%; text-align: center; }
</style>
