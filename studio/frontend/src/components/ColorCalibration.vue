<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Camera, ChevronLeft, ChevronRight, Download, Save, Upload } from 'lucide-vue-next'
import { CAMERA_LABELS, type CameraName } from '../types/studio'
import { colorSort, type SortConfig } from '../services/colorSort'

const props = defineProps<{ config: SortConfig | null; disabled: boolean; pending: boolean }>()
const emit = defineEmits<{ save: [config: SortConfig]; close: [] }>()
const stages = ['玉石平面', '盘子平面', '夹爪视野', '高度与开合']
const step = ref(0)
const marker = ref(0)
const message = ref('')
const capturing = ref(false)
const draftPending = ref(false)
const planeResult = ref('')
const frames = ref({ front: '', wrist: '' })
const camera = computed<CameraName>(() => step.value === 2 ? 'wrist' : 'front')
const image = computed(() => frames.value[camera.value])
const blocked = computed(() => props.disabled || props.pending || capturing.value || draftPending.value)
const file = ref<HTMLInputElement>()
const settings = {
  pick_z: ['抓取高度 Z', 'mm'], place_z: ['松爪高度 Z', 'mm'], hover_mm: ['预抓相对抬高', 'mm'],
  transit_z: ['搬运高度 Z', 'mm'], open_tick: ['J6 张开', 'ticks'], close_tick: ['J6 夹取', 'ticks'],
  roll_tick: ['J5 腕部旋转', 'ticks'],
} as const

type Numeric = number | ''
type Draft = {
  pick: Numeric[][]
  place: Numeric[][]
  wrist: { center: Numeric[]; matrix: Numeric[][]; yaw_deg: Numeric; hold_box: Numeric[] }
} & Record<keyof typeof settings, Numeric>
const plane = () => Array.from({ length: 5 }, () => Array<Numeric>(4).fill(''))
const draft = ref<Draft>(props.config ? structuredClone(props.config) : {
  pick: plane(), place: plane(),
  wrist: { center: ['', ''], matrix: [['', ''], ['', '']], yaw_deg: '', hold_box: ['', '', '', ''] },
  pick_z: '', place_z: '', hover_mm: '', transit_z: '', open_tick: '', close_tick: '', roll_tick: '',
})
const points = computed(() => step.value === 0 ? draft.value.pick : draft.value.place)
watch(points, () => { planeResult.value = '' }, { deep: true, flush: 'sync' })
const wrist = computed(() => draft.value.wrist)
const box = computed(() => wrist.value.hold_box)
const offsets = ref([Array<Numeric>(4).fill(''), Array<Numeric>(4).fill('')])

// Offset in robot millimetres = M × (image point - jaw centre). Two
// independent measurements determine both columns, including axis flips.
function solve() {
  const [u, v] = wrist.value.center.map(Number)
  const [a, b] = offsets.value.map(row => row.map(Number))
  if (!okRow(wrist.value.center, 2) || !offsets.value.every(row => okRow(row, 4) &&
      Number(row[0]) >= 0 && Number(row[0]) < 640 && Number(row[1]) >= 0 && Number(row[1]) < 480)) {
    message.value = '请先标记钳口中心、两个标记点，并填入对应的实际偏移。'
    return
  }
  const du = a[0] - u, dv = a[1] - v, su = b[0] - u, sv = b[1] - v
  const det = du * sv - dv * su
  if (Math.abs(det) <= 0.1 * Math.hypot(du, dv) * Math.hypot(su, sv) ||
      Math.abs(a[2] * b[3] - a[3] * b[2]) <= 0.1 * Math.hypot(a[2], a[3]) * Math.hypot(b[2], b[3])) {
    message.value = '两处标记点不能与钳口中心共线。请选择两个不同方向的点。'
    return
  }
  wrist.value.matrix = [2, 3].map(i => [
    (a[i] * sv - b[i] * dv) / det, (b[i] * du - a[i] * su) / det,
  ].map(n => Number(n.toFixed(7))))
  message.value = '已填入纠偏矩阵。请核对参考角度、比例和方向。'
}

function okRow(row: Numeric[], size: number) {
  return Array.isArray(row) && row.length === size && row.every(Number.isFinite)
}
function validPlane(points: Numeric[][]): points is number[][] {
  return Array.isArray(points) && points.length === 5 && points.every(row =>
    okRow(row, 4) && Number(row[0]) >= 0 && Number(row[0]) < 640 && Number(row[1]) >= 0 && Number(row[1]) < 480)
}
function validate(c: Draft) {
  if (!validPlane(c?.pick)) return '请完整填写玉石平面的 5 个点，并检查像素坐标。'
  if (!validPlane(c.place)) return '请完整填写盘子平面的 5 个点，并检查像素坐标。'
  const w = c.wrist
  if (!w || !okRow(w.center, 2) || !okRow(w.hold_box, 4) || !Number.isFinite(w.yaw_deg) ||
      !Array.isArray(w.matrix) || w.matrix.length !== 2 || !w.matrix.every(row => okRow(row, 2))) return '请补全夹爪视野参数。'
  const [x, y, width, height] = w.hold_box.map(Number)
  if (Number(w.center[0]) < 0 || Number(w.center[0]) >= 640 || Number(w.center[1]) < 0 || Number(w.center[1]) >= 480 ||
      x < 0 || y < 0 || width <= 0 || height <= 0 || x + width > 640 || y + height > 480) return '请检查钳口中心和夹持框范围。'
  for (const key of Object.keys(settings) as (keyof typeof settings)[]) {
    if (!Number.isFinite(c[key])) return '请填写' + settings[key][0] + '。'
    if (key.endsWith('_tick') && !Number.isInteger(c[key])) return settings[key][0] + '需填整数。'
  }
  if (Number(c.pick_z) < 5 || Number(c.pick_z) > 200 || Number(c.place_z) < 5 || Number(c.place_z) > 200)
    return '抓取和松爪高度范围为 5–200 mm。'
  if (Number(c.hover_mm) < 10 || Number(c.hover_mm) > 150) return '预抓抬高范围为 10–150 mm。'
  if (Number(c.transit_z) < 30 || Number(c.transit_z) > 400) return '搬运高度范围为 30–400 mm。'
  if (Number(c.roll_tick) < 1 || Number(c.roll_tick) > 4094) return '请核对 J5 角度对应的 ticks。'
  if ([c.open_tick, c.close_tick].some(n => Number(n) < 1195 || Number(n) > 2833))
    return 'J6 范围为 1195–2833 ticks。'
  return ''
}
const issue = computed(() => validate(draft.value))

async function planeDraft(action: 'save' | 'load') {
  if (blocked.value || step.value > 1) return
  const plane = step.value === 0 ? 'pick' : 'place'
  const rows = points.value
  message.value = planeResult.value = ''
  draftPending.value = true
  try {
    let result
    if (action === 'save') {
      if (!validPlane(rows)) return
      result = await colorSort.savePlane(plane, rows)
    } else {
      result = await colorSort.loadPlane(plane)
    }
    if (!validPlane(result.points) || !Number.isFinite(result.error_mm)) throw new Error('草稿格式无效。')
    if (action === 'load') {
      draft.value[plane] = result.points
      marker.value = 0
    }
    const status = action === 'load' ? '已载入' : '已保存'
    planeResult.value = status + stages[step.value] + '草稿，第五点误差 ' + result.error_mm.toFixed(2) +
      ' mm。正式标定未改变。' + (result.note || '')
  } catch (error) {
    message.value = error instanceof Error ? error.message : '无法读写平面草稿。'
  } finally {
    draftPending.value = false
  }
}

function go(index: number) {
  step.value = index
  marker.value = 0
  message.value = ''
}
async function capture() {
  if (blocked.value) return
  const name = camera.value
  capturing.value = true
  message.value = ''
  frames.value[name] = ''
  try {
    const data = await colorSort.snapshot(name)
    if (!data.image?.startsWith('data:image/jpeg;base64,')) throw new Error('未收到有效的标定图。')
    frames.value[name] = data.image
  } catch (error) {
    message.value = error instanceof Error ? error.message : '取景失败，请检查摄像头。'
  } finally {
    capturing.value = false
  }
}

function mark(event: MouseEvent) {
  if (blocked.value || !image.value) return
  const area = (event.currentTarget as SVGSVGElement).getBoundingClientRect()
  const u = Math.min(639, Math.max(0, Math.floor((event.clientX - area.left) * 640 / area.width)))
  const v = Math.min(479, Math.max(0, Math.floor((event.clientY - area.top) * 480 / area.height)))
  if (step.value < 2) {
    points.value[marker.value].splice(0, 2, u, v)
  } else if (marker.value >= 3) {
    offsets.value[marker.value - 3].splice(0, 2, u, v)
  } else if (!marker.value) {
    draft.value.wrist.center = [u, v]
  } else if (marker.value === 1) {
    draft.value.wrist.hold_box = [u, v, '', '']
  } else {
    if (box.value[0] === '' || box.value[1] === '' || u <= box.value[0] || v <= box.value[1]) {
      message.value = '请先点夹持框左上角，再点右下角。'
      return
    }
    draft.value.wrist.hold_box = [box.value[0], box.value[1], u - box.value[0], v - box.value[1]]
  }
  marker.value = Math.min(marker.value + 1, step.value < 2 || marker.value >= 3 ? 4 : 2)
  message.value = ''
}

async function importConfig() {
  const selected = file.value?.files?.[0]
  if (!selected || !file.value || blocked.value) return
  file.value.value = ''
  try {
    if (selected.size > 32768) throw new Error('请导入 32 KB 以内的标定 JSON。')
    const next = JSON.parse(await selected.text())
    const invalid = validate(next)
    if (invalid) throw new Error(invalid)
    draft.value = next
    go(0)
    message.value = '已导入草稿。请逐项核对，保存后才会生效。'
  } catch (error) {
    message.value = error instanceof SyntaxError ? 'JSON 文件无法解析。' : String(error)
  }
}
function download() {
  if (issue.value) return
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([JSON.stringify(draft.value, null, 2)], { type: 'application/json' }))
  link.download = 'nexarm-color-calibration.json'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
function save() {
  if (!blocked.value && !issue.value) emit('save', JSON.parse(JSON.stringify(draft.value)))
}
</script>

<template>
  <div class="wizard">
    <div class="steps">
      <button v-for="(name, i) in stages" :key="name" :aria-pressed="step === i" :class="{ active: step === i }"
        :disabled="blocked" @click="go(i)">{{ i + 1 }}　{{ name }}</button>
    </div>
    <div v-if="message" role="status" class="warn">{{ message }}</div>
    <div v-if="step < 3" class="cols">
      <section>
        <div class="bar">
          <h3>{{ CAMERA_LABELS[camera] }}</h3>
          <button :disabled="blocked" data-testid="sort-snapshot" @click="capture">
            <Camera />{{ capturing ? '正在取景…' : image ? '重新取景' : '取一帧' }}
          </button>
        </div>
        <div class="frame">
          <template v-if="image">
            <img :src="image" alt="标定用静态画面" />
            <svg viewBox="0 0 640 480" data-testid="sort-mark" @click="mark">
              <g v-if="step < 2">
                <polygon v-if="points.slice(0,4).every(p => p[0] !== '' && p[1] !== '')"
                  :points="points.slice(0,4).map(p => p[0] + ',' + p[1]).join(' ')" />
                <template v-for="(p, i) in points" :key="i">
                  <g v-if="p[0] !== '' && p[1] !== ''" :transform="'translate('+ p[0] +' '+ p[1] +')'">
                    <circle r="5" /><text x="9" y="-5">{{ i === 4 ? '核验' : i + 1 }}</text>
                  </g>
                </template>
              </g>
              <g v-else>
                <circle v-if="okRow(wrist.center, 2)" :cx="wrist.center[0]" :cy="wrist.center[1]" r="6" />
                <rect v-if="okRow(box, 4)" :x="box[0]" :y="box[1]" :width="box[2]" :height="box[3]" />
                <circle v-else-if="box[0] !== '' && box[1] !== ''" :cx="box[0]" :cy="box[1]" r="4" />
                <template v-for="(p,i) in offsets" :key="i">
                  <g v-if="p[0] !== '' && p[1] !== ''" :transform="'translate('+p[0]+' '+p[1]+')'">
                    <circle r="4" /><text x="9" y="-5">{{ i ? 'B' : 'A' }}</text>
                  </g>
                </template>
              </g>
            </svg>
          </template>
          <div v-else class="empty"><Camera />取一帧后点选标定位置，也可手动输入。</div>
        </div>
      </section>
      <section v-if="step < 2">
        <h3>{{ step === 0 ? '灯箱内玉石区' : '桌面盘子区' }} · 像素与机械臂坐标</h3>
        <p>沿边界依次点选四角，再点区域内的独立核验点。填写同一平面上各点的实测 X、Y。图像左上角为像素原点。</p>
        <div class="row" v-for="(_, i) in 6" :key="i">
          <template v-if="!i">
            <span>测点</span><span v-for="key in ['U 像素','V 像素','X mm','Y mm']" :key="key">{{ key }}</span>
          </template>
          <template v-else>
            <button :class="{ active: marker === i - 1 }" :disabled="blocked" @click="marker = i - 1">{{ i === 5 ? '核验' : i }}</button>
            <input v-for="col in 4" :key="col" v-model.number="points[i-1][col-1]" type="number" step="any"
              :disabled="blocked" :aria-label="stages[step] + '第' + i + '点' + ['U','V','X','Y'][col-1]" />
          </template>
        </div>
      </section>
      <section v-else>
        <h3>夹爪在预抓高度的局部标定</h3>
        <div class="bar">
          <button v-for="(name, i) in ['钳口中心','夹持框左上','夹持框右下']" :key="i"
            :class="{ active: marker === i }" :disabled="blocked" @click="marker = i">{{ name }}</button>
        </div>
        <div class="fields">
          <label v-for="(key, i) in ['中心 U','中心 V']" :key="i">{{ key }}
            <input type="number" v-model.number="wrist.center[i]" :disabled="blocked" />
          </label>
          <label>参考 J1 角 °<input type="number" v-model.number="wrist.yaw_deg" :disabled="blocked" step="any" /></label>
        </div>
        <div class="fields four">
          <label v-for="(key, i) in ['框左 U','框顶 V','宽 px','高 px']" :key="key">{{ key }}
            <input type="number" v-model.number="wrist.hold_box[i]" :disabled="blocked" />
          </label>
        </div>
        <p>纠偏矩阵（mm/像素）取参考 J1 模型角下的实测比例和方向。夹持框只覆盖抬起后两指间的物体。</p>
        <details class="solver">
          <summary>用两个标记点计算矩阵</summary>
          <p>在预抓高度固定 J5，点击 A、B 两个不同方向的标记点。填写它们相对钳口中心的机器人坐标偏移，注意正负。</p>
          <div class="row">
            <span>点</span><span>U 像素</span><span>V 像素</span><span>ΔX mm</span><span>ΔY mm</span>
          </div>
          <div v-for="(p,i) in offsets" :key="i" class="row">
            <button :class="{ active: marker === i+3 }" :disabled="blocked" @click="marker = i+3">{{ i ? 'B' : 'A' }}</button>
            <input v-for="j in 4" :key="j" v-model.number="p[j-1]" type="number" step="any"
              :aria-label="'标记点' + (i ? 'B' : 'A') + ['U','V','X','Y'][j-1]" :disabled="blocked" />
          </div>
          <button class="active" :disabled="blocked" @click="solve">计算并填入</button>
        </details>
        <div class="fields four">
          <label v-for="(key, i) in ['X / U','X / V','Y / U','Y / V']" :key="key">{{ key }}
            <input type="number" step="any" v-model.number="wrist.matrix[Math.floor(i/2)][i%2]" :disabled="blocked" />
          </label>
        </div>
      </section>
    </div>
    <section v-else class="settings">
      <h3>执行高度与关节目标</h3>
      <p>以工控台 TCP 的 Z 为准。预抓抬高相对于抓取高度，搬运高度需为玉石、盘沿及灯箱边缘预留净空。</p>
      <div class="fields">
        <label v-for="([title, unit], key) in settings" :key="key">{{ title }} · {{ unit }}
          <input v-model.number="draft[key]" type="number" step="any" :disabled="blocked" />
        </label>
      </div>
      <p>依据本机测得的夹爪开度选择目标，确认能夹稳目标且不会挤伤玉石。保存只更新分拣标定，执行前仍需重新识别和规划。</p>
    </section>
    <Teleport defer to="#sorting-tools">
      <div class="tool-forms guide">
        <section>
          <h3>双摄标定 · {{ step + 1 }} / 4</h3>
          <p>固定全局摄像头和灯箱。两区可在各自标定范围内随机摆放。更换相机、机位或工作面后请重新标定。</p>
          <p class="meta">取景只读取一帧，不控制机械臂。调整标记前先稳妥支撑并隔离动力，勿带电伸手。</p>
          <template v-if="step < 2">
            <p>{{ step === 0 ? '玉石区第五点误差限 6 mm。下降前需由夹爪摄像头连续两帧确认对准。' : '盘子区第五点误差限 3 mm。松爪前会再次检查落点。' }}</p>
            <div class="bar">
              <button class="btn-industrial" :disabled="blocked" @click="planeDraft('load')">载入{{ step === 0 ? '玉石' : '盘子' }}草稿</button>
              <button class="btn-industrial" :disabled="blocked || !validPlane(points)" @click="planeDraft('save')">校验并暂存</button>
            </div>
            <p v-if="planeResult" role="status">{{ planeResult }}</p>
          </template>
          <div class="bar">
            <button class="btn-industrial" :disabled="blocked || !step" @click="go(step-1)"><ChevronLeft />上一步</button>
            <button v-if="step < 3" class="btn-industrial primary" :disabled="blocked" @click="go(step+1)">下一步<ChevronRight /></button>
            <button v-else class="btn-industrial primary" :disabled="blocked || !!issue" @click="save"><Save />保存标定</button>
          </div>
          <p v-if="step === 3 && issue" class="warn">{{ issue }}</p>
          <div class="bar">
            <input type="file" hidden ref="file" accept=".json" @change="importConfig" />
            <button class="btn-industrial" :disabled="blocked" @click="file?.click()"><Upload />导入草稿</button>
            <button class="btn-industrial" :disabled="blocked || !!issue" @click="download"><Download />导出 JSON</button>
          </div>
          <button class="btn-industrial" :disabled="capturing || pending || draftPending" @click="emit('close')">退出标定</button>
        </section>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.wizard { display: grid; gap: 12px; font-size: 13px; }
.steps, .bar, .cols, .row, .fields { display: grid; gap: 8px; align-items: center; }
.steps { grid-template-columns: repeat(4,minmax(0,1fr)); padding: 4px; background: var(--panel); border-radius: 7px; }
.bar { grid-auto-flow: column; grid-auto-columns: 1fr; }
.bar button { background: #222933; }
.bar button.active { background: #224570; }
.cols { grid-template-columns: 1.3fr minmax(356px,1fr); align-items: start; gap: 18px; }
.wizard section { display: grid; gap: 9px; min-width: 0; }
.wizard h3 { font-weight: 600; font-size: 14px; }
.wizard p, .guide { color: #b5c1cf; line-height: 1.55; font-size: 13px; }
.frame { position: relative; aspect-ratio: 4 / 3; width: 100%; max-width: min(640px, 60vh); background: #0b0e12; }
.frame > :is(img,svg,.empty) { position: absolute; width: 100%; height: 100%; inset: 0; }
.frame > svg { cursor: crosshair; }
.frame :is(polygon,rect) { fill: #00d79714; stroke: #42f6bd; stroke-width: 2; }
.frame circle { fill: #f6de65; stroke: #142630; stroke-width: 2; }
.frame text { fill: white; paint-order: stroke; stroke: #1e2839; stroke-width: 4px; font-size: 17px; }
.empty { display: grid; align-content: center; justify-items: center; gap: 10px; color: var(--muted); }
.row { grid-template-columns: 42px repeat(4, minmax(0,1fr)); gap: 5px; text-align: center; color: var(--muted); }
.row button { padding: 0; }
.solver summary { cursor: pointer; color: #9fc5ff; }
.solver :is(.row, p, button) { margin-top: 5px; }
.fields { grid-template-columns: repeat(3,minmax(0,1fr)); }
.fields.four { grid-template-columns: repeat(4,minmax(0,1fr)); }
.fields label { display: grid; gap: 4px; font-size: 12px; color: #b2bcc8; }
.wizard input { width: 100%; height: 32px; border-radius: 5px; border: 1px solid #39414e; background: #11161c; padding: 4px 6px; color: white; }
.wizard input[type=number]::-webkit-inner-spin-button { appearance: none; }
.settings { max-width: 840px; margin: 16px auto; }
.settings .fields { gap: 14px; margin: 12px 0; }
@media (max-width: 1150px) {
  .cols { grid-template-columns: 1fr; }
  .frame { margin: auto; }
  .steps { grid-template-columns: repeat(2,minmax(0,1fr)); }
}
</style>
