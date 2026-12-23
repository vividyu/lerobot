<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { ArrowRight, Check, Download, Eye, PanelRightOpen, Plus, RefreshCw, Undo2 } from 'lucide-vue-next'
import { JOINT_META } from '../types/studio'
import {
  exportUrl, measurements, saveMeasurement,
  type MeasurementKind, type MeasurementSample, type MeasurementState,
} from '../services/mechanical'

const props = defineProps<{
  active: boolean
  panel: boolean
  canSample: boolean
  jogging: boolean
  disabledReason: string
  session?: number
  confirmControl: (text: string, action: string, title: string) => Promise<boolean>
}>()
const emit = defineEmits<{
  control: []
  preview: [ticks: number[]]
  showPanel: []
  notify: [text: string, kind: 'ok' | 'warn' | 'err']
}>()

const kinds = {
  repeatability: {
    label: '重复定位精度', fields: ['X', 'Y', 'Z'],
    guide: '每次先离开目标，再从同一侧返回。至少 3 次实测同一标记点的 XYZ，比较重复落点的离散程度。',
  },
  backlash: {
    label: '回程间隙', fields: ['X', 'Y', 'Z'],
    guide: '只改变所选轴的接近方向。从低值和高值两侧回到同一目标，各实测至少 1 次 XYZ，建议各 3 次。',
  },
  gravity: {
    label: '重力偏差', fields: ['Z 高度'],
    guide: '从同一侧返回目标，空载和同一固定载荷各测至少 1 次 Z 高度。向上为正，空载高度减去带载高度即下沉量。',
  },
  gripper: {
    label: '夹爪实际开度', fields: ['两爪内距'],
    guide: '固定 J1–J5，改变 J6，至少测 2 档不同开度。用同一位置的两爪内距对照实际回读，分方向记录。',
  },
}
const sources = { external: '外部实测', encoder: '关节回读', model: '模型估算' }
const state = shallowRef<MeasurementState>()
const run = computed(() => state.value?.run)
const arrival = computed(() => state.value?.arrival)
const samples = computed(() => run.value?.samples ?? [])
const last = computed(() => samples.value.at(-1))
const pending = ref(false)
const error = ref('')
const creating = ref(false)
const draft = ref({ kind: 'repeatability' as MeasurementKind, axis: 3, name: '', reference: '' })
const editing = ref<MeasurementSample>()
const load = ref<number | ''>(0)
const external = ref<(number | '')[]>([])
const kind = computed(() => creating.value || !run.value ? draft.value.kind : run.value.kind)
const info = computed(() => kinds[kind.value])
const index = computed(() => (run.value?.axis ?? 1) - 1)
const approach = computed(() => {
  const first = samples.value[0]
  if (!first || kind.value === 'gripper') return ''
  const fromLow = first.direction === 'increasing'
  if (kind.value === 'backlash') return '首次从' + (fromLow ? '低' : '高') + '值接近，请交替从两侧返回。'
  return '每次从' + (fromLow ? '低' : '高') + '于 ' + first.target[index.value] + ' 的一侧返回。'
})
const measured = computed(() => external.value.some(v => v !== ''))
const valid = computed(() => external.value.length === info.value.fields.length &&
  external.value.every(v => Number.isFinite(v) && Math.abs(Number(v)) <= 10000) && (kind.value !== 'gripper' || Number(external.value[0]) >= 0))
const cannotSample = computed(() => {
  if (props.jogging) return '正在点动，请等从臂停稳。'
  if (!props.canSample) return props.disabledReason || '请先在「控制」页进入电脑控制，等待从臂就绪。'
  if (!arrival.value) return state.value?.reason || '请先在「控制」页执行一次预演姿态，再回到这里。'
  const j = index.value
  const { target, start } = arrival.value
  const step = target[j] - start[j]
  if (Math.abs(step) < 10) return `J${j + 1} 接近行程只有 ${Math.abs(step)} ticks，请从相差至少 10 ticks 处返回。`
  if (run.value?.target && kind.value !== 'gripper') {
    const axes = kind.value === 'gravity' ? 5 : 6
    const changed = run.value.target.slice(0, axes).findIndex((value, i) => value !== target[i])
    if (changed >= 0) return `J${changed + 1} 目标与基准不同。请载入基准到 3D，核对后手动执行。`
    if (kind.value !== 'backlash' && (step > 0) !== (samples.value[0].direction === 'increasing')) {
      return '接近方向与首条相反。' + approach.value
    }
  }
  if (!Number.isFinite(load.value) || Number(load.value) < 0 || Number(load.value) > 10000) return '请检查载荷，空载填 0。'
  if (measured.value && !valid.value) return '请填完整实测数据，或全部留空，稍后补录。'
  return ''
})

function edit(row?: MeasurementSample) {
  editing.value = row
  external.value = info.value.fields.map((_, i) => row?.external_mm?.[i] ?? '')
  if (row) emit('showPanel')
}

function apply(next: MeasurementState) {
  const changed = run.value?.id !== next.run?.id
  const arrived = arrival.value?.id !== next.arrival?.id
  if (!state.value || changed) creating.value = !next.run
  state.value = next
  if (changed || !next.run || (arrived && !editing.value) ||
      (editing.value && !samples.value.some(s => s.id === editing.value?.id))) edit()
  if (changed || !samples.value.length) load.value = last.value?.load_g ?? 0
}

let refreshPending = false
async function update(task: () => Promise<MeasurementState>, message?: string) {
  if (pending.value) return
  pending.value = true
  error.value = ''
  try {
    apply(await task())
    if (message) {
      creating.value = false
      edit()
      emit('notify', message, 'ok')
    }
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
    if (message) emit('notify', error.value, 'err')
    if (!message && state.value) state.value = { ...state.value, arrival: null, reason: '未能获取最新点动，请刷新。' }
  } finally {
    pending.value = false
    if (refreshPending && props.active) refresh()
    refreshPending = false
  }
}

function refresh(id = run.value?.id) {
  if (pending.value) refreshPending = true
  else void update(() => measurements(id))
}

// Returning from the control page or finishing a jog requires a new server receipt.
watch([() => props.active, () => props.session, () => props.jogging], ([active]) => {
  if (active) refresh()
}, { immediate: true })

watch(() => props.active && state.value?.reason?.includes('等待点动稳定'), (settling, _, cleanup) => {
  if (!settling) return
  const timer = window.setTimeout(() => refresh(), 650)
  cleanup(() => clearTimeout(timer))
})

function create() {
  const d = draft.value
  const axis = kind.value === 'gripper' ? 6 : d.axis
  const name = d.name.trim() || [info.value.label, 'J' + axis, new Date().toLocaleString('zh-CN')].join(' · ')
  void update(async () => {
    const next = await saveMeasurement('runs', { name, kind: d.kind, axis, reference: d.reference.trim() || '未登记' })
    d.name = ''
    return next
  }, '已创建测量组')
}

function record() {
  if (!run.value || !arrival.value || cannotSample.value || editing.value || pending.value) return
  const body = {
    run_id: run.value.id, arrival_id: arrival.value.id, load_g: load.value,
    external_mm: measured.value ? external.value : null,
  }
  void update(() => saveMeasurement('sample', body), '已保存本次测量')
}

function revise() {
  if (!editing.value || !run.value || !valid.value) return
  const body = { run_id: run.value.id, sample_id: editing.value.id, external_mm: external.value }
  void update(() => saveMeasurement('external', body), '已更新外部实测值')
}

async function undo() {
  if (!last.value || !run.value) return
  const body = { run_id: run.value.id, sample_id: last.value.id }
  if (await props.confirmControl('将删除最后一条回读及对应的实测数据。撤销后需要重新定位才能再采样。', '撤销末条', '撤销本次测量？')) {
    void update(() => saveMeasurement('undo', body), '已撤销末条测量')
  }
}

function format(value: number | string) {
  return typeof value === 'number' ? Number(value.toFixed(4)) : value
}
</script>


<template>
  <div v-if="active" class="measure-space" data-testid="measurement">
    <div class="sheet">
      <header>
        <h2>机械误差测量</h2>
        <span class="readonly">只读采样</span>
        <button v-if="!panel" class="action" @click="emit('showPanel')"><PanelRightOpen />展开面板</button>
        <button v-if="!state?.runs.length" class="action" :disabled="pending" @click="refresh()"><RefreshCw />刷新</button>
      </header>
      <div v-if="state?.runs.length" class="toolbar">
        <select :value="run?.id" aria-label="选择测量组" :disabled="pending"
                @change="refresh(($event.target as HTMLSelectElement).value)">
          <option v-for="g of state.runs" :key="g.id" :value="g.id">{{ g.name }} · J{{ g.axis }} · {{ g.count }} 条</option>
        </select>
        <button v-if="run && !creating" class="action" :disabled="pending" @click="creating = true; edit(); emit('showPanel')">
          <Plus />新建测量组
        </button>
        <button class="action" :disabled="pending" @click="refresh()"><RefreshCw />刷新</button>
        <div v-if="run && !creating" class="exports">
          <a :href="exportUrl(run.id)" download><Download />JSON</a>
          <a :href="exportUrl(run.id, true)" download><Download />CSV</a>
        </div>
      </div>
      <p v-if="error" role="alert" class="warn">{{ error }}</p>
      <template v-if="creating">
        <h3>选择要测的误差</h3>
        <div class="kind-grid">
          <button v-for="(item, key) in kinds" :key="key" :aria-pressed="kind === key" :disabled="pending"
                  :class="{ active: kind === key }" @click="draft.kind = key; emit('showPanel')">
            <strong>{{ item.label }} <Check v-if="kind === key" /></strong>
            <span>{{ item.guide }}</span>
          </button>
        </div>
        <h3>测量前准备</h3>
        <p>固定相机和测量基准，标记同一个测点。用有尺度参照的画面或非接触量具读取毫米值。切勿在带电时伸手测量。</p>
        <p>只有回读时可分析关节数据和模型估算。真实位移和夹爪内距需要外部实测，可稍后补录。</p>
      </template>
      <template v-else-if="run">
        <h3>
          {{ info.label }} · {{ JOINT_META[index].short }}
          <small>{{ samples.length }} 条记录 · {{ run.summary.external_count }} 条实测</small>
          <span :class="run.summary.ready ? 'ready' : 'muted'">{{ run.summary.ready ? '实测样本已齐' : '实测待补充' }}</span>
        </h3>
        <p>{{ info.guide }}</p>
        <p class="meta">实测基准 / 工具 · {{ run.reference }}　建组时间 · {{ new Date(run.created_at).toLocaleString('zh-CN') }}</p>
        <div class="metrics" v-if="run.summary.metrics.length">
          <div v-for="(metric, i) in run.summary.metrics" :key="i">
            <small :class="metric.source">{{ sources[metric.source] }}</small>
            <div>{{ metric.label }}</div>
            <b>{{ format(metric.value) }}</b> {{ metric.unit }}
          </div>
        </div>
        <p v-for="note in run.summary.notes" :key="note" class="meta">{{ note }}</p>
        <div v-if="run.summary.curve?.length" class="table-box">
          <table aria-label="夹爪开度对照表">
            <thead><tr><th>方向</th><th>J6 目标 (ticks)</th><th>J6 回读 (ticks)</th><th>实际内距 (mm)</th><th>极差 (mm)</th><th>样本数</th></tr></thead>
            <tbody>
              <tr v-for="(point, i) in run.summary.curve" :key="i">
                <td>{{ point.direction === 'increasing' ? 'J6 递增' : 'J6 递减' }}</td>
                <td>{{ point.target_tick }}</td>
                <td>{{ format(point.tick) }}</td><td>{{ format(point.width_mm) }}</td>
                <td>{{ format(point.spread_mm) }}</td><td>{{ point.count }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <h3>测量记录 <small>最新在前 · 位置单位 ticks · 距离单位 mm</small>
          <button v-if="last" :disabled="pending || !!editing" @click="undo"><Undo2 />撤销末条</button>
        </h3>
        <div v-if="samples.length" class="table-box">
          <table aria-label="测量记录">
            <thead>
              <tr><th>序号</th><th>J{{ run.axis }} 起点 → 目标</th><th>回读 / 极差</th>
                <th>载荷 (g)</th><th>模型 XYZ</th><th>实测 {{ info.fields.join(' ') }}</th><th></th></tr>
            </thead>
            <tbody>
              <template v-for="(s, i) in [...samples].reverse()" :key="s.id">
                <tr :class="{ selected: editing?.id === s.id }">
                  <td :title="new Date(s.created_at).toLocaleString('zh-CN')">{{ samples.length - i }}</td>
                  <td>{{ s.start[index] }} → {{ s.target[index] }}</td>
                  <td>{{ s.ticks[index] }} / {{ s.spread[index] }}</td><td>{{ s.load_g }}</td>
                  <td>{{ s.tcp_mm.map(format).join(' · ') }}</td>
                  <td class="external">{{ s.external_mm?.map(format).join(' · ') ?? '—' }}</td>
                  <td><button :disabled="pending" @click="edit(s)">{{ s.external_mm ? '更正' : '补录' }}</button></td>
                </tr>
                <tr v-if="s.warning"><td colspan="7" class="warn">{{ s.warning }}</td></tr>
              </template>
            </tbody>
          </table>
        </div>
        <p v-else-if="arrival && canSample">已检测到一次点动，请核对右侧目标。保存首条回读后，该目标会成为本组基准。</p>
        <p v-else>还没有记录。请先到「控制」页，在电脑控制下执行一次预演姿态，再回这里采样。首条记录的目标会成为本组基准。</p>
        <p class="meta">关节回读和模型位置不能替代实测。结果仅保存在测量组，不改写标定或自动补偿。</p>
      </template>
    </div>
  </div>
  <Teleport v-if="active" defer to="#mechanical-tools">
    <div class="tool-forms measure-tools">
      <section v-if="creating">
        <h3>新建测量组 · {{ info.label }}</h3>
        <label v-if="kind !== 'gripper'">从哪个关节接近目标
          <select v-model="draft.axis" :disabled="pending">
            <option v-for="joint in JOINT_META.slice(0, 5)" :key="joint.id" :value="joint.id">{{ joint.short }}</option>
          </select>
        </label>
        <p v-else>测量关节 · J6 夹爪</p>
        <label>测量组名称
          <input v-model="draft.name" :disabled="pending" maxlength="60" placeholder="留空使用项目和时间" />
        </label>
        <label>实测基准 / 工具
          <input v-model="draft.reference" :disabled="pending" maxlength="120" placeholder="如夹爪座标记点、相机标定版本" />
        </label>
        <p class="meta">每组固定测点和参照系。更换设备、测点或标定后请新建一组。</p>
        <button class="btn-industrial primary" :disabled="pending" @click="create">创建测量组</button>
        <button v-if="run" class="btn-industrial" :disabled="pending" @click="creating = false; edit()">返回当前组</button>
      </section>
      <section v-else-if="run">
        <h3 v-if="editing">第 {{ samples.findIndex(s => s.id === editing?.id) + 1 }} 条 · 录入实测值</h3>
        <template v-else>
          <h3>定位与采样 · J{{ run.axis }}</h3>
          <p class="meta">在「控制」页预演并核对路径，手动执行后回本页。J{{ run.axis }} 起点和目标至少相差 10 ticks。{{ approach }}</p>
          <p v-if="run.target" class="target">基准目标 J1–J6<br />{{ run.target.join(' · ') }}</p>
          <div class="flex gap-2">
            <button class="btn-industrial grow" @click="emit('control')">去控制 <ArrowRight /></button>
            <button v-if="run.target" class="btn-industrial grow" :disabled="!canSample || pending"
                    @click="emit('preview', run.target)"><Eye />载入基准到 3D</button>
          </div>
          <p v-if="run.target" class="meta">
            {{ kind === 'gripper' ? '载入后只调整 J6。' : kind === 'gravity' ? '保持 J1–J5 目标不变。' : '离开基准后再返回，六轴目标保持一致。' }}载入只更新预演。
          </p>
          <div v-if="arrival && canSample" class="receipt">
            最近点动 J{{ run.axis }} · {{ arrival.start[index] }} → {{ arrival.target[index] }} · 回读 {{ arrival.actual[index] }}
            <p v-if="!run.target || run.target.some((v, i) => v !== arrival?.target[i])">本次目标 {{ arrival.target.join(' · ') }}</p>
            <p v-if="arrival.warning" class="warn">{{ arrival.warning }}</p>
          </div>
          <label>载荷 (g) · 空载填 0
            <input v-model.number="load" type="number" min="0" max="10000" step="any" :disabled="pending || (kind !== 'gravity' && !!last)" />
          </label>
        </template>
        <div>
          <p>外部实测 (mm) <small>{{ editing ? '请填完整' : '可留空，稍后补录' }}</small></p>
          <div class="flex gap-2 mt-1">
            <label v-for="(label, i) in info.fields" :key="label" class="min-w-0 grow">
              {{ label }}
              <input v-model.number="external[i]" type="number" :min="kind === 'gripper' ? 0 : -10000"
                max="10000" step="any" placeholder="—" :disabled="pending" :aria-label="'实测 ' + label" />
            </label>
          </div>
        </div>
        <p class="meta">请用标定画面或非接触量具读数，勿带电伸手测量。</p>
        <template v-if="editing">
          <button class="btn-industrial primary" :disabled="pending || !valid" @click="revise">保存实测值</button>
          <button class="btn-industrial" :disabled="pending" @click="edit()">取消</button>
        </template>
        <div v-else class="capture-footer">
          <p v-if="cannotSample" class="meta">{{ cannotSample }}</p>
          <button class="btn-industrial primary" :disabled="pending || !!cannotSample" @click="record">
            {{ measured ? '采样并保存实测值' : '采集关节回读' }}
          </button>
        </div>
      </section>
    </div>
  </Teleport>
</template>

<style scoped>
.measure-space {
  height: 100%;
  overflow: auto;
  color: #d9e1ee;
  line-height: 1.6;
  padding: clamp(14px, 2vw, 28px);
}
.sheet { max-width: 1160px; margin: auto; }
.measure-space :is(header, h3, .toolbar, .exports) { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.measure-space header { margin-bottom: 16px; }
.measure-space h2 { font-size: 19px; color: #fff; font-weight: 600; }
.measure-space h3 { font-size: 15px; font-weight: 600; margin: 18px 0 8px; }
.measure-space h3 small { font-weight: 400; }
.measure-space p { margin: 6px 0; color: #b5c0cf; overflow-wrap: anywhere; }
.measure-space p.warn { color: #ffc76b; }
.measure-space .toolbar { padding-bottom: 14px; border-bottom: 1px solid var(--line); }
.measure-space .toolbar select { flex: 1 1 230px; padding: 0 8px; }
.measure-space :is(.action, select, a) { border: 1px solid #384353; border-radius: 6px; height: 34px; font-size: 13px; }
.measure-space .action { background: #222933; }
.measure-space .action:enabled:hover { background: #354255; }
.measure-space a { display: inline-flex; align-items: center; gap: 5px; color: #b7d2fe; padding: 0 10px; }
.measure-space a:hover { border-color: #5694ff; }
.measure-space h3 button, .measure-space .exports, .measure-space header button { margin-left: auto; }
.measure-space .kind-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: 12px; }
.kind-grid button {
  display: block;
  text-align: left;
  white-space: normal;
  padding: 16px;
  border: 1px solid #384252;
  background: #1b2028;
}
.kind-grid button.active { background: #1d304b; color: #a7caff; border-color: #528be0; }
.kind-grid button strong { display: flex; justify-content: space-between; margin-bottom: 5px; font-size: 15px; }
.kind-grid span { font-size: 13px; color: #bac6d5; }
.metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 1px; margin: 14px 0; }
.metrics > div { padding: 12px 16px; background: #1d232b; font-size: 13px; }
.metrics b { font: 600 21px var(--mono); color: #fff; overflow-wrap: anywhere; }
.measure-space .external, .measure-space .ready { color: #72e0bc; }
.measure-space .encoder { color: #8dbfff; }
.measure-space .model { color: #e6c086; }
.readonly, .ready { font-size: 12px; border-radius: 4px; padding: 3px 8px; background: #153831; color: #7ce1c1; }
.table-box { overflow: auto; max-height: 44vh; margin: 10px 0; border: 1px solid var(--line); border-radius: 6px; }
table { width: 100%; text-align: left; font-size: 12px; white-space: nowrap; font-variant-numeric: tabular-nums; }
td, th { padding: 6px 10px; border-bottom: 1px solid var(--line); }
th { background: #222934; color: #c0c9d7; font-weight: 500; position: sticky; top: 0; }
td button { min-height: 26px; color: #9cc5ff; }
td.warn { white-space: normal; }
tr.selected { background: #20334d; }
.target, .receipt { padding: 8px; background: #111820; color: #b9d3ef; border-radius: 5px; font-size: 13px; }
.measure-tools { font-size: 13px; line-height: 1.5; }
.measure-tools section { gap: 10px; }
.capture-footer { position: sticky; bottom: 0; background: var(--panel); padding: 6px 0 10px; }
.capture-footer button { width: 100%; }
.capture-footer p { margin-bottom: 6px; }
</style>
