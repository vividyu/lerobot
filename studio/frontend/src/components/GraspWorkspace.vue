<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, reactive, ref, shallowRef, watch } from 'vue'
import {
  ArrowRight, Camera, CameraOff, Circle, Database, PanelRightOpen, Power, Save, Trash2, Video,
} from 'lucide-vue-next'
import { studioApi } from '../services/studioApi'
import CameraStream from './CameraStream.vue'
import {
  CAMERA_LABELS, JOINT_META, isFactoryControl,
  type CameraName, type HardwareYamlConfig, type JobStatus, type LocalDataset,
  type PickConfig, type PickStatus, type TelemetrySnapshot,
} from '../types/studio'

const props = defineProps<{
  active: boolean
  openTable: boolean
  panel: boolean
  telemetry: TelemetrySnapshot
  fresh: boolean
  canOperate: boolean
  job: JobStatus
  yaml: HardwareYamlConfig
  datasets: LocalDataset[]
  confirmControl: (text: string, action: string, title: string) => Promise<boolean>
}>()
const emit = defineEmits<{
  busy: [busy: boolean]
  'show-panel': []
  'show-pick': []
  saved: [dataset: LocalDataset]
  train: [dataset: LocalDataset]
  notify: [message: string, kind: 'ok' | 'warn' | 'err']
}>()

const frequencies = [5, 10, 15, 20, 25, 30]
const defaultTask = '从灯箱里夹起白色玉石，移到灯箱外的固定垫上方，松开夹爪。'
// LeRobot requires an exact task match when appending to an existing dataset.
function taskLabel(value: string) {
  return value === 'Pick up the white jade stone from the lightbox and release it onto the fixed pad outside.'
    ? defaultTask : value
}
const draft = reactive<PickConfig>({
  repo_id: 'local/jade_pick_place_v1',
  task: defaultTask,
  fps: 10,
})
const labels: Record<PickStatus['phase'], string> = {
  idle: '待采集', preparing: '准备中', recording: '正在采集', stopping: '正在停止',
  saving: '正在保存', saved: '已保存', discarded: '已舍弃', error: '采集未完成',
}
const status = shallowRef<PickStatus>()
const phase = computed(() => status.value?.phase ?? 'idle')
const recording = computed(() => phase.value === 'recording')
const preparing = computed(() => phase.value === 'preparing')
const canStop = computed(() => preparing.value || recording.value)
const writing = computed(() => phase.value === 'stopping' || phase.value === 'saving')
const pending = ref(false)
const busy = computed(() => pending.value || canStop.value || writing.value)
const watchStatus = computed(() => props.active || busy.value || props.telemetry.state === 'TELEOP_RECORD')
const statusError = ref('')
const actionError = ref('')
const problem = computed(() => actionError.value || statusError.value || status.value?.error)
// Retain the custom draft when switching to a locked dataset and back. A delayed
// health response must not replace a task or frequency already being edited.
const editedId = ref(false)
const editingDetails = ref(false)
// Keep new table demonstrations separate from the original lightbox dataset.
watch(() => props.openTable, open => {
  if (editedId.value || editingDetails.value || busy.value || status.value?.repo_id) return
  draft.repo_id = open ? 'local/jade_pick_table_v1' : 'local/jade_pick_place_v1'
  draft.task = open ? '从开放桌面上夹起白色玉石，移到固定垫上方，松开夹爪。' : defaultTask
}, { immediate: true })
watch(() => draft.repo_id, () => { editingDetails.value = false }, { flush: 'sync' })
const known = computed(() => props.datasets.find(d => d.pick_fps && d.repo_id === draft.repo_id.trim()))
const preset = computed(() => editingDetails.value ? undefined : known.value)
const task = computed(() => preset.value?.pick_task ?? draft.task)
const taskDescription = computed({
  get: () => preset.value?.pick_task ? taskLabel(preset.value.pick_task) : draft.task,
  set: (value: string) => { editingDetails.value = true; draft.task = value },
})
const frequency = computed({
  get: () => preset.value?.pick_fps ?? draft.fps,
  set: (value: number) => { editingDetails.value = true; draft.fps = value },
})
const savedDataset = computed<LocalDataset | undefined>(() => {
  const s = status.value
  if (s?.phase === 'saved' && s.episodes > 0) return { repo_id: s.repo_id, root: s.root, pick_fps: s.fps, pick_task: s.task }
})
watch(busy, value => emit('busy', value))
watch(savedDataset, (dataset, old) => {
  if (dataset && dataset.repo_id !== old?.repo_id) emit('saved', dataset)
})

function accept(next: PickStatus) {
  const previous = status.value
  status.value = next
  statusError.value = ''
  if (next.repo_id && ((!previous && !editedId.value && !editingDetails.value) ||
      (next.recording_id !== previous?.recording_id && canStop.value))) {
    draft.repo_id = next.repo_id
    editingDetails.value = false
    if (!known.value?.pick_task) draft.task = taskLabel(next.task)
    if (!known.value?.pick_fps) draft.fps = next.fps
  }
  if (previous && previous.phase !== next.phase) {
    if (next.phase === 'saved') emit('notify', `已保存至 ${next.repo_id}，共 ${next.episodes} 条示教`, 'ok')
    if (next.phase === 'error') emit('notify', next.error || next.message || '示教采集失败', 'err')
  }
}

// A slow pre-start GET must never replace a newer start/stop response.
let revision = 0
let timer: number | undefined
let disposed = false
function schedule(delay: number) {
  window.clearTimeout(timer)
  if (!disposed && watchStatus.value && !pending.value) timer = window.setTimeout(refresh, delay)
}
async function refresh() {
  const current = ++revision
  try {
    const next = await studioApi.pickStatus()
    if (current === revision) accept(next)
  } catch {
    if (current === revision) statusError.value = '采集状态未更新，请检查网关。紧急情况请使用顶栏急停。'
  } finally {
    if (current === revision) schedule(busy.value ? 350 : 1600)
  }
}
watch(watchStatus, enabled => {
  revision++
  window.clearTimeout(timer)
  if (enabled) schedule(0)
}, { immediate: true })
onBeforeUnmount(() => {
  disposed = true
  revision++
  window.clearTimeout(timer)
})
async function send(action: () => Promise<PickStatus>) {
  if (pending.value) return
  revision++
  window.clearTimeout(timer)
  pending.value = true
  actionError.value = ''
  try {
    accept(await action())
  } catch (error) {
    actionError.value = error instanceof Error ? error.message : '网关未确认操作，请检查采集状态。'
    emit('notify', actionError.value, 'err')
  } finally {
    pending.value = false
    schedule(100)
  }
}

const reason = computed(() => {
  const t = props.telemetry
  if (busy.value) return ''
  if (!status.value || statusError.value) return '等待网关确认采集状态。'
  if (props.job.running) return '请先结束当前任务。'
  if (!t.estop && isFactoryControl(t.firmware)) return '请先在控制页接管从臂并进入电脑控制。'
  if (t.estop || t.firmware?.mode === 'locked') return '已急停。请先检查设备，在控制页解除锁定。'
  if (!t.follower_connected) return '请先连接从臂，并在设置中确认主臂串口。'
  if (!t.leader_port || t.leader_port === t.follower_port) return '请在设置中确认主臂、从臂使用不同的串口。'
  if (t.firmware?.mode !== 'pc' || t.sync_mode !== 'pc') return '请在控制页切换到电脑控制，采集时由工控台带动从臂。'
  if (!props.fresh) return '从臂位置未更新，请先检查供电和连接。'
  if (!t.firmware.authorized || !t.torque_requested) return '请在控制页确认现场安全后，点击「全部上电」。'
  if (t.pulse_owner === false) return '请在持有控制权的窗口操作。'
  if (props.yaml.front_cam === props.yaml.wrist_cam) return '请在设置中为全局和夹爪摄像头选择不同的设备。'
  if (!props.canOperate) return '请等待当前操作结束和控制连接恢复。'
  if (!/^local\/[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(draft.repo_id.trim())) {
    return '请用 local/ 开头，后接 1～64 位字母、数字、短横线或下划线，首位为字母或数字。'
  }
  if (!task.value.trim() || task.value.trim().length > 300) return '请输入 1～300 字的任务描述。'
  if (known.value && (frequency.value !== known.value.pick_fps ||
      (known.value.pick_task && task.value.trim() !== known.value.pick_task))) {
    return '已找到同名数据集，任务或频率不一致。请另取 ID 或重新选择此数据集。'
  }
  return ''
})
async function start() {
  const session = props.telemetry.firmware?.session
  if (reason.value || busy.value || session === undefined) return
  const { leader_port, follower_port } = props.telemetry
  const confirmed = await props.confirmControl(
    `主臂 ${props.telemetry.leader_port} 将卸力，从臂 ${props.telemetry.follower_port} 将平滑对齐主臂并跟随。请先托稳主臂、对齐两臂和夹爪，确认周围无人且路径无障碍。请在 60 秒内主动保存，超时自动停止并舍弃本条。`,
    '确认并开始', '开始抓取示教？',
  )
  await nextTick()
  const token = props.telemetry.pulse_token
  if (!confirmed || !props.active || busy.value || reason.value ||
      !token || session !== props.telemetry.firmware?.session ||
      leader_port !== props.telemetry.leader_port || follower_port !== props.telemetry.follower_port) return
  const config = { repo_id: draft.repo_id.trim(), task: task.value.trim(), fps: frequency.value }
  await send(() => studioApi.startPick(config, session, token))
}
async function stop(save: boolean) {
  const id = status.value?.recording_id
  if (!id || !canStop.value || (save && !recording.value)) return
  // A failed telemetry lease must not prevent the operator from stopping this recording.
  await send(() => studioApi.stopPick(id, save))
}

const cameras: CameraName[] = ['front', 'wrist']
const preview = ref(false)
const cameraBusy = computed(() => props.job.running && props.job.uses_camera)
const sizes = reactive({ front: '', wrist: '' })
const faults = reactive({ front: false, wrist: false })
for (const camera of cameras) {
  watch(() => props.yaml[`${camera}_cam`], () => {
    sizes[camera] = ''
    faults[camera] = false
  })
}
function togglePreview() {
  preview.value = !preview.value
  for (const id of cameras) {
    sizes[id] = ''
    faults[id] = false
  }
}
function dimensions(id: CameraName, event: Event) {
  const img = event.target as HTMLImageElement
  sizes[id] = img.naturalWidth + ' × ' + img.naturalHeight
}
watch([() => props.active, cameraBusy], ([shown, exclusive]) => {
  if (preview.value && (!shown || exclusive)) togglePreview()
})
</script>

<template>
  <div v-if="active" class="pick-stage">
    <header class="pick-heading">
      <span class="inline-flex items-center gap-2"><Video class="blue" />双摄同步采集</span>
      <span :class="{ ok: phase === 'saved', err: recording || phase === 'error' }" role="status">
        {{ statusError ? '状态未确认' : labels[phase] }}
      </span>
      <button class="ml-auto" :class="{ active: preview }" :disabled="!!cameraBusy"
        :aria-pressed="preview" @click="togglePreview" data-testid="pick-preview">
        <Power />{{ preview ? '关闭预览' : '打开双路预览' }}
      </button>
      <button v-if="!panel" @click="emit('show-panel')"><PanelRightOpen />采集设置</button>
    </header>

    <div class="pick-metrics" v-if="status && phase !== 'idle'">
      <span>时长 <b>{{ status.elapsed_s.toFixed(1) }} s</b></span>
      <span>样本 <b>{{ status.frames }} 帧</b></span>
      <span>实采 <b>{{ status.actual_fps.toFixed(1) }} Hz</b></span>
      <span>双摄最大时差 <b>{{ status.max_skew_ms.toFixed(1) }} ms</b></span>
    </div>
    <div class="pick-cameras">
      <section v-for="camera in cameras" :key="camera">
        <h3>
          <Camera class="blue" />{{ CAMERA_LABELS[camera] }}
          <small>设备 {{ camera === 'front' ? yaml.front_cam : yaml.wrist_cam }}</small>
          <small class="ml-auto" v-if="preview && !faults[camera]">{{ sizes[camera] || '连接中…' }}</small>
        </h3>
        <div class="pick-feed">
          <CameraStream v-if="preview && !faults[camera]" :alt="CAMERA_LABELS[camera]"
            :camera="camera" :yaml="yaml"
            @error="faults[camera] = true" @load="dimensions(camera, $event)" />
          <div v-else class="pick-empty" :class="{ warn: faults[camera] }">
            <CameraOff />
            {{ cameraBusy ? '任务独占摄像头' : faults[camera] ? '预览失败，检查设备后重新打开' :
              camera === 'wrist' ? '检查两指尖与玉石边缘' : openTable ? '检查玉石、底板和固定落点' : '检查玉石、灯箱前沿和固定落点' }}
          </div>
        </div>
      </section>
    </div>
    <div class="pick-joints">
      <h3>从臂六轴 <small>实时遥测 · ticks</small><small class="ml-auto" v-if="!fresh">未取得实时位置</small></h3>
      <table>
        <thead>
          <tr><th>关节</th><th v-for="joint in JOINT_META" :key="joint.id">{{ joint.short }}</th></tr>
        </thead>
        <tbody>
          <tr>
            <th class="ok">实测</th>
            <td v-for="(joint, i) in JOINT_META" :key="joint.id">{{ fresh ? telemetry.follower_ticks[i] ?? '—' : '—' }}</td>
          </tr>
          <tr>
            <th class="blue">已发目标</th>
            <td v-for="(joint, i) in JOINT_META" :key="joint.id">{{ fresh ? telemetry.commanded_ticks?.[i] ?? '—' : '—' }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <Teleport to="#pick-tools">
      <div class="tool-forms pick-panel">
        <section>
          <h3>主从示教 <small>主臂 {{ telemetry.leader_port || '未设置' }} → 从臂 {{ telemetry.follower_port || '未设置' }}</small></h3>
          <p v-if="problem" class="err" role="alert">{{ problem }}</p>
          <p v-else-if="status?.message && busy" class="blue">{{ status.message }}</p>
          <p v-if="reason" class="warn">{{ reason }}</p>
          <p v-else-if="!busy" class="meta">请先托稳主臂、对齐并清场。开始后主臂卸力，从臂对齐并跟随。</p>
          <button v-if="!canStop" class="btn-industrial primary" data-testid="pick-start"
            :disabled="busy || !!reason" @click="start">
            <Circle class="fill-current" />{{ writing ? labels[phase] : pending ? '正在请求…' : '开始采集' }}
          </button>
          <template v-else>
            <button v-if="recording" class="btn-industrial primary" :disabled="pending" @click="stop(true)"
              data-testid="pick-save"><Save />停止并保存</button>
            <button class="btn-industrial" :disabled="pending" @click="stop(false)" data-testid="pick-discard">
              <Trash2 />{{ preparing ? '取消准备' : '停止并舍弃本条' }}
            </button>
          </template>
          <p v-if="preparing" class="meta">保持主臂稳定，等显示「正在采集」后再示教。</p>
          <p v-else-if="recording" :class="status && status.elapsed_s >= 50 ? 'warn' : 'meta'">
            请在 60 秒内保存，超时自动舍弃本条。切换页面或关闭预览不会停止采集。
          </p>
          <p class="meta" v-else-if="!writing">每条只示范一次取放，松爪并退出后保存。至少录满 1 秒，满 60 秒自动停止并舍弃本条。</p>
        </section>
        <section v-if="savedDataset && status">
          <h3 class="inline-flex items-center gap-2"><Database class="ok" />已保存 {{ status.episodes }} 条 · {{ status.total_frames }} 帧</h3>
          <p class="meta path">{{ savedDataset.root }}</p>
          <button class="btn-industrial" data-testid="pick-train" :disabled="busy" @click="emit('train', savedDataset)">
            填入 ACT 训练页 <ArrowRight />
          </button>
        </section>
        <section>
          <h3>LeRobot 数据集 <small>本地保存</small></h3>
          <label>数据集 ID
            <input v-model="draft.repo_id" :disabled="busy" list="pick-datasets" data-testid="pick-repo" @input="editedId = true" />
          </label>
          <datalist id="pick-datasets">
            <option v-for="d in datasets.filter(d => d.pick_fps)" :key="d.root" :value="d.repo_id">{{ d.pick_fps }} Hz</option>
          </datalist>
          <label>任务描述
            <textarea v-model="taskDescription" rows="4" :disabled="busy" :readonly="!!preset?.pick_task" maxlength="300" data-testid="pick-task" />
          </label>
          <label>采集频率
            <select v-model.number="frequency" :disabled="busy || !!preset" data-testid="pick-fps">
              <option v-for="hz in frequencies" :key="hz" :value="hz">{{ hz }} Hz</option>
            </select>
          </label>
          <p v-if="preset?.pick_task" class="meta">已载入该数据集的任务和频率。保存时追加一条示教。若需更改，请使用新的数据集 ID。</p>
          <p v-else class="meta">同一数据集保持任务描述和频率一致。先以 10 Hz 试录一条，检查双路画面与夹爪开合是否同步。</p>
        </section>
      </div>
    </Teleport>
  </div>

  <div v-if="busy && (!active || !panel)" class="task-line pick-task">
    <button @click="emit('show-pick')"><Video />示教 · {{ labels[phase] }}</button>
    <button v-if="recording" :disabled="pending" @click="stop(true)">停止并保存</button>
    <button v-if="canStop" :disabled="pending" @click="stop(false)">{{ preparing ? '取消准备' : '停止并舍弃' }}</button>
  </div>
</template>

<style scoped>
.pick-stage {
  height: 100%;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  overflow: auto;
}
.pick-heading, .pick-stage h3, .pick-metrics {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.pick-heading { font-weight: 600; }
.pick-heading button { background: var(--hover); }
.pick-metrics { justify-content: space-between; color: var(--muted); }
.pick-metrics b { color: #e2e8f0; font: 14px var(--mono); }
.pick-cameras {
  flex: 1;
  min-height: 160px;
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
}
.pick-cameras section, .pick-joints {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}
.pick-stage h3 { padding: 9px 12px; border-bottom: 1px solid var(--line); }
.pick-feed { position: relative; flex: 1; background: #0c1015; }
.pick-feed img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
.pick-empty {
  height: 100%;
  display: grid;
  justify-items: center;
  align-content: center;
  padding: 8px;
  gap: 12px;
  text-align: center;
}
.pick-empty:not(.warn) { color: var(--muted); }
.pick-empty svg { width: 26px; height: 26px; }
.pick-joints { flex: none; overflow-x: auto; }
.pick-joints table { table-layout: fixed; text-align: center; min-width: 440px; }
.pick-joints th, .pick-joints td { padding: 6px 0; font-weight: normal; }
.pick-joints thead { color: var(--muted); font-size: 12px; }
.pick-joints td { font: 14px var(--mono); }
.pick-joints tbody tr { border-top: 1px solid var(--line); }
.pick-panel p { line-height: 1.55; overflow-wrap: anywhere; }
.pick-panel .path { user-select: text; }
.pick-panel textarea {
  display: block;
  margin-top: 5px;
  width: 100%;
  resize: vertical;
  padding: 6px 8px;
  border: 1px solid #39414e;
  border-radius: 5px;
  background: #11161c;
  color: #e4e9f2;
}
.pick-panel :is(select, input, textarea):disabled { opacity: .7; }
.pick-task { z-index: 2; white-space: nowrap; }
@media (max-height: 810px) {
  .pick-stage { gap: 8px; padding: 8px; }
  .pick-joints th, .pick-joints td { padding: 3px 0; }
}
</style>
