<script setup lang="ts">
import { computed, nextTick, ref, reactive, watch, onBeforeUnmount, onMounted } from 'vue'
import {
  Camera,
  CameraOff,
  Maximize2,
  Minimize2,
  ScanSearch,
  Route,
  Home,
  Crosshair,
  Square,
  Power,
  MoveRight,
} from 'lucide-vue-next'
import { requestJson } from '../services/studioApi'
import CameraStream from './CameraStream.vue'
import type { TableConfig } from '../services/colorSort'
import {
  axisValue,
  CAMERA_LABELS,
  canDriveFollower,
  type CameraName,
  type HardwareYamlConfig,
  type Workspace,
  type PhotoPlan,
  type JobStatus,
  type TcpPose,
  type UrdfCalibration,
  type TelemetrySnapshot,
  type LightboxConfig,
} from '../types/studio'

type Result = {
  camera: CameraName
  captured_at: string
  snapshot_url: string
  model_name: string
  top1_class: string
  confidence: number
  top5: { name: string; confidence: number }[]
  inspection_ms: number
  recommended_bin: { number: string; label: string }
  review_required: boolean
  reason: string
  threshold: number
}
type PhotoInfo = {
  active?: PhotoPlan | null
  reference: Record<string, number>
  available: boolean
  pose: null | { ticks: number[]; tcp: TcpPose; saved_at: string; calibration: string }
}
const props = defineProps<{
  confirmControl: (message: string, action?: string, title?: string) => Promise<boolean>
  canReturn: boolean
  stopPending: boolean
  workspace: Workspace
  presenting: boolean
  fresh: boolean
  hasLastRealPose: boolean
  poseDisabledReason: string
  telemetry: TelemetrySnapshot
  yaml: HardwareYamlConfig
  job: JobStatus
  calibration: UrdfCalibration
  lamp: LightboxConfig
  table: TableConfig | null
}>()
const backendUrl = defineModel<string>('backendUrl', { required: true })
const active = computed(() => props.workspace === 'vision' && !props.presenting)
const zoom = ref(0)
const streams = reactive({ wrist: false, front: false })
const sizes = reactive({ wrist: '', front: '' })
const source = ref<CameraName>('wrist')
const locked = computed(() => props.job.running && props.job.uses_camera)
const idle = computed(
  () =>
    props.fresh &&
    !props.stopPending &&
    props.telemetry.state === 'IDLE_MONITOR' &&
    canDriveFollower(props.telemetry),
)
const result = ref<Result>()
const deviceId = (id: CameraName) => props.yaml[`${id}_cam`]
for (const id of Object.keys(CAMERA_LABELS) as CameraName[]) {
  watch(() => deviceId(id), () => {
    sizes[id] = ''
    if (result.value?.camera === id) result.value = undefined
  })
}
const health = ref<{ available: boolean; loaded: boolean; device: string }>()
const info = ref<PhotoInfo>()
const plan = ref<PhotoPlan>()
const destination = computed(() => plan.value?.destination_label || '拍照位')
const returning = computed(() => plan.value?.destination === 'home' || plan.value?.destination === 'high_home')
const reviewedId = ref('')
const armVisible = computed(() => !props.presenting && (!active.value || zoom.value <= 1))
const working = computed(() => ['planning', 'executing'].includes(plan.value?.state ?? ''))
// Camera requests may still be waiting on the classifier. Never let them
// occupy the motion slot or disable the stop button.
const motionPending = ref('')
const visionPending = ref('')
const pending = computed(() => motionPending.value || visionPending.value)
const visionError = ref('')
const message = ref('')
const danger = ref('')
const percent = (v: number) => (v * 100).toFixed(2) + '%'
const xyz = ['x_mm', 'y_mm', 'z_mm'] as const
let timer: number | undefined
function enlarge(i: number) {
  zoom.value = zoom.value === i ? 0 : i
}
function escape(e: KeyboardEvent) {
  if (e.key === 'Escape') zoom.value = 0
}
onMounted(() => {
  window.addEventListener('keydown', escape)
  void refresh()
})
onBeforeUnmount(() => {
  window.removeEventListener('keydown', escape)
  window.clearTimeout(timer)
})
function toggle(id: CameraName) {
  sizes[id] = ''
  streams[id] = !streams[id]
}
function reviewed() {
  if (!returning.value && armVisible.value && plan.value?.state === 'ready') reviewedId.value = plan.value.plan_id
}
const executable = computed(() => {
  const current = plan.value
  if (motionPending.value || current?.state !== 'ready' || !current.executable) return false
  return returning.value ? props.canReturn : !visionPending.value && idle.value && reviewedId.value === current.plan_id
})
function post<T>(url: string, body?: unknown) {
  return requestJson<T>(url, { method: 'POST', body: JSON.stringify(body) })
}
async function action(name: string, fn: () => Promise<void>) {
  const vision = name === 'health' || name === 'capture'
  const slot = vision ? visionPending : motionPending
  const error = vision ? visionError : danger
  if (slot.value) return
  slot.value = name
  error.value = ''
  if (!vision) message.value = ''
  try {
    await fn()
  } catch (e) {
    error.value = e instanceof Error ? e.message : '网关请求失败'
  } finally {
    slot.value = ''
  }
}
watch(backendUrl, () => {
  health.value = undefined
})
function check() {
  health.value = undefined
  action('health', async () => {
    health.value = await requestJson('/api/vision/health?backend_url=' + encodeURIComponent(backendUrl.value))
  })
}
function classify() {
  result.value = undefined
  action('capture', async () => {
    const camera = source.value
    const id = deviceId(camera)
    const response = await post<Result>('/api/vision/classify', { camera, backend_url: backendUrl.value })
    if (id !== deviceId(camera)) return
    result.value = response
    if (zoom.value && !motionPending.value && !working.value && !returning.value) zoom.value = 4
  })
}
async function refresh() {
  try {
    const data = await requestJson<PhotoInfo>('/api/photo-pose')
    info.value = data
    if (data.active && data.active.plan_id !== plan.value?.plan_id) track(data.active)
  } catch {
    danger.value = '无法读取拍照位配置'
  }
}
watch([active, locked], ([show, exclusive]) => {
  if (!show || exclusive) streams.wrist = streams.front = false
  if (!show) zoom.value = 0
})
watch(
  () => props.workspace,
  (w) => {
    if (w === 'vision' || w === 'control') refresh()
    else if (!working.value) plan.value = undefined
  },
)
watch(
  () => props.fresh,
  (isFresh) => {
    if (!isFresh && !working.value) {
      plan.value = undefined
      reviewedId.value = ''
    }
  },
)
watch([() => props.calibration, () => props.lamp], () => {
  if (!working.value && !returning.value) plan.value = undefined
})
watch(() => props.telemetry.firmware?.session, () => {
  reviewedId.value = ''
  if (!working.value) plan.value = undefined
})
async function save() {
  if (active.value) zoom.value = 1
  if (info.value?.pose && !await props.confirmControl('用当前从臂实测姿态覆盖独立拍照位？')) return
  if (!idle.value) return
  action('save', async () => {
    info.value = await post<PhotoInfo>('/api/photo-pose/save')
    plan.value = undefined
    message.value = '已保存实测姿态'
  })
}
function track(p: PhotoPlan) {
  window.clearTimeout(timer)
  plan.value = p
  if (!working.value) return
  timer = window.setTimeout(async () => {
    try {
      const data = await requestJson<PhotoPlan>('/api/photo-pose/plan/' + p.plan_id)
      if (plan.value === p || (plan.value?.plan_id === p.plan_id && plan.value.state === p.state)) track(data)
    } catch (error) {
      if (plan.value?.plan_id === p.plan_id && plan.value.state === p.state) {
        if (error instanceof Error && error.message === '规划已失效') {
          danger.value = '规划已失效，请重新计算'
          plan.value = undefined
          await refresh()
          return
        }
        danger.value = '规划状态读取失败，请核实从臂状态'
        track(p)
      }
    }
  }, 500)
}
function calculate(target: PhotoPlan['destination']) {
  if (working.value) return
  action('plan', async () => {
    reviewedId.value = ''
    if (active.value) zoom.value = 1
    plan.value = undefined
    if (target === 'photo') {
      track(await post('/api/photo-pose/plan'))
    } else {
      const data = await post<PhotoPlan>('/api/photo-pose/plan-return', {
        destination: target,
      })
      if (data.destination !== target)
        throw new Error('返程终点不符，请重新规划')
      track(data)
    }
  })
}
function cancel() {
  if (active.value) zoom.value = 1
  action('cancel', async () => track(await post('/api/photo-pose/cancel', { plan_id: plan.value?.plan_id })))
}
async function execute() {
  const current = plan.value
  if (!current || !executable.value) return
  if (active.value) zoom.value = 1
  const accepted = returning.value
    ? await props.confirmControl(
        [
          ...(current.warnings ?? []),
          current.pick_exit ? '先垂直抬升，请确认夹爪空载、上方及返程路径净空。' : '请确认夹爪无牵挂，人员和障碍物已离开返程路径。',
        ].join(' '),
        '确认返程',
        `返回${destination.value}？`,
      )
    : await props.confirmControl('规划未包含原石或临时物品。确认夹爪空载、工作区无人且预演路径无障碍？确认后从臂将保持当前开度移动至拍照位。')
  if (!accepted) return
  // The shared control prompt temporarily blocks all other arm commands.
  await nextTick()
  if (!executable.value || current.plan_id !== plan.value?.plan_id) return
  action('execute', async () => {
    reviewedId.value = ''
    try {
      track(await post('/api/photo-pose/execute', { plan_id: current.plan_id }))
    } catch (e) {
      plan.value = undefined
      await refresh()
      throw e
    }
  })
}
defineExpose({ calculate, execute, cancel, plan, executable, working, pending: motionPending, danger, message })
</script>
<template>
  <div v-show="workspace !== 'pick' || presenting" class="vision-stage" :class="{ split: active, focused: zoom }">
    <div class="tile" :class="{ chosen: zoom === 1, 'pose-section-disabled': active && !fresh }" @dblclick="active && enlarge(1)">
      <div v-if="active" class="tile-head">
        <em>01</em>从臂实时状态
        <small class="push" :class="fresh ? 'ok' : 'muted'"
          >{{ fresh ? '实时回读' : hasLastRealPose ? '姿态已冻结 · 禁用' : '未连接 · 禁用' }} ·
          {{ table ? (table.surveyed ? '开放桌面已标定' : '开放桌面示意') : (lamp.calibrated ? '灯箱已标定' : '灯箱示意') }}</small
        >
        <button @click="enlarge(1)" @dblclick.stop title="缩放从臂">
          <component :is="zoom ? Minimize2 : Maximize2" />
        </button>
      </div>
      <div class="arm-cell">
        <slot
          :arm-visible="armVisible"
          :photo="active"
          :reference="info?.reference"
          :plan="active || workspace === 'control' ? plan : undefined"
          :reviewed="reviewed"
        />
      </div>
    </div>
    <template v-if="active">
      <div
        v-for="(label, id, i) in CAMERA_LABELS"
        :key="id"
        class="tile"
        :class="{ chosen: zoom === i + 2 }"
        @dblclick="enlarge(i + 2)"
      >
        <div class="tile-head">
          <em>0{{ i + 2 }}</em
          >{{ label }}
          <small>设备 {{ deviceId(id) }}</small>
          <small v-if="source === id" class="tag">拍照源</small>
          <button
            class="push"
            :class="{ ok: streams[id] }"
            :disabled="!!locked"
            :aria-label="label + '开关'"
            :aria-pressed="streams[id]"
            @click="toggle(id)"
            @dblclick.stop
          >
            <Power />{{ streams[id] ? '关闭' : '开启' }}
          </button>
          <button @click="enlarge(i + 2)" @dblclick.stop :title="'缩放' + label">
            <component :is="zoom ? Minimize2 : Maximize2" />
          </button>
        </div>
        <div class="feed">
          <template v-if="streams[id]"
            ><CameraStream
              :camera="id"
              :yaml="yaml"
              :alt="label"
              @dimensions="sizes[id] = $event"
            /><small v-if="sizes[id]">{{ sizes[id] }}</small></template
          >
          <div v-else class="empty">
            <CameraOff /><span>{{ locked ? '任务独占摄像头' : '预览已关闭' }}</span>
          </div>
        </div>
      </div>
      <div class="tile" :class="{ chosen: zoom === 4 }" @dblclick="enlarge(4)">
        <div class="tile-head">
          <em>04</em>AI 推理结果 <small v-if="result" class="tag">Top-5</small>
          <small class="push" :class="{ ok: result }">{{
            visionPending === 'capture' ? '正在送检' : result ? '识别完成' : '等待拍照'
          }}</small>
          <button @click="enlarge(4)" @dblclick.stop title="缩放结果">
            <component :is="zoom ? Minimize2 : Maximize2" />
          </button>
        </div>
        <div v-if="result" class="result">
          <div class="summary">
            <img :src="result.snapshot_url" alt="本次送检快照" />
            <div>
              <b>{{ result.top1_class }}</b
              ><strong>{{ percent(result.confidence) }}</strong
              ><small :class="result.review_required ? 'warn' : 'ok'"
                >{{ result.review_required ? '需人工判读' : '达到阈值' }} ·
                {{ Math.round(result.threshold * 100) }}%</small
              >
            </div>
            <div class="bin" :class="result.review_required ? 'warn' : 'ok'">
              推荐料筐 <b>{{ result.recommended_bin.number }}</b
              ><small>{{ result.recommended_bin.label }}</small>
            </div>
          </div>
          <div class="ranks" aria-label="Top-5 候选结果">
            <div v-for="(r, i) in result.top5" :key="i">
              <span>{{ r.name }}</span
              ><i><i :style="{ width: percent(r.confidence) }"></i></i><span>{{ percent(r.confidence) }}</span>
            </div>
          </div>
          <small
            >{{ CAMERA_LABELS[result.camera] }} · {{ result.captured_at.slice(11) }}　{{
              result.model_name
            }}
            · {{ result.inspection_ms }} ms</small
          >
        </div>
        <div v-else class="empty">
          <ScanSearch /><span>{{
            visionPending === 'capture' ? '正在分析送检快照…' : '拍照后显示候选类别与推荐料筐'
          }}</span>
        </div>
      </div>
    </template>
  </div>
  <Teleport v-if="active" to="#vision-tools">
    <div class="vision-tools">
      <template v-if="active">
        <section>
          <h3>
            判类服务
            <small v-if="health" :class="health.loaded ? 'ok' : 'warn'"
              >{{ health.loaded ? '模型已加载' : '模型未加载' }} {{ health.device }}</small
            >
          </h3>
          <div class="pair">
            <input
              aria-label="判类服务地址"
              :disabled="!!pending"
              v-model.trim="backendUrl"
              placeholder="http://127.0.0.1:8000"
            /><button :disabled="!!pending" @click="check">{{ visionPending === 'health' ? '检测中' : '检测后端' }}</button>
          </div>
        </section>
        <section :class="{ 'pose-section-disabled': !fresh }">
          <div v-if="!fresh" class="pose-disabled-banner">{{ poseDisabledReason }} · 姿态与轨迹操作已禁用</div>
          <h3>
            拍照位管理<small>{{
              info?.pose ? '已保存 · ' + info.pose.saved_at.slice(0, 16).replace('T', ' ') : '未示教'
            }}</small>
          </h3>
          <div class="coordinates">
            <span v-for="k in xyz" :key="k"
              >{{ k[0].toUpperCase() }} <b>{{ info?.pose?.tcp[k].toFixed(1) ?? '—' }}</b></span
            ><small>mm</small>
          </div>
          <details v-if="info?.pose" open>
            <summary>关节姿态与标定版本</summary>
            <div class="fields">
              <small v-for="(t, i) in info.pose.ticks" :key="i"
                >{{ i === 5 ? '夹爪' : 'J' + (i + 1) }} {{ axisValue(i, info.pose.ticks, calibration).toFixed(1)
                }}{{ i === 5 ? '%' : '°' }} · {{ t }}</small
              >
            </div>
            <small
              >RPY
              {{
                [info.pose.tcp.roll_deg, info.pose.tcp.pitch_deg, info.pose.tcp.yaw_deg]
                  .map((x) => x.toFixed(1) + '°')
                  .join(' / ')
              }}
              · {{ info.pose.calibration.slice(0, 8) }}</small
            >
          </details>
          <button :disabled="!idle || !!pending || working" @click="save"><Crosshair />保存当前姿态为拍照位</button>
          <button class="path" :disabled="!idle || !info?.available || !!pending || working" @click="calculate('photo')">
            <Route />计算拍照轨迹
          </button>
          <h3>从臂返程<small>MuJoCo · 保持夹爪开度</small></h3>
          <div class="return-actions">
            <button class="path" :disabled="!canReturn" @click="calculate('home')"><Home />回待命位</button>
            <button class="path" :disabled="!canReturn" @click="calculate('high_home')"><Route />高位待命</button>
          </div>
          <small>高位待命最多抬高 J3 160 ticks。路径规划好即可确认返程。</small>
          <small v-if="info && !info.available && !returning" class="warn">请补装引擎 · python nexarm.py --setup-planner</small>
          <template v-else-if="plan">
            <strong>{{ plan.state === 'planning' ? '正在规划' : '目标' }} · {{ destination }}</strong>
            <small v-if="plan.pick_exit" class="warn">先垂直抬升，再返回{{ destination }}。</small>
            <small v-else-if="plan.return_scene">{{ plan.return_scene }} · 保持夹爪开度</small>
            <small v-if="plan.elbow_departure" class="warn">先单独抬肘，再返回{{ destination }}。</small>
            <small v-if="plan.warnings?.length" class="warn">{{ plan.warnings.join(' · ') }}</small>
            <small v-if="returning">J1–J6 · {{ plan.target_ticks.join(' / ') }}</small>
            <div class="stats" v-if="plan.trajectory">
              {{ plan.kind === 'direct' ? '直达' : '绕行' }} · {{ plan.length_mm }} mm ·
              {{ plan.duration_s?.toFixed(2) }} s<br />{{ plan.elbow_departure || plan.pick_exit ? '脱离后净距' : '净距' }}
              {{ plan.min_clearance_mm != null ? `≥ ${plan.min_clearance_mm} mm` : '未计算' }} · 规划
              {{ plan.planning_ms }} ms
            </div>
            <small v-if="plan.state === 'executing'" class="warn"
              >实机移动中 · {{ Math.round(telemetry.motion_progress * 100) }}%</small
            >
            <small v-else-if="plan.message" :class="plan.state === 'completed' ? 'ok' : 'warn'">{{
              plan.message
            }}</small>
            <small v-else-if="plan.reasons.length" class="warn"
              >仅预演{{ plan.example_start ? ' · 示例起姿' : '' }} · {{ plan.reasons.join(' · ') }}</small
            >
            <small v-else-if="returning && plan.state === 'ready'" class="ok">{{
              executable ? '路径已规划，可执行返程' : '请确认从臂已就绪'
            }}</small>
            <small v-else-if="plan.state === 'ready'" class="ok">{{
              executable ? '预演完成，等待确认' : '请完整查看预演并确认从臂就绪'
            }}</small>
          </template>
          <small v-else-if="!idle || !info?.pose" class="warn"
            >{{ !idle ? '从臂未就绪 · ' : '' }}{{ !info?.pose ? '未示教 · ' : '' }}拍照轨迹仅可预演</small
          >
          <button v-if="working" class="stop" @click="cancel" :disabled="!!motionPending">
            <Square />{{ plan?.state === 'executing' ? '停止运动' : '取消规划' }}
          </button>
          <button v-else-if="plan?.state === 'ready'" :disabled="!executable" @click="execute" class="move">
            <MoveRight />{{ returning ? '执行返程 · ' + destination : '移动到拍照位' }}
          </button>
        </section>
        <section>
          <h3>
            拍照来源<select v-model="source" :disabled="!!pending">
              <option v-for="(label, id) in CAMERA_LABELS" :key="id" :value="id">{{ label }}</option>
            </select>
          </h3>
          <button class="capture" :disabled="!!pending || !!locked || working" @click="classify">
            <Camera />{{ visionPending === 'capture' ? '判类中…' : '单次拍照判类' }}
          </button>
          <small>独立抓拍，不触发抓放或计入分拣统计</small>
        </section>
      </template>
      <p role="alert" v-if="danger" class="err">{{ danger }}</p>
      <p role="alert" v-if="visionError" class="err">{{ visionError }}</p>
      <p v-if="message" class="ok">{{ message }}</p>
    </div>
  </Teleport>
</template>
<style scoped>
.vision-stage,
.vision-stage:not(.split) .tile,
.arm-cell {
  position: absolute;
  inset: 0;
}
.split {
  display: grid;
  grid-template: repeat(2, minmax(0, 1fr)) / repeat(2, minmax(0, 1fr));
  gap: 1px;
  background: var(--line);
}
.tile {
  display: flex;
  flex-direction: column;
  position: relative;
  min-width: 0;
  min-height: 0;
  overflow: hidden;
  background: #12161b;
}
.split .arm-cell,
.feed {
  position: relative;
  min-height: 0;
  flex: 1;
}
.focused .tile:not(.chosen) {
  display: none;
}
.chosen {
  grid-area: 1/1/3/3;
}
.tile-head,
.pair,
.coordinates,
.summary,
.vision-tools h3 {
  display: flex;
  align-items: center;
  gap: 8px;
}
.tile-head {
  background: #1b2027;
  border-bottom: 1px solid #2a3038;
  padding: 0 9px 0 15px;
  height: 38px;
  flex: none;
  font-weight: 600;
}
.tile-head em {
  font: 12px monospace;
  color: #87b4ff;
}
.tile-head small {
  font-weight: 400;
}
.push {
  margin-left: auto;
}
.tile-head button {
  padding: 0 6px;
  min-height: 26px;
  font-size: 12px;
}
.tag {
  color: #9abfff;
  background: #273c58;
  border-radius: 4px;
  padding: 2px 6px;
}
.feed {
  background: #101317;
}
.feed .usb-feed {
  position: absolute;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.feed > small {
  position: absolute;
  bottom: 8px;
  left: 12px;
  background: #12161cba;
  padding: 3px 5px;
}
.empty {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
  height: 100%;
  color: #8895a6;
  font-size: 13px;
}
.empty svg.lucide {
  width: 33px;
  height: 33px;
  stroke-width: 1.35;
  color: #667586;
}
.feed .empty:before,
.feed .empty:after {
  position: absolute;
  content: '';
  inset: 16% 22%;
  pointer-events: none;
  background:
    linear-gradient(#354252, #354252) left top/18px 1px no-repeat,
    linear-gradient(#354252, #354252) left top/1px 18px no-repeat,
    linear-gradient(#354252, #354252) right top/18px 1px no-repeat,
    linear-gradient(#354252, #354252) right top/1px 18px no-repeat;
}
.feed .empty:after {
  transform: rotate(180deg);
}
.result {
  display: flex;
  flex-direction: column;
  justify-content: space-evenly;
  gap: 4px;
  overflow: auto;
  min-height: 0;
  flex: 1;
  padding: 8px 18px;
  max-width: 800px;
  width: 100%;
  margin: auto;
}
.summary {
  gap: 14px;
}
.summary img {
  height: clamp(62px, 9vh, 125px);
  aspect-ratio: 4/3;
  object-fit: contain;
  background: black;
  border-radius: 5px;
}
.summary b,
.summary strong {
  display: block;
  font-size: 16px;
}
.summary strong {
  font-size: 20px;
  color: #83b3ff;
  font-family: monospace;
}
.bin {
  margin-left: auto;
  text-align: right;
}
.bin b {
  font: 24px monospace;
}
.ranks > div {
  display: grid;
  grid-template-columns: 22% 1fr 16%;
  align-items: center;
  gap: 8px;
  line-height: 1.5;
  font-size: 12px;
}
.ranks span:last-child {
  text-align: right;
  font-family: monospace;
}
.ranks i {
  height: 5px;
  border-radius: 5px;
  display: block;
  background: #28313d;
}
.ranks i i {
  background: #588ce2;
}
.chosen .ranks > div {
  font-size: 16px;
  line-height: 2.2;
}
.chosen .summary img {
  height: clamp(120px, 24vh, 320px);
}
.vision-tools section {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 13px 0;
  border-bottom: 1px solid var(--line);
}
.vision-tools h3 {
  justify-content: space-between;
  font-size: 14px;
  font-weight: 600;
}
.vision-tools h3 small {
  font-weight: 400;
}
.vision-tools button,
.vision-tools select,
.vision-tools input {
  background: #2b323d;
  min-height: 32px;
  border-radius: 5px;
  padding: 0 9px;
}
.vision-tools button:hover:enabled {
  filter: brightness(1.18);
}
.vision-tools button.path {
  background: #233955;
  color: #9fc4ff;
}
.return-actions {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.return-actions button:last-child {
  background: #19413f;
  color: #9ce9d6;
}
.vision-tools button.move:enabled {
  background: #594020;
  color: #ffc568;
}
.vision-tools button.capture {
  background: #3679e5;
  color: white;
  font-weight: 600;
  min-height: 36px;
}
.vision-tools button.stop {
  background: #9d3838;
  color: white;
}
.vision-tools input {
  min-width: 0;
  flex: 1;
  background: #11161c;
  width: 100%;
}
.coordinates {
  justify-content: space-between;
  color: #91a3b9;
  font: 13px monospace;
}
.coordinates b {
  font-size: 16px;
  color: #e2e8f0;
}
.vision-tools summary {
  cursor: pointer;
  font-size: 13px;
  color: #b1c4df;
}
.vision-tools summary svg {
  display: inline;
}
.vision-tools > details {
  padding: 14px 0;
  border-bottom: 1px solid var(--line);
}
.vision-tools p {
  padding: 6px 0;
  overflow-wrap: anywhere;
}
.fields {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 7px;
  font-size: 12px;
  color: #a8b6c7;
}
.stats {
  color: #9cded6;
  font-variant-numeric: tabular-nums;
}
.vision-tools [role='alert'] {
  position: sticky;
  bottom: 0;
  background: #342429;
  padding: 8px;
}
@media (max-height: 820px) {
  .vision-tools section {
    gap: 6px;
    padding: 10px 0;
  }
  .tile-head {
    height: 33px;
  }
  .result {
    justify-content: flex-start;
    gap: 6px;
  }
  .split:not(.focused) .ranks > div {
    line-height: 1.37;
  }
}
</style>
