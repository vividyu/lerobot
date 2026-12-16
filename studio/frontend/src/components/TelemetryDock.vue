<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'
import { Camera, CameraOff, Eye, RotateCcw, Save, Send, Minus, Plus, Zap } from 'lucide-vue-next'
import {
  axisTicks,
  axisValue,
  type Workspace,
  cloneCalibration,
  DEFAULT_CALIBRATION,
  JOINT_META,
  type TelemetrySnapshot,
  type UrdfCalibration,
} from '../types/studio'

const props = defineProps<{
  workspace: Workspace
  visible: boolean
  selected: number
  fresh: boolean
  canJog: boolean
  telemetry: TelemetrySnapshot
  calibration: UrdfCalibration
  ghostTicks: number[]
  ghostMode: 'preview' | 'live'
  ghostDirty: boolean
}>()

const emit = defineEmits<{
  (e: 'select', idx: number): void
  (e: 'update:ghostTicks', ticks: number[]): void
  (e: 'update:ghostMode', mode: 'preview' | 'live'): void
  (e: 'sync-ghost-to-real'): void
  (e: 'apply-ghost-to-robot'): void
  (e: 'live-jog', ticks: number[]): void
  (e: 'save-calibration', cal: UrdfCalibration): void
  (e: 'preview-calibration', cal: UrdfCalibration): void
}>()

const raw = ref(false)

// On-demand MJPEG camera toggles (off by default to keep USB bandwidth & handles free)
const showWristCam = ref(false)
const showFrontCam = ref(false)
const camCacheBust = ref(Date.now())

// Local calibration editor draft (avoid structuredClone on Vue reactive Proxy!)
const calDraft = ref<UrdfCalibration>(cloneCalibration(props.calibration))
watch(
  () => props.calibration,
  (v) => {
    calDraft.value = cloneCalibration(v)
  },
  { deep: true },
)

let timer: number | undefined
function syncPose() {
  cancelJog()
  emit('sync-ghost-to-real')
}

function cancelJog() {
  clearTimeout(timer)
  timer = undefined
}
watch([() => props.ghostMode, () => props.canJog], cancelJog)
onBeforeUnmount(cancelJog)

function updateAxisTick(idx: number, rawVal: number) {
  if (!Number.isFinite(rawVal) || (props.ghostMode === 'live' && !props.canJog)) return
  const [min, max] = props.telemetry.joint_limits[idx]
  const ticks = [...props.ghostTicks]
  ticks[idx] = Math.max(min, Math.min(max, Math.round(rawVal)))
  emit('select', idx)
  if (ticks[idx] === props.ghostTicks[idx]) return
  emit('update:ghostTicks', ticks)
  if (props.ghostMode !== 'live' || timer !== undefined) return
  timer = window.setTimeout(() => {
    timer = undefined
    if (props.canJog && props.ghostMode === 'live') emit('live-jog', [...props.ghostTicks])
  }, 55)
}

function setValue(idx: number, val: number) {
  updateAxisTick(idx, axisTicks(idx, idx === 5 ? Math.max(0, Math.min(100, val)) : val, props.calibration))
}
function target(idx: number) {
  return axisValue(idx, props.ghostTicks, props.calibration)
}
function commit(idx: number, event: Event) {
  const input = event.target as HTMLInputElement
  setValue(idx, input.valueAsNumber)
  input.value = target(idx).toFixed(1)
}
function reverse(idx: number) {
  return idx === 5
    ? props.calibration.gripper_open_ticks < props.calibration.gripper_closed_ticks
    : props.calibration.sign[idx] < 0
}
function fill(idx: number) {
  const [min, max] = props.telemetry.joint_limits[idx]
  const t = (props.ghostTicks[idx] - min) / Math.max(1, max - min)
  return Math.max(0, Math.min(1, reverse(idx) ? 1 - t : t)) * 100 + '%'
}

function toggleCam(which: 'wrist' | 'front') {
  camCacheBust.value = Date.now()
  if (which === 'wrist') showWristCam.value = !showWristCam.value
  else showFrontCam.value = !showFrontCam.value
}

function flipSign(idx: number) {
  calDraft.value.sign[idx] = calDraft.value.sign[idx] >= 0 ? -1 : 1
  emit('preview-calibration', cloneCalibration(calDraft.value))
}

function resetCalibrationDefault() {
  calDraft.value = cloneCalibration(DEFAULT_CALIBRATION)
  emit('preview-calibration', cloneCalibration(calDraft.value))
}

function saveCalDraft() {
  emit('save-calibration', cloneCalibration(calDraft.value))
}
</script>

<template>
  <div v-if="workspace === 'control'" class="joint-editor" :class="{ live: ghostMode === 'live' }">
    <div class="segmented">
      <button :class="{ active: ghostMode === 'preview' }" @click="emit('update:ghostMode', 'preview')">
        <Eye />3D 预演
      </button>
      <button :disabled="!canJog" :class="{ active: ghostMode === 'live' }" @click="emit('update:ghostMode', 'live')">
        <Zap />实机联动
      </button>
    </div>
    <div class="mode-info">
      <span v-if="ghostMode === 'live'" class="warn">实时下发至 {{ telemetry.follower_port }}</span>
      <span v-else>仅调整虚影，实机不动</span>
      <button :class="{ active: raw }" @click="raw = !raw" :aria-pressed="raw">Ticks</button>
    </div>
    <div class="axis-list">
      <div
        v-for="(joint, idx) in JOINT_META"
        :key="joint.id"
        class="axis"
        :class="{ selected: selected === idx }"
        @click="emit('select', idx)"
      >
        <div class="axis-top">
          <b>J{{ joint.id }}</b
          ><strong>{{ joint.label }}</strong>
          <span v-if="fresh && telemetry.limit_status[idx] !== 'ok'" class="warn">限位</span>
          <small v-else
            >实测
            {{
              fresh ? axisValue(idx, telemetry.follower_ticks, calibration).toFixed(1) + (idx === 5 ? '%' : '°') : '—'
            }}</small
          >
          <label title="目标值，按回车键确认">
            <input
              type="number"
              step="0.1"
              :aria-label="joint.label + '目标'"
              :value="target(idx).toFixed(1)"
              @focus="emit('select', idx)"
              @keydown.enter.prevent="commit(idx, $event)"
              @change="ghostMode === 'preview' && commit(idx, $event)"
              @blur="($event.target as HTMLInputElement).value = target(idx).toFixed(1)"
            />
            {{ idx === 5 ? '%' : '°' }}
          </label>
        </div>
        <div class="axis-slider">
          <button :aria-label="joint.label + '减少'" @click="setValue(idx, target(idx) - 1)"><Minus /></button>
          <input
            class="studio-slider"
            type="range"
            :aria-label="joint.label"
            :dir="reverse(idx) ? 'rtl' : 'ltr'"
            :min="telemetry.joint_limits[idx][0]"
            :max="telemetry.joint_limits[idx][1]"
            :value="ghostTicks[idx]"
            :style="{ '--fill': fill(idx) }"
            @input="updateAxisTick(idx, ($event.target as HTMLInputElement).valueAsNumber)"
          />
          <button :aria-label="joint.label + '增加'" @click="setValue(idx, target(idx) + 1)"><Plus /></button>
        </div>
        <div v-if="raw" class="raw">
          实测 {{ fresh ? telemetry.follower_ticks[idx] : '—' }} · 目标 {{ ghostTicks[idx] }} · 范围
          {{ telemetry.joint_limits[idx].join(' – ') }}
        </div>
      </div>
    </div>
    <div class="jog-actions">
      <button
        :disabled="!fresh"
        @click="syncPose"
      >
        <RotateCcw />读取实机姿态
      </button>
      <button
        class="primary"
        :disabled="!canJog || !ghostDirty || ghostMode !== 'preview'"
        @click="emit('apply-ghost-to-robot')"
      >
        <Send />执行预演姿态
      </button>
    </div>
  </div>
  <div v-if="workspace === 'cameras' && visible" class="tool-forms space-y-3">
    <div class="text-xs text-slate-400 bg-[#0e1624] border border-studio-border rounded p-2">
      摄像头流采用按需拉流机制：关闭开关后后端立即释放 USB 摄像头句柄，不与 LeRobot 采集/推理解码冲突。
    </div>

    <!-- Wrist Camera -->
    <div class="rounded-md bg-[#0e1624] border border-studio-border overflow-hidden">
      <div class="px-2.5 py-2 flex items-center justify-between border-b border-studio-border/70">
        <span class="text-xs font-semibold text-sky-300">腕部相机</span>
        <button
          class="btn-industrial px-2 py-1"
          :class="showWristCam ? 'bg-rose-600/80 text-white' : 'bg-sky-600/25 text-sky-200 border border-sky-500/40'"
          @click="toggleCam('wrist')"
        >
          <CameraOff v-if="showWristCam" class="w-3.5 h-3.5" />
          <Camera v-else class="w-3.5 h-3.5" />
          {{ showWristCam ? '关闭释放' : '开启画面' }}
        </button>
      </div>
      <div class="aspect-[4/3] bg-slate-950 flex items-center justify-center relative">
        <img
          v-if="showWristCam"
          :src="`/api/cameras/wrist/stream?t=${camCacheBust}`"
          alt="Wrist camera stream"
          class="w-full h-full object-contain"
        />
        <span v-else class="text-xs text-slate-500">未开启（句柄已释放）</span>
      </div>
    </div>

    <!-- Front Camera -->
    <div class="rounded-md bg-[#0e1624] border border-studio-border overflow-hidden">
      <div class="px-2.5 py-2 flex items-center justify-between border-b border-studio-border/70">
        <span class="text-xs font-semibold text-emerald-300">前置相机</span>
        <button
          class="btn-industrial px-2 py-1"
          :class="
            showFrontCam
              ? 'bg-rose-600/80 text-white'
              : 'bg-emerald-600/25 text-emerald-200 border border-emerald-500/40'
          "
          @click="toggleCam('front')"
        >
          <CameraOff v-if="showFrontCam" class="w-3.5 h-3.5" />
          <Camera v-else class="w-3.5 h-3.5" />
          {{ showFrontCam ? '关闭释放' : '开启画面' }}
        </button>
      </div>
      <div class="aspect-[4/3] bg-slate-950 flex items-center justify-center relative">
        <img
          v-if="showFrontCam"
          :src="`/api/cameras/front/stream?t=${camCacheBust}`"
          alt="Front camera stream"
          class="w-full h-full object-contain"
        />
        <span v-else class="text-xs text-slate-500">未开启（句柄已释放）</span>
      </div>
    </div>
  </div>
  <div v-if="workspace === 'calibration'" class="tool-forms">
    <section>
      <h3>URDF 零位校准</h3>
      <div class="text-xs text-slate-400 bg-[#0e1624] border border-studio-border rounded p-2 leading-relaxed">
        若 3D 模型某轴旋转方向与真机相反，或零位有偏差，可在此一键翻转
        <code class="text-sky-300">Sign (±1)</code> 或微调偏置角，保存后永久生效。
      </div>

      <div class="space-y-2">
        <div
          v-for="(j, idx) in JOINT_META.slice(0, 5)"
          :key="j.id"
          class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2 space-y-1.5 text-xs"
        >
          <div class="flex items-center justify-between">
            <span class="font-semibold text-slate-200">{{ j.short }}</span>
            <button
              class="btn-industrial px-2 py-0.5 font-mono"
              :class="
                calDraft.sign[idx] > 0
                  ? 'bg-emerald-600/25 text-emerald-300 border border-emerald-500/40'
                  : 'bg-amber-600/25 text-amber-300 border border-amber-500/40'
              "
              @click="flipSign(idx)"
            >
              方向: {{ calDraft.sign[idx] > 0 ? '+1 正向' : '-1 反向' }}
            </button>
          </div>
          <div class="grid grid-cols-2 gap-2 text-xs">
            <label class="space-y-0.5">
              <span class="text-slate-400">零位 Ticks</span>
              <input
                v-model.number="calDraft.zero_ticks[idx]"
                type="number"
                class="w-full bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 font-mono text-slate-200"
              />
            </label>
            <label class="space-y-0.5">
              <span class="text-slate-400">微调偏置 (°)</span>
              <input
                v-model.number="calDraft.offset_deg[idx]"
                type="number"
                step="1"
                class="w-full bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 font-mono text-slate-200"
              />
            </label>
          </div>
        </div>

        <div class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2 grid grid-cols-2 gap-2 text-xs">
          <label class="space-y-0.5">
            <span class="text-slate-400">夹爪全开 Ticks</span>
            <input
              v-model.number="calDraft.gripper_open_ticks"
              type="number"
              class="w-full bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-0.5">
            <span class="text-slate-400">夹爪全闭 Ticks</span>
            <input
              v-model.number="calDraft.gripper_closed_ticks"
              type="number"
              class="w-full bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 font-mono text-slate-200"
            />
          </label>
        </div>
      </div>

      <div class="grid grid-cols-2 gap-2 pt-1">
        <button
          class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 py-2"
          @click="resetCalibrationDefault"
        >
          <RotateCcw class="w-3.5 h-3.5" /> 恢复默认
        </button>
        <button
          class="btn-industrial bg-sky-600 hover:bg-sky-500 text-white font-semibold py-2"
          @click="saveCalDraft"
        >
          <Save class="w-3.5 h-3.5" /> 保存校准
        </button>
      </div>
    </section>
  </div>
</template>
