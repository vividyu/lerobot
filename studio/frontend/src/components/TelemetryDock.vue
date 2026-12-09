<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  Camera,
  CameraOff,
  Compass,
  Eye,
  RotateCcw,
  Save,
  Send,
  Sliders,
  Zap,
} from 'lucide-vue-next'
import {
  cloneCalibration,
  DEFAULT_CALIBRATION,
  JOINT_META,
  type TelemetrySnapshot,
  type UrdfCalibration,
} from '../types/studio'

const props = defineProps<{
  telemetry: TelemetrySnapshot
  calibration: UrdfCalibration
  ghostTicks: number[]
  ghostMode: 'preview' | 'live'
  ghostDirty: boolean
}>()

const emit = defineEmits<{
  (e: 'update:ghostTicks', ticks: number[]): void
  (e: 'update:ghostMode', mode: 'preview' | 'live'): void
  (e: 'sync-ghost-to-real'): void
  (e: 'apply-ghost-to-robot'): void
  (e: 'live-jog', ticks: number[]): void
  (e: 'save-calibration', cal: UrdfCalibration): void
  (e: 'preview-calibration', cal: UrdfCalibration): void
}>()

const activeSection = ref<'joints' | 'cameras' | 'calibration'>('joints')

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

const canControlRobot = computed(
  () => props.telemetry.follower_connected && !props.telemetry.estop,
)

let liveThrottleTimer: number | null = null

function updateAxisTick(idx: number, rawVal: number) {
  const limits = props.telemetry.joint_limits[idx] ?? [0, 4095]
  const clamped = Math.max(limits[0], Math.min(limits[1], Math.round(rawVal)))
  const next = [...props.ghostTicks]
  next[idx] = clamped
  emit('update:ghostTicks', next)

  if (props.ghostMode === 'live' && canControlRobot.value) {
    if (liveThrottleTimer !== null) return
    liveThrottleTimer = window.setTimeout(() => {
      liveThrottleTimer = null
      emit('live-jog', [...props.ghostTicks])
    }, 55)
  }
}

function nudgeAxis(idx: number, delta: number) {
  updateAxisTick(idx, (props.ghostTicks[idx] ?? 2048) + delta)
}

function ticksToDeg(idx: number, tick: number): string {
  const zero = props.calibration.zero_ticks[idx] ?? 2048
  const sign = props.calibration.sign[idx] ?? 1
  const off = props.calibration.offset_deg[idx] ?? 0
  const deg = sign * ((tick - zero) * 360) / 4096 + off
  return `${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°`
}

function statusPillClass(status: string | undefined) {
  if (status === 'limit') return 'bg-rose-500/25 text-rose-300 border-rose-500/60'
  if (status === 'warn') return 'bg-amber-500/20 text-amber-300 border-amber-500/50'
  return 'bg-slate-800 text-slate-400 border-slate-700'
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
  <aside class="panel-card w-[330px] shrink-0 flex flex-col overflow-hidden">
    <!-- Top Section Switcher -->
    <div class="grid grid-cols-3 border-b border-studio-border bg-[#0e1624] p-1 gap-1 shrink-0">
      <button
        class="btn-industrial py-1.5"
        :class="activeSection === 'joints' ? 'bg-sky-600/25 text-sky-300 border border-sky-500/40' : 'text-slate-400 hover:text-slate-200'"
        @click="activeSection = 'joints'"
      >
        <Sliders class="w-3.5 h-3.5" /> 6轴点动
      </button>
      <button
        class="btn-industrial py-1.5"
        :class="activeSection === 'cameras' ? 'bg-sky-600/25 text-sky-300 border border-sky-500/40' : 'text-slate-400 hover:text-slate-200'"
        @click="activeSection = 'cameras'"
      >
        <Camera class="w-3.5 h-3.5" /> 双摄画面
      </button>
      <button
        class="btn-industrial py-1.5"
        :class="activeSection === 'calibration' ? 'bg-sky-600/25 text-sky-300 border border-sky-500/40' : 'text-slate-400 hover:text-slate-200'"
        @click="activeSection = 'calibration'"
      >
        <Compass class="w-3.5 h-3.5" /> 孪生校准
      </button>
    </div>

    <div class="flex-1 overflow-y-auto p-3 space-y-3">
      <!-- ==================== SECTION 1: 6-AXIS JOG & LIVE TELEMETRY ==================== -->
      <template v-if="activeSection === 'joints'">
        <!-- Ghost Preview vs Live Control Toggle -->
        <div class="rounded-md bg-[#0e1624] border border-studio-border p-2 space-y-2">
          <div class="grid grid-cols-2 gap-1.5">
            <button
              class="btn-industrial py-1.5"
              :class="ghostMode === 'preview' ? 'bg-sky-600 text-white font-semibold shadow-sm' : 'bg-slate-800 text-slate-400 hover:text-slate-200'"
              @click="emit('update:ghostMode', 'preview')"
            >
              <Eye class="w-3.5 h-3.5" /> 3D 虚影预演
            </button>
            <button
              class="btn-industrial py-1.5"
              :class="ghostMode === 'live' ? 'bg-amber-600 text-white font-semibold shadow-sm' : 'bg-slate-800 text-slate-400 hover:text-slate-200'"
              @click="emit('update:ghostMode', 'live')"
            >
              <Zap class="w-3.5 h-3.5" /> 实时联动真机
            </button>
          </div>
          <div class="text-[11px] text-slate-400 leading-snug">
            <span v-if="ghostMode === 'preview'">拖动滑块仅移动蓝色 3D 虚影，确认无碰撞后点击下方按钮平滑执行。</span>
            <span v-else class="text-amber-300/90">⚠ 滑块改动将按软限位实时下发至实体从臂 (COM4)。</span>
          </div>
        </div>

        <!-- 6-Axis Precision Rows -->
        <div class="space-y-2">
          <div
            v-for="(j, idx) in JOINT_META"
            :key="j.id"
            class="rounded-md bg-[#0e1624] border border-studio-border/80 px-2.5 py-2 space-y-1.5"
          >
            <div class="flex items-center justify-between text-xs">
              <div class="flex items-center gap-1.5">
                <span class="w-2 h-2 rounded-full" :style="{ backgroundColor: j.color }" />
                <span class="font-semibold text-slate-200">{{ j.short }}</span>
                <span
                  class="px-1.5 py-0.2 rounded border text-[10px] font-mono"
                  :class="statusPillClass(telemetry.limit_status[idx])"
                >
                  {{ telemetry.limit_status[idx] === 'limit' ? 'LIMIT' : telemetry.limit_status[idx] === 'warn' ? 'NEAR' : 'OK' }}
                </span>
              </div>
              <div class="font-mono text-[11px] flex items-center gap-2">
                <span class="text-emerald-400" title="实机当前 Ticks">{{ telemetry.follower_ticks[idx] ?? 0 }}</span>
                <span class="text-slate-500">{{ idx < 5 ? ticksToDeg(idx, telemetry.follower_ticks[idx] ?? 2048) : `${telemetry.urdf_joints.gripper_open_pct ?? 0}%` }}</span>
              </div>
            </div>

            <!-- Slider + fine nudge buttons -->
            <div class="flex items-center gap-1.5">
              <button
                class="w-6 h-6 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono shrink-0"
                @click="nudgeAxis(idx, -40)"
              >
                -
              </button>
              <input
                type="range"
                class="studio-slider flex-1"
                :min="telemetry.joint_limits[idx]?.[0] ?? 0"
                :max="telemetry.joint_limits[idx]?.[1] ?? 4095"
                :value="ghostTicks[idx] ?? telemetry.follower_ticks[idx] ?? 2048"
                @input="updateAxisTick(idx, Number(($event.target as HTMLInputElement).value))"
              />
              <button
                class="w-6 h-6 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-mono shrink-0"
                @click="nudgeAxis(idx, 40)"
              >
                +
              </button>
            </div>

            <div class="flex items-center justify-between text-[10px] font-mono text-slate-500">
              <span>限位 {{ telemetry.joint_limits[idx]?.[0] ?? 0 }} ~ {{ telemetry.joint_limits[idx]?.[1] ?? 4095 }}</span>
              <span v-if="ghostDirty" class="text-sky-400">
                目标虚影: {{ ghostTicks[idx] }}
              </span>
            </div>
          </div>
        </div>

        <!-- Apply / Reset Ghost Controls -->
        <div class="grid grid-cols-2 gap-2 pt-1">
          <button
            class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 py-2"
            @click="emit('sync-ghost-to-real')"
          >
            <RotateCcw class="w-3.5 h-3.5" /> 对齐真机
          </button>
          <button
            class="btn-industrial bg-emerald-600 hover:bg-emerald-500 text-white font-semibold py-2"
            :disabled="!canControlRobot || !ghostDirty"
            @click="emit('apply-ghost-to-robot')"
          >
            <Send class="w-3.5 h-3.5" /> 下发虚影姿态
          </button>
        </div>
      </template>

      <!-- ==================== SECTION 2: ON-DEMAND DUAL CAMERAS ==================== -->
      <template v-else-if="activeSection === 'cameras'">
        <div class="text-[11px] text-slate-400 bg-[#0e1624] border border-studio-border rounded p-2">
          摄像头流采用按需拉流机制：关闭开关后后端立即释放 USB 摄像头句柄，不与 LeRobot 采集/推理解码冲突。
        </div>

        <!-- Wrist Camera -->
        <div class="rounded-md bg-[#0e1624] border border-studio-border overflow-hidden">
          <div class="px-2.5 py-2 flex items-center justify-between border-b border-studio-border/70">
            <span class="text-xs font-semibold text-sky-300">夹爪微距视角 (wrist)</span>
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
            <span class="text-xs font-semibold text-emerald-300">全局工位视角 (front)</span>
            <button
              class="btn-industrial px-2 py-1"
              :class="showFrontCam ? 'bg-rose-600/80 text-white' : 'bg-emerald-600/25 text-emerald-200 border border-emerald-500/40'"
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
      </template>

      <!-- ==================== SECTION 3: URDF ZERO CALIBRATION ==================== -->
      <template v-else>
        <div class="text-[11px] text-slate-400 bg-[#0e1624] border border-studio-border rounded p-2 leading-relaxed">
          若 3D 模型某轴旋转方向与真机相反，或零位有偏差，可在此一键翻转 <code class="text-sky-300">Sign (±1)</code> 或微调偏置角，保存后永久生效。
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
                :class="calDraft.sign[idx] > 0 ? 'bg-emerald-600/25 text-emerald-300 border border-emerald-500/40' : 'bg-amber-600/25 text-amber-300 border border-amber-500/40'"
                @click="flipSign(idx)"
              >
                方向: {{ calDraft.sign[idx] > 0 ? '+1 正向' : '-1 反向' }}
              </button>
            </div>
            <div class="grid grid-cols-2 gap-2 text-[11px]">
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

          <div class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2 grid grid-cols-2 gap-2 text-[11px]">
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
      </template>
    </div>
  </aside>
</template>
