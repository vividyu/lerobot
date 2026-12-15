<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import {
  AlertOctagon,
  Cpu,
  Laptop,
  Radio,
  RotateCw,
  Wifi,
  WifiOff,
} from 'lucide-vue-next'
import DigitalTwinViewport from './components/DigitalTwinViewport.vue'
import ControlSidebar from './components/ControlSidebar.vue'
import TelemetryDock from './components/TelemetryDock.vue'
import BottomAnalyticsDrawer from './components/BottomAnalyticsDrawer.vue'
import { studioApi, useLogSocket, useTelemetrySocket } from './services/studioApi'
import {
  cloneCalibration,
  DEFAULT_CALIBRATION,
  DEFAULT_LIGHTBOX_CONFIG,
  ticksToUrdfJoints,
  type HardwareYamlConfig,
  type JobStatus,
  type LightboxConfig,
  type LogEntry,
  type TelemetrySnapshot,
  type TrajectoryDetail,
  type TrajectorySummary,
  type UrdfCalibration,
} from './types/studio'

const sidebarRef = ref<InstanceType<typeof ControlSidebar> | null>(null)

const telemetry = ref<TelemetrySnapshot>({
  ts: 0,
  state: 'DISCONNECTED',
  sync_mode: 'pc',
  estop: false,
  torque_enabled: true,
  follower_connected: false,
  leader_connected: false,
  follower_port: 'COM4',
  leader_port: 'COM6',
  poll_hz: 0,
  latency_ms: 0,
  follower_ticks: [1024, 3120, 1024, 2048, 2048, 2600],
  leader_ticks: null,
  leader_mapped: null,
  urdf_joints: {},
  tcp: { x_mm: 0, y_mm: 0, z_mm: 0, roll_deg: 0, pitch_deg: 0, yaw_deg: 0 },
  limit_status: ['ok', 'ok', 'ok', 'ok', 'ok', 'ok'],
  joint_limits: [
    [0, 4095],
    [0, 4095],
    [0, 4095],
    [0, 4095],
    [0, 4095],
    [1195, 2833],
  ],
  motion_label: '',
  motion_progress: 0,
  record_frames: 0,
  record_fps: 0,
  error: '',
})

const calibration = ref<UrdfCalibration>(cloneCalibration(DEFAULT_CALIBRATION))
const lightboxConfig = ref<LightboxConfig>({
  ...DEFAULT_LIGHTBOX_CONFIG,
  ap_ratio_ci: [...DEFAULT_LIGHTBOX_CONFIG.ap_ratio_ci],
  g_over_l_ratio_ci: [...DEFAULT_LIGHTBOX_CONFIG.g_over_l_ratio_ci],
})
const trajectories = ref<TrajectorySummary[]>([])
const previewTrajectory = ref<TrajectoryDetail | null>(null)
const yamlConfig = ref<HardwareYamlConfig>({
  follower_port: 'COM4',
  leader_port: 'COM6',
  front_cam: '0',
  wrist_cam: '1',
  fps: 30,
})
const id2MaxLimit = ref(4095)
const openGripperVal = ref(1550)
const datasets = ref<{ repo_id: string; root: string }[]>([])
const policies = ref<{ label: string; path: string }[]>([])
const jobStatus = ref<JobStatus>({ running: false, kind: '', pid: null })
const logs = ref<LogEntry[]>([])

// Ghost preview jog state
const ghostMode = ref<'preview' | 'live'>('preview')
const ghostTicks = ref<number[]>([1024, 3120, 1024, 2048, 2048, 2600])
const ghostDirty = ref(false)
const busy = ref(false)

// Floating Toast Feedback
const toast = ref<{ text: string; kind: 'ok' | 'warn' | 'err' } | null>(null)
let toastTimer: number | null = null

function notify(text: string, kind: 'ok' | 'warn' | 'err' = 'ok') {
  toast.value = { text, kind }
  if (toastTimer !== null) window.clearTimeout(toastTimer)
  toastTimer = window.setTimeout(() => {
    toast.value = null
  }, 3600)
}

const ghostUrdfJoints = computed(() => {
  if (!ghostDirty.value) return null
  return ticksToUrdfJoints(ghostTicks.value, calibration.value)
})

// Live WebSocket Streams
const { wsConnected } = useTelemetrySocket((snap) => {
  telemetry.value = snap
  if (snap.job) jobStatus.value = snap.job
  if (!ghostDirty.value && snap.follower_ticks?.length === 6) {
    ghostTicks.value = [...snap.follower_ticks]
  }
})

useLogSocket((entry) => {
  logs.value.push(entry)
  if (logs.value.length > 400) logs.value.shift()
})

async function runAction(fn: () => Promise<unknown>, okMsg?: string) {
  busy.value = true
  try {
    await fn()
    if (okMsg) notify(okMsg, 'ok')
  } catch (err) {
    notify(err instanceof Error ? err.message : String(err), 'err')
  } finally {
    busy.value = false
  }
}

async function refreshInitialState() {
  try {
    const [h, trajRes] = await Promise.all([studioApi.health(), studioApi.listTrajectories()])
    telemetry.value = h.telemetry
    jobStatus.value = h.job
    yamlConfig.value = h.yaml
    calibration.value = h.calibration
    if (h.lightbox) {
      lightboxConfig.value = {
        ...DEFAULT_LIGHTBOX_CONFIG,
        ...h.lightbox,
        ap_ratio_ci: [...(h.lightbox.ap_ratio_ci ?? DEFAULT_LIGHTBOX_CONFIG.ap_ratio_ci)],
        g_over_l_ratio_ci: [...(h.lightbox.g_over_l_ratio_ci ?? DEFAULT_LIGHTBOX_CONFIG.g_over_l_ratio_ci)],
      }
    }
    datasets.value = h.datasets
    policies.value = h.policies
    if (h.sorting_config?.joint_limits?.[1]?.[1]) {
      id2MaxLimit.value = h.sorting_config.joint_limits[1][1]
    }
    if (typeof h.sorting_config?.open_gripper === 'number') {
      openGripperVal.value = h.sorting_config.open_gripper
    }
    trajectories.value = trajRes.trajectories
    if (h.telemetry.follower_ticks?.length === 6) {
      ghostTicks.value = [...h.telemetry.follower_ticks]
    }
  } catch (err) {
    notify(`初始化后端状态失败: ${String(err)}`, 'warn')
  }
}

async function refreshTrajectories() {
  try {
    const res = await studioApi.listTrajectories()
    trajectories.value = res.trajectories
  } catch (err) {
    notify(String(err), 'err')
  }
}

async function handlePreviewTrajectory(name: string) {
  await runAction(async () => {
    previewTrajectory.value = await studioApi.getTrajectory(name)
  }, `已在 3D 视口加载轨迹「${name}」虚影预演`)
}

async function handlePlayTrajectory(payload: {
  name: string
  reverse: boolean
  speed: number
  play_hz: number
}) {
  await runAction(async () => {
    await studioApi.playTrajectory({
      name: payload.name,
      reverse: payload.reverse,
      speed: payload.speed,
      play_hz: payload.play_hz,
      gripper_mode: 'recorded',
    })
  }, `已下发${payload.reverse ? '反向' : '正向'} 100Hz 轨迹「${payload.name}」`)
}

async function handleExecutePreview(payload: { name: string; reverse: boolean }) {
  await handlePlayTrajectory({ name: payload.name, reverse: payload.reverse, speed: 1.0, play_hz: 100 })
}

async function handleStartRecord(payload: { name: string; mode: 'teleop' | 'follower' | 'leader'; fps: number }) {
  await runAction(async () => {
    await studioApi.startRecord(payload.name, payload.mode, payload.fps)
  }, `开始 ${payload.fps}Hz 轨迹录制：${payload.name}`)
}

async function handleStopRecord() {
  await runAction(async () => {
    const res = await studioApi.stopRecord()
    await refreshTrajectories()
    if (res.saved) {
      notify(`已保存轨迹 ${res.name} (${res.frames} 帧 @ ${res.fps}Hz)`, 'ok')
    } else {
      notify('未捕获有效轨迹帧', 'warn')
    }
  })
}

async function handleToggleSyncMode() {
  const next = telemetry.value.sync_mode === 'espnow' ? 'off' : 'espnow'
  const label = next === 'espnow' ? 'ESP-NOW 主从同步' : 'PC 纯净控制'
  await runAction(async () => {
    await studioApi.switchSyncMode(next)
  }, `正在切换至 ${label} 模式...`)
}

async function handleForceDisableEspNow() {
  await runAction(async () => {
    await studioApi.switchSyncMode('off')
  }, '正在通过 RTS 硬件复位强制关闭从臂 ESP-NOW 无线同步（约 5 秒）...')
}

async function handleEstopToggle() {
  if (telemetry.value.estop) {
    await runAction(() => studioApi.resetEstop(), '已复位急停，恢复控制权限')
  } else {
    try {
      await studioApi.estop()
      notify('🛑 已触发急停 E-STOP（已停发运动指令并锁存，请确认机械臂静止后再复位）', 'err')
    } catch (err) {
      notify(String(err), 'err')
    }
  }
}

function handleGhostTicksChange(next: number[]) {
  ghostTicks.value = next
  ghostDirty.value = true
}

function handleSyncGhostToReal() {
  ghostTicks.value = [...telemetry.value.follower_ticks]
  ghostDirty.value = false
}

async function handleApplyGhostToRobot() {
  await runAction(async () => {
    await studioApi.jogTo(ghostTicks.value, 0.8)
    ghostDirty.value = false
  }, '已受理 3D 虚影点动请求（异步执行中，请核对实测反馈）')
}

async function handleLiveJog(ticks: number[]) {
  try {
    await studioApi.jogTo(ticks, 0.0)
  } catch {
    // throttled live jog ignores transient contention
  }
}

async function handleProbePorts() {
  await runAction(async () => {
    const res = await studioApi.probePorts()
    sidebarRef.value?.setProbedPorts(res.ports)
    await refreshInitialState()
  }, '已完成串口识别并自动同步重连')
}

async function handleSaveCalibration(cal: UrdfCalibration) {
  await runAction(async () => {
    calibration.value = await studioApi.saveCalibration(cal)
  }, '已保存 URDF 零位校准参数')
}

async function handleSaveLightbox(cfg: LightboxConfig) {
  await runAction(async () => {
    lightboxConfig.value = await studioApi.saveLightboxConfig(cfg)
  }, cfg.calibrated ? '已保存实测灯箱边界标定' : '已更新灯箱示意配置（未标定模式）')
}

onMounted(refreshInitialState)
</script>

<template>
  <div class="h-screen w-screen flex flex-col bg-studio-bg text-slate-100 overflow-hidden">
    <!-- ==================== TOP INDUSTRIAL STATUS BAR ==================== -->
    <header class="h-12 px-3.5 bg-[#0e1522] border-b border-studio-border flex items-center justify-between shrink-0 gap-3">
      <!-- Brand & Link Telemetry -->
      <div class="flex items-center gap-3 min-w-0">
        <div class="flex items-center gap-2 shrink-0">
          <div class="w-7 h-7 rounded-md bg-gradient-to-br from-sky-500 to-cyan-600 flex items-center justify-center shadow-md shadow-sky-900/50">
            <Cpu class="w-4 h-4 text-white" />
          </div>
          <div>
            <div class="text-sm font-bold tracking-tight leading-none text-white">
              NexArm <span class="text-sky-400">Industrial Studio</span>
            </div>
            <div class="text-[10px] text-slate-400 font-mono leading-tight mt-0.5">
              6-DOF Digital Twin · gem-ai Jade Automation
            </div>
          </div>
        </div>

        <div class="h-5 w-px bg-slate-700/80 hidden md:block" />

        <!-- Hardware Pills -->
        <div class="hidden lg:flex items-center gap-2 text-[11px] font-mono">
          <span
            class="px-2 py-0.5 rounded border flex items-center gap-1.5"
            :class="wsConnected ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300' : 'bg-rose-500/15 border-rose-500/40 text-rose-300'"
          >
            <Wifi v-if="wsConnected" class="w-3 h-3" />
            <WifiOff v-else class="w-3 h-3" />
            WS {{ wsConnected ? 'ONLINE' : 'OFFLINE' }}
          </span>

          <span
            class="px-2 py-0.5 rounded border"
            :class="telemetry.follower_connected ? 'bg-sky-500/15 border-sky-500/40 text-sky-200' : 'bg-slate-800 border-slate-700 text-slate-400'"
          >
            从臂 {{ telemetry.follower_port }} · {{ telemetry.follower_connected ? `${telemetry.poll_hz.toFixed(0)}Hz / ${telemetry.latency_ms.toFixed(1)}ms` : '离线' }}
          </span>

          <span
            class="px-2 py-0.5 rounded border"
            :class="telemetry.torque_enabled ? 'bg-emerald-500/10 border-emerald-600/40 text-emerald-300' : 'bg-amber-500/15 border-amber-500/40 text-amber-300'"
            title="CMD 98 无硬件应答：此处仅表示软件最近下发的力矩请求，不能证实舵机扭矩开关(40)实际状态"
          >
            力矩请求: {{ telemetry.torque_enabled ? 'LOCKED' : 'FREE' }}{{ telemetry.torque_verified ? '' : '(未证实)' }}
          </span>
        </div>
      </div>

      <!-- Critical Mode Switch & E-STOP -->
      <div class="flex items-center gap-2.5 shrink-0">
        <!-- Bidirectional PC <-> ESP-NOW Sync Toggle -->
        <button
          class="btn-industrial px-3 py-1.5 border font-semibold"
          :class="
            telemetry.sync_mode === 'espnow'
              ? 'bg-amber-600/25 hover:bg-amber-600/35 border-amber-500/60 text-amber-200'
              : 'bg-sky-600/20 hover:bg-sky-600/35 border-sky-500/50 text-sky-200'
          "
          :disabled="busy || telemetry.estop"
          title="点击在 PC 纯净控制与 ESP-NOW 无线主从同步之间安全双向切换"
          @click="handleToggleSyncMode"
        >
          <Radio v-if="telemetry.sync_mode === 'espnow'" class="w-3.5 h-3.5 text-amber-400" />
          <Laptop v-else class="w-3.5 h-3.5 text-sky-400" />
          <span>{{ telemetry.sync_mode === 'espnow' ? '📡 ESP-NOW 主从同步' : '💻 PC 纯净控制' }}</span>
          <span class="text-[10px] opacity-70 ml-0.5">⇄ 切换</span>
        </button>

        <button
          class="btn-industrial px-2.5 py-1.5 border border-slate-600/70 bg-slate-800/80 hover:bg-slate-700 text-slate-200 text-xs"
          :disabled="busy || telemetry.estop"
          title="即使界面显示 PC 纯净控制，若刚上电仍受 ESP-NOW 250Hz 覆盖，点击此处强制 RTS 复位关闭无线同步"
          @click="handleForceDisableEspNow"
        >
          强制关同步
        </button>

        <!-- High-Contrast Industrial E-STOP -->
        <button
          class="btn-industrial px-3.5 py-1.5 font-bold tracking-wide shadow-md"
          :class="
            telemetry.estop
              ? 'bg-emerald-600 hover:bg-emerald-500 text-white border border-emerald-400'
              : 'bg-red-600 hover:bg-red-500 text-white border border-red-400 shadow-red-950/60'
          "
          @click="handleEstopToggle"
        >
          <RotateCw v-if="telemetry.estop" class="w-4 h-4" />
          <AlertOctagon v-else class="w-4 h-4" />
          {{ telemetry.estop ? '复位急停' : '急停 E-STOP' }}
        </button>
      </div>
    </header>

    <!-- ==================== MAIN 3-COLUMN WORKBENCH ==================== -->
    <main class="flex-1 min-h-0 flex gap-2 p-2 overflow-hidden">
      <!-- Left Control Dock -->
      <ControlSidebar
        ref="sidebarRef"
        :telemetry="telemetry"
        :trajectories="trajectories"
        :yaml-config="yamlConfig"
        :id2-max-limit="id2MaxLimit"
        :open-gripper-val="openGripperVal"
        :datasets="datasets"
        :policies="policies"
        :job-status="jobStatus"
        :lightbox-config="lightboxConfig"
        :busy="busy"
        @refresh-trajectories="refreshTrajectories"
        @preview-trajectory="handlePreviewTrajectory"
        @play-trajectory="handlePlayTrajectory"
        @start-record="handleStartRecord"
        @stop-record="handleStopRecord"
        @move-pose="(p) => runAction(() => studioApi.movePose(p.pose, p.gripper_mode), `已受理点位移动请求: ${p.pose}（异步执行中）`)"
        @save-pose="(pose) => runAction(() => studioApi.savePose(pose), `已保存当前实测位置为 ${pose}`)"
        @set-torque="(en) => runAction(() => studioApi.setTorque(en), en ? '已下发锁止力矩指令 (CMD 98=1，无硬件应答)' : '已下发释放力矩指令 (CMD 98=0，无硬件应答)')"
        @set-gripper="(act) => runAction(() => studioApi.setGripper(act), act === 'open' ? '已受理张开夹爪请求（异步执行中）' : '已受理合拢夹爪请求（异步执行中）')"
        @test-arm="
          (p) =>
            runAction(
              () => studioApi.testArm(p.target, p.profile, p.include_base),
              `已受理${p.target === 'follower' ? '从臂' : '主臂'}分轴自检请求 (${p.profile === 'two_axis' ? '两轴排错' : p.include_base ? '6轴含底座' : '5轴不含底座'})`,
            )
        "
        @connect="(p) => runAction(() => studioApi.connect(p), `已连接从臂 ${p.follower_port}`)"
        @disconnect="() => runAction(() => studioApi.disconnect(), '已断开并释放串口')"
        @probe-ports="handleProbePorts"
        @save-hardware="(p) => runAction(async () => { await studioApi.saveHardwareConfig(p); await refreshInitialState() }, '已保存硬件配置与软限位')"
        @save-lightbox="handleSaveLightbox"
        @start-job="(p) => runAction(() => studioApi.startJob(p.kind, p.params), `已启动任务 ${p.kind}`)"
        @stop-job="() => runAction(() => studioApi.stopJob(), '已发送停止信号')"
      />

      <!-- Center 3D Digital Twin + Bottom Drawer -->
      <section class="flex-1 min-w-0 flex flex-col gap-2 overflow-hidden">
        <div class="flex-1 min-h-0">
          <DigitalTwinViewport
            :telemetry="telemetry"
            :ghost-urdf-joints="ghostUrdfJoints"
            :ghost-active="ghostDirty && ghostMode === 'preview'"
            :preview-trajectory="previewTrajectory"
            :lightbox-config="lightboxConfig"
            @close-preview="previewTrajectory = null"
            @execute-preview="handleExecutePreview"
          />
        </div>
        <BottomAnalyticsDrawer
          :telemetry="telemetry"
          :logs="logs"
          @clear-logs="logs = []"
        />
      </section>

      <!-- Right Telemetry, 6-Axis Jog, Cameras & Calibration Dock -->
      <TelemetryDock
        :telemetry="telemetry"
        :calibration="calibration"
        :ghost-ticks="ghostTicks"
        :ghost-mode="ghostMode"
        :ghost-dirty="ghostDirty"
        @update:ghost-ticks="handleGhostTicksChange"
        @update:ghost-mode="(m) => { ghostMode = m }"
        @sync-ghost-to-real="handleSyncGhostToReal"
        @apply-ghost-to-robot="handleApplyGhostToRobot"
        @live-jog="handleLiveJog"
        @save-calibration="handleSaveCalibration"
        @preview-calibration="(c) => { calibration = c }"
      />
    </main>

    <!-- Toast Notification Banner -->
    <Transition
      enter-active-class="transition duration-150 ease-out"
      enter-from-class="opacity-0 translate-y-2"
      enter-to-class="opacity-100 translate-y-0"
      leave-active-class="transition duration-150 ease-in"
      leave-from-class="opacity-100 translate-y-0"
      leave-to-class="opacity-0 translate-y-2"
    >
      <div
        v-if="toast"
        class="fixed top-14 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-md border text-xs font-medium shadow-xl backdrop-blur-md"
        :class="
          toast.kind === 'err'
            ? 'bg-rose-950/95 border-rose-500/70 text-rose-100'
            : toast.kind === 'warn'
              ? 'bg-amber-950/95 border-amber-500/70 text-amber-100'
              : 'bg-emerald-950/95 border-emerald-500/70 text-emerald-100'
        "
      >
        {{ toast.text }}
      </div>
    </Transition>
  </div>
</template>
