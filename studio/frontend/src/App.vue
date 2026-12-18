<script setup lang="ts">
import { computed, onMounted, onBeforeUnmount, ref, watch } from 'vue'
import {
  AlertOctagon,
  Camera,
  Cpu,
  Database,
  Focus,
  Gem,
  Laptop,
  MonitorPlay,
  PanelRightClose,
  Radio,
  RotateCw,
  Route,
  Settings2,
  SlidersHorizontal,
  ScanLine,
  Square,
  Wifi,
  WifiOff,
  X,
  Video,
} from 'lucide-vue-next'
import VisionWorkspace from './components/VisionWorkspace.vue'
import DigitalTwinViewport from './components/DigitalTwinViewport.vue'
import ControlSidebar from './components/ControlSidebar.vue'
import TelemetryDock from './components/TelemetryDock.vue'
import ServoControls from './components/ServoControls.vue'
import MidpointWizard from './components/MidpointWizard.vue'
import BottomAnalyticsDrawer from './components/BottomAnalyticsDrawer.vue'
import { studioApi, useLogSocket, useTelemetrySocket } from './services/studioApi'
import {
  axisValue,
  JOINT_META,
  type Workspace,
  type SortingBin,
  cloneCalibration,
  DEFAULT_CALIBRATION,
  DEFAULT_LIGHTBOX_CONFIG,
  ticksToUrdfJoints,
  type HardwareYamlConfig,
  type JobStatus,
  type LightboxConfig,
  type LogEntry,
  type MidpointAction,
  type TcpPose,
  type TelemetrySnapshot,
  type TrajectoryDetail,
  type TrajectorySummary,
  type UrdfCalibration,
} from './types/studio'

const sidebarRef = ref<InstanceType<typeof ControlSidebar> | null>(null)
const visionRef = ref<InstanceType<typeof VisionWorkspace> | null>(null)

// Illustrative pose used only while disconnected. Never submit it on reconnect.
const referenceTicks = [1024, 1840, 2030, 2540, 2048, 1790]
const telemetry = ref<TelemetrySnapshot>({
  ts: 0,
  state: 'DISCONNECTED',
  sync_mode: 'unknown',
  estop: false,
  torque_enabled: true,
  follower_connected: false,
  leader_connected: false,
  follower_port: '',
  leader_port: '',
  poll_hz: 0,
  latency_ms: 0,
  follower_ticks: [...referenceTicks],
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
  follower_port: '',
  leader_port: '',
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
const ghostTicks = ref<number[]>([...referenceTicks])
const ghostDirty = ref(false)
const busy = ref(false)

// 断开串口（ESP-NOW / 外部遥操 / 手动断开 / 遥测超时）时严格冻结并保留断开前最后实机姿态
const hasLastRealPose = ref(false)
const lastRealTicks = ref<number[]>([...referenceTicks])
const lastRealUrdfJoints = ref<Record<string, number>>({})
const lastRealTcp = ref<TcpPose>({ x_mm: 0, y_mm: 0, z_mm: 0, roll_deg: 0, pitch_deg: 0, yaw_deg: 0 })

function captureRealPose(snap: TelemetrySnapshot, allowHistorical = false) {
  const hasJoints = snap.urdf_joints && Object.keys(snap.urdf_joints).length > 0
  const hasTicks = snap.follower_ticks?.length === 6
  if (!hasJoints || !hasTicks) return
  if ((snap.follower_connected && !snap.telemetry_stale) || (allowHistorical && snap.ts > 0)) {
    hasLastRealPose.value = true
    lastRealTicks.value = [...snap.follower_ticks]
    lastRealUrdfJoints.value = { ...snap.urdf_joints }
    if (snap.tcp) lastRealTcp.value = { ...snap.tcp }
  }
}

// Floating Toast Feedback
const toast = ref<{ text: string; kind: 'ok' | 'warn' | 'err' } | null>(null)
let toastTimer: number | null = null

function notify(text: string, kind: 'ok' | 'warn' | 'err' = 'ok') {
  if (kind !== 'ok') {
    pushLog({ id: -Date.now(), ts: new Date().toLocaleTimeString(), level: kind, message: text })
    if (/<[a-z!]|Failed to fetch|NetworkError/i.test(text)) text = '网关响应异常，请检查连接并查看日志'
    else if (text.length > 64) text = text.slice(0, 60) + '…  详情见日志'
  }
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
  waiting.value = false
  lastSeen.value = performance.now()
  timedOut.value = false
  telemetry.value = snap
  if (snap.job) jobStatus.value = snap.job
  captureRealPose(snap, !hasLastRealPose.value)
  if (snap.follower_connected && !snap.telemetry_stale && !ghostDirty.value && snap.follower_ticks?.length === 6) {
    if (snap.follower_ticks.some((v, i) => ghostTicks.value[i] !== v)) ghostTicks.value = [...snap.follower_ticks]
  }
})

function pushLog(entry: LogEntry) {
  logs.value.push(entry)
  if (logs.value.length > 400) logs.value.shift()
}
useLogSocket(pushLog)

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
    if (!wsConnected.value || !lastSeen.value) {
      telemetry.value = h.telemetry
      jobStatus.value = h.job
    }
    bins.value = Object.values(h.sorting_config?.bins ?? {})
    backendUrl.value = h.sorting_config?.backend_url ?? ''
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
    captureRealPose(h.telemetry, true)
    if (!ghostDirty.value) {
      if (h.telemetry.follower_connected && h.telemetry.follower_ticks?.length === 6) {
        ghostTicks.value = [...telemetry.value.follower_ticks]
      } else if (hasLastRealPose.value) {
        ghostTicks.value = [...lastRealTicks.value]
      }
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
    const trajectory = await studioApi.getTrajectory(name)
    if (workspace.value !== 'trajectory') return
    if (!trajectory.sampled_urdf.length) throw new Error('该轨迹没有可用的预演帧')
    previewTrajectory.value = trajectory
  }, `已在 3D 视口加载轨迹「${name}」虚影预演`)
}

async function handlePlayTrajectory(payload: { name: string; reverse: boolean; speed: number; play_hz: number }) {
  if (!canMove.value || presenting.value) return
  await runAction(
    async () => {
      await studioApi.playTrajectory({
        name: payload.name,
        reverse: payload.reverse,
        speed: payload.speed,
        play_hz: payload.play_hz,
        gripper_mode: 'recorded',
      })
      previewTrajectory.value = null
      ghostDirty.value = false
    },
    `已下发${payload.reverse ? '反向' : '正向'} ${payload.play_hz} Hz 轨迹「${payload.name}」`,
  )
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

function confirmPcControl(port: string) {
  return window.confirm(
    `接管从臂 ${port} 前，请核对端口，并确认板端已处于 WiFi AP 模式、无线跟随已关闭。工控台无法代为关闭无线。确认后将连接串口并进入 PC 桥接。`,
  )
}

async function handleConnect(p: { follower_port: string; leader_port: string; connect_leader: boolean }) {
  if (handoffBlocked.value || !confirmPcControl(p.follower_port)) return
  ghostMode.value = 'preview'
  await runAction(async () => {
    const snap = await studioApi.connect(p)
    syncSample(snap)
  }, `已接管从臂 ${p.follower_port} · 板端模式由操作员确认`)
}

async function handleHandoff() {
  if (handoffBlocked.value) return
  const release = telemetry.value.sync_mode === 'pc' && telemetry.value.follower_connected
  if (release) {
    if (!window.confirm(
      '交给 ESP-NOW 前将断开主从串口。工控台不会启动无线跟随、回位或改变力矩，断开后也无法急停板端无线运动。确认释放 PC 控制？',
    )) return
  } else if (!confirmPcControl(telemetry.value.follower_port)) return
  ghostMode.value = 'preview'
  await runAction(async () => {
    const snap = await studioApi.switchSyncMode(release ? 'espnow' : 'off')
    if (release) telemetry.value = snap
    else syncSample(snap)
  }, release ? '已释放 PC 控制 · 无线状态未确认' : '已接管 PC 控制 · 板端模式由操作员确认')
}

async function handleEstopToggle() {
  if (telemetry.value.estop) {
    await runAction(async () => { telemetry.value = await studioApi.resetEstop() }, '已复位 PC 急停，旧任务不会恢复')
  } else {
    try {
      ghostMode.value = 'preview'
      telemetry.value = await studioApi.estop()
      notify('PC 急停已锁存 · 无法停止板端无线指令，请确认设备已静止', 'err')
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

function syncSample(snap: TelemetrySnapshot) {
  telemetry.value = snap
  captureRealPose(snap)
  previewTrajectory.value = null
  ghostMode.value = 'preview'
  handleSyncGhostToReal()
}

function handleReadPosition() {
  if (!canRead.value) return
  runAction(async () => {
    const sample = await studioApi.readPosition()
    if (telemetry.value.follower_port !== sample.follower_port || !connected.value || telemetry.value.midpoint) {
      throw new Error('连接已变化，请重新读取位置')
    }
    syncSample({ ...telemetry.value, ...sample, estop: telemetry.value.estop || sample.estop })
  }, '已读取从臂六轴位置并同步预演')
}

function handleTorque(enable: boolean) {
  if (enable ? !canOperate.value : !canRead.value || !fresh.value) return
  ghostMode.value = 'preview'
  runAction(async () => {
    const snap = await studioApi.setTorque(enable)
    if (connected.value && telemetry.value.follower_port === snap.follower_port) {
      telemetry.value.torque_enabled = snap.torque_enabled
      telemetry.value.torque_requested = snap.torque_requested
      telemetry.value.torque_verified = snap.torque_verified
    }
  }, enable ? '已请求全部上电 · 硬件未确认' : '已请求全部掉电 · 硬件未确认')
}

function handleMidpoint(action: MidpointAction, confirmed = false) {
  if (busy.value || (action === 'begin' && !canOperate.value)) return
  runAction(async () => {
    const snap = await studioApi.midpoint(action, telemetry.value.midpoint?.session_id, confirmed)
    if (action === 'begin' || action === 'reconnect') syncSample(snap)
    else telemetry.value = snap
  })
}

async function handleApplyGhostToRobot() {
  if (!canJog.value || ghostMode.value !== 'preview' || !ghostDirty.value) return
  await runAction(async () => {
    await studioApi.jogTo(ghostTicks.value, 0.8)
    ghostDirty.value = false
  }, '已受理 3D 虚影点动请求（异步执行中，请核对实测反馈）')
}

async function handleLiveJog(ticks: number[]) {
  if (!canJog.value || ghostMode.value !== 'live') return
  try {
    await studioApi.jogTo(ticks, 0.0)
  } catch (err) {
    ghostMode.value = 'preview'
    notify(String(err), 'err')
  }
}

async function handleProbePorts() {
  await runAction(async () => {
    const res = await studioApi.probePorts()
    sidebarRef.value?.setProbedPorts(res.ports)
    await refreshInitialState()
  }, '已完成被动识别，未自动连接')
}

async function handleSaveCalibration(cal: UrdfCalibration) {
  await runAction(async () => {
    calibration.value = await studioApi.saveCalibration(cal)
  }, '已保存 URDF 零位校准参数')
}

async function handleSaveLightbox(cfg: LightboxConfig) {
  await runAction(
    async () => {
      lightboxConfig.value = await studioApi.saveLightboxConfig(cfg)
    },
    cfg.calibrated ? '已保存实测灯箱边界标定' : '已更新灯箱示意配置（未标定模式）',
  )
}

const modules = [
  { id: 'control', label: '控制', title: '手动控制', icon: SlidersHorizontal },
  { id: 'trajectory', label: '轨迹', title: '轨迹示教', icon: Route },
  { id: 'capture', label: '采集', title: '数据采集', icon: Database },
  { id: 'training', label: '训练', title: '模型训练', icon: Cpu },
  { id: 'inference', label: '推理', title: '模型推理', icon: ScanLine },
  { id: 'vision', label: '判类', title: '原石视觉判类', icon: Camera },
  { id: 'sorting', label: '分拣', title: '原石分拣', icon: Gem },
  { id: 'calibration', label: '标定', title: '设备标定', icon: Focus },
  { id: 'settings', label: '设置', title: '系统设置', icon: Settings2 },
] as const
const workspace = ref<Workspace>('control')
const current = computed(() => modules.find((m) => m.id === workspace.value)!)
const bins = ref<SortingBin[]>([])
const backendUrl = ref('')
const panel = ref(true)
const presenting = ref(false)
const pip = ref<'front' | 'wrist' | ''>('')
const selection = ref(-1)
const fps = ref(0)
const scrollPanel = ref<HTMLElement>()
const waiting = ref(true)
const timedOut = ref(false)
const lastSeen = ref(0)
let watchdog = 0
const connected = computed(
  () => wsConnected.value && !timedOut.value && !!lastSeen.value && telemetry.value.follower_connected,
)
const fresh = computed(() => connected.value && !telemetry.value.telemetry_stale)
const canMove = computed(() =>
  fresh.value && !telemetry.value.estop && !busy.value && !telemetry.value.midpoint &&
  telemetry.value.sync_mode === 'pc' && !jobStatus.value.running,
)
const canJog = computed(
  () =>
    canMove.value && panel.value && !presenting.value && workspace.value === 'control' && !previewTrajectory.value,
)
const inControl = computed(() => panel.value && !presenting.value && workspace.value === 'control')
const reference = computed(() => ticksToUrdfJoints(referenceTicks, calibration.value))
const displayUrdfJoints = computed(() => {
  if (fresh.value && telemetry.value.urdf_joints && Object.keys(telemetry.value.urdf_joints).length > 0) {
    return telemetry.value.urdf_joints
  }
  if (hasLastRealPose.value && Object.keys(lastRealUrdfJoints.value).length > 0) {
    return lastRealUrdfJoints.value
  }
  return reference.value
})
const displayTicks = computed(() => {
  if (fresh.value && telemetry.value.follower_ticks?.length === 6) return telemetry.value.follower_ticks
  if (hasLastRealPose.value) return lastRealTicks.value
  return referenceTicks
})
const displayTcp = computed(() => (fresh.value ? telemetry.value.tcp : lastRealTcp.value))
const poseDisabledReason = computed(() => {
  if (!wsConnected.value || timedOut.value) return '网关离线 · 实机姿态已禁用'
  if (telemetry.value.sync_mode === 'released') return 'PC 已释放 · 板端无线状态未知'
  if (telemetry.value.sync_mode !== 'pc') return '请在顶栏确认接管 PC 控制'
  if (telemetry.value.state === 'EXTERNAL_TASK' || jobStatus.value.running) return '外部任务/遥操占用串口 · 实机姿态已冻结'
  if (telemetry.value.follower_connected && telemetry.value.telemetry_stale) return '从臂遥测超时 · 实机姿态已冻结'
  return '从臂串口已断开 · 实机姿态已冻结'
})
watch(fresh, (value) => {
  ghostDirty.value = false
  if (!value) {
    previewTrajectory.value = null
    ghostTicks.value = hasLastRealPose.value ? [...lastRealTicks.value] : [...referenceTicks]
  } else {
    ghostTicks.value = [...telemetry.value.follower_ticks]
  }
})
const source = computed(() => {
  if (fresh.value) return '实机回读'
  if (hasLastRealPose.value) {
    if (telemetry.value.sync_mode === 'released') return 'PC 已释放 · 姿态已冻结'
    if (telemetry.value.state === 'EXTERNAL_TASK' || jobStatus.value.running) return '遥操/外部占用 · 姿态已冻结'
    if (telemetry.value.follower_connected) return '遥测超时 · 姿态已冻结'
    return '串口断开 · 姿态已冻结'
  }
  return '未连接 · 示例参考姿态'
})
const jobNames: Record<string, string> = {
  teleop: '遥操作',
  record: '数据采集',
  train: '训练',
  rollout: '推理',
  jade_sorting: '原石分拣',
  check_backend: '后端检查',
  classify_once: '单次识别',
}

watch(panel, (open) => localStorage.setItem('studio.panel', open ? 'open' : 'closed'))
watch(wsConnected, (online) => {
  if (!online) {
    lastSeen.value = 0
    waiting.value = false
  }
})
watch([inControl, fresh, () => telemetry.value.estop], () => {
  if (!inControl.value || !fresh.value || telemetry.value.estop) ghostMode.value = 'preview'
})
function navigate(id: Workspace) {
  workspace.value = id
  panel.value = true
  selection.value = -1
  if (scrollPanel.value) scrollPanel.value.scrollTop = 0
  if (id !== 'trajectory') previewTrajectory.value = null
}
function planReturn(destination: 'home' | 'high_home') {
  if (!canOperate.value) return
  ghostMode.value = 'preview'
  if (scrollPanel.value) scrollPanel.value.scrollTop = 0
  previewTrajectory.value = null
  visionRef.value?.calculate(destination)
}
const returnPlan = computed(() => {
  const p = visionRef.value?.plan
  return p && p.destination !== 'photo' ? p : undefined
})
const returnExecutable = computed(() => Boolean(visionRef.value?.executable))
const returnWorking = computed(() => Boolean(visionRef.value?.working))
const returnPending = computed(() => String(visionRef.value?.pending ?? ''))
const handoffBlocked = computed(() =>
  busy.value || !!telemetry.value.midpoint || telemetry.value.estop || !wsConnected.value || timedOut.value ||
  jobStatus.value.running || returnWorking.value || !!returnPending.value ||
  !['DISCONNECTED', 'IDLE_MONITOR'].includes(telemetry.value.state),
)
const canRead = computed(() =>
  connected.value && !busy.value && !telemetry.value.midpoint && !jobStatus.value.running &&
  !returnWorking.value && !returnPending.value && telemetry.value.sync_mode === 'pc' &&
  ['IDLE_MONITOR', 'ESTOP'].includes(telemetry.value.state),
)
const canOperate = computed(() => canRead.value && canMove.value && telemetry.value.state === 'IDLE_MONITOR')
const returnDanger = computed(() => String(visionRef.value?.danger ?? ''))
const returnMessage = computed(() => String(visionRef.value?.message ?? ''))
function setMode(mode: 'preview' | 'live') {
  if (mode === 'live') {
    if (!canJog.value) return
    handleSyncGhostToReal()
  }
  ghostMode.value = mode
}
async function toggleFullscreen() {
  if (document.fullscreenElement) {
    await document.exitFullscreen()
    return
  }
  presenting.value = true
  try {
    await document.documentElement.requestFullscreen()
  } catch {
    notify('浏览器未开启全屏，已切换为窗口演示', 'warn')
  }
}
function onFullscreenChange() {
  if (!document.fullscreenElement) presenting.value = false
}
function onKey(e: KeyboardEvent) {
  if (e.key === 'Escape') presenting.value = false
}
watch(presenting, (show) => {
  pip.value = ''
  if (!show && document.fullscreenElement) void document.exitFullscreen()
})
onMounted(() => {
  refreshInitialState()
  document.addEventListener('fullscreenchange', onFullscreenChange)
  window.addEventListener('keydown', onKey)
  watchdog = window.setInterval(() => {
    if (performance.now() - lastSeen.value > 2000) {
      waiting.value = false
      timedOut.value = true
    }
  }, 500)
})
onBeforeUnmount(() => {
  document.removeEventListener('fullscreenchange', onFullscreenChange)
  window.removeEventListener('keydown', onKey)
  clearInterval(watchdog)
  if (toastTimer !== null) clearTimeout(toastTimer)
})
</script>

<template>
  <div class="station" :class="{ presenting }">
    <header class="topbar">
      <div class="brand">
        <svg
          viewBox="0 0 32 32"
          width="32"
          height="32"
          fill="none"
          stroke="currentColor"
          stroke-width="2.5"
          stroke-linecap="round"
          stroke-linejoin="round"
        >
          <path d="M4 27h15M7 26l1-5h7l1 5M8 21 5 10m10 11L12 11M11 6l10 4m-10 2 9 3m4 0-1 4m-4 3 2-4 6 2 1 4" />
          <circle cx="8" cy="9" r="4" />
          <circle cx="23" cy="13" r="3" />
        </svg>
        <strong>NexArm <span>Studio</span></strong>
      </div>
      <div class="links">
        <span :class="wsConnected && !timedOut ? 'ok' : 'muted'">
          <component :is="wsConnected ? Wifi : WifiOff" />网关{{
            waiting ? '连接中' : !wsConnected ? '离线' : timedOut ? '超时' : '在线'
          }}
        </span>
        <span :class="{ warn: connected && !fresh }"
          ><i class="led" :class="{ on: fresh }" /> 从臂 {{ telemetry.follower_port }}
          {{ fresh ? '在线' : connected ? '数据过期' : '离线' }}
        </span>
        <small v-if="fresh" class="performance"
          >{{ telemetry.poll_hz.toFixed(0) }} Hz · {{ telemetry.latency_ms.toFixed(1) }} ms</small
        >
        <span class="torque" :title="'仅为最近的力矩请求，未确认时无法判断舵机实际状态'"
          >力矩
          {{
            !fresh
              ? '—'
              : telemetry.torque_requested == null ? '未知'
              : (telemetry.torque_requested ? '请求上电' : '请求掉电') + (telemetry.torque_verified ? '' : ' · 未确认')
          }}</span
        >
      </div>
      <div class="top-actions">
        <button
          v-if="!presenting"
          :disabled="handoffBlocked"
          title="ESP-NOW 交接仅释放或接管 PC 串口，需单独确认板端模式"
          @click="handleHandoff"
        >
          <template v-if="telemetry.sync_mode === 'pc' && connected"><Radio />释放 PC 控制</template>
          <template v-else><Laptop />接管 PC 控制</template>
        </button>
        <span v-if="!presenting && telemetry.sync_mode === 'released'" class="warn">ESP-NOW 未确认</span>
        <button :class="{ active: presenting }" @click="presenting = !presenting">
          <MonitorPlay />{{ presenting ? '退出演示' : '演示模式' }}
        </button>
        <button v-if="telemetry.estop" class="reset" :disabled="busy || jobStatus.running" @click="handleEstopToggle"><RotateCw />复位急停</button>
        <button v-else class="stop" @click="handleEstopToggle"><AlertOctagon />急停 E-STOP</button>
      </div>
    </header>

    <main class="workspace">
      <nav v-show="!presenting" aria-label="工作模块">
        <button
          v-for="m in modules"
          :key="m.id"
          :title="m.title"
          :aria-current="workspace === m.id ? 'page' : undefined"
          :class="{ active: workspace === m.id }"
          @click="navigate(m.id)"
        >
          <component :is="m.icon" />{{ m.label }}
        </button>
      </nav>
      <div class="stage">
        <VisionWorkspace
          ref="visionRef"
          v-slot="{ photo, plan, reviewed, reference: sample, armVisible }"
          :workspace="workspace"
          :presenting="presenting"
          :fresh="fresh"
          :has-last-real-pose="hasLastRealPose"
          :pose-disabled-reason="poseDisabledReason"
          :telemetry="telemetry"
          :job="jobStatus"
          :calibration="calibration"
          :lamp="lightboxConfig"
          v-model:backend-url="backendUrl"
        >
          <DigitalTwinViewport
            :photo="photo"
            :plan="plan"
            @reviewed="reviewed"
            :telemetry="telemetry"
            :source="source"
            :real-joints="displayUrdfJoints"
            :has-last-real-pose="hasLastRealPose"
            :pose-disabled-reason="poseDisabledReason"
            :reference="photo && sample && !hasLastRealPose ? sample : reference"
            :arm-visible="armVisible"
            :fresh="fresh"
            :selected="inControl && fresh ? selection : -1"
            :presenting="presenting"
            :panel="panel"
            :live="fresh && ghostMode === 'live'"
            :can-execute="canMove && !presenting && !photo && !(plan?.state === 'ready' && workspace === 'control')"
            :ghost-urdf-joints="fresh ? ghostUrdfJoints : null"
            :ghost-active="fresh && ghostDirty && ghostMode === 'preview' && workspace === 'control'"
            :preview-trajectory="
              fresh
                ? plan?.state === 'ready' && (photo || workspace === 'control')
                  ? (plan.trajectory ?? null)
                  : previewTrajectory
                : null
            "
            :lightbox-config="lightboxConfig"
            @fps="fps = $event"
            @close-preview="previewTrajectory = null"
            @execute-preview="handleExecutePreview"
            @toggle-present="toggleFullscreen"
            @show-panel="panel = true"
          />
        </VisionWorkspace>
        <div v-if="jobStatus.running || telemetry.state === 'TELEOP_RECORD'" class="task-line">
          <template v-if="jobStatus.running">
            <Cpu />{{ jobNames[jobStatus.kind] || jobStatus.kind }} · PID {{ jobStatus.pid }}
            <button @click="runAction(() => studioApi.stopJob(), '已发送停止信号')"><Square />停止任务</button>
          </template>
          <template v-if="telemetry.state === 'TELEOP_RECORD'">
            <Video />录制中 {{ telemetry.record_frames }} 帧 · {{ telemetry.record_fps }} Hz
            <button @click="handleStopRecord"><Square />停止录制</button>
          </template>
        </div>
        <template v-if="presenting">
          <div class="present-data" :class="{ 'opacity-55': !fresh }">
            <span v-if="!fresh" class="warn">{{ hasLastRealPose ? '姿态已冻结' : '未连接' }}</span>
            <span v-for="(joint, i) in JOINT_META" :key="joint.id"
              >{{ joint.short }}
              <b>{{
                fresh || hasLastRealPose
                  ? axisValue(i, displayTicks, calibration).toFixed(1) + (i === 5 ? '%' : '°')
                  : '—'
              }}</b>
            </span>
          </div>
          <div class="pip">
            <select v-model="pip" aria-label="演示画中画">
              <option value="">画中画关闭</option>
              <option value="front">前置相机</option>
              <option value="wrist">腕部相机</option>
            </select>
            <img v-if="pip" :key="pip" :src="'/api/cameras/' + pip + '/stream'" alt="未获取到相机画面" />
          </div>
        </template>
      </div>
      <aside v-show="panel && !presenting" class="properties">
        <div class="panel-heading">
          <h2>{{ current.title }}</h2>
          <small v-if="workspace === 'control'">5 轴 + 夹爪</small>
          <button title="收起面板" @click="panel = false"><PanelRightClose /></button>
        </div>
        <div class="panel-scroll" ref="scrollPanel">
          <div id="vision-tools"></div>
          <button
            v-if="telemetry.midpoint && workspace !== 'calibration'"
            class="w-full p-3 text-xs text-amber-300"
            @click="navigate('calibration')"
          >
            中位校准进行中 · 返回向导
          </button>
          <MidpointWizard
            v-if="workspace === 'calibration'"
            :session="telemetry.midpoint"
            :can-begin="canOperate"
            :busy="busy || !wsConnected || timedOut"
            :estop="telemetry.estop"
            @step="handleMidpoint"
          />
          <ServoControls
            v-if="workspace === 'control'"
            :telemetry="telemetry"
            :fresh="fresh"
            :can-read="canRead"
            :can-operate="canOperate"
            :can-release="canRead && fresh"
            @read="handleReadPosition"
            @torque="handleTorque"
            @home="planReturn('home')"
            :return-plan="returnPlan"
            :return-executable="returnExecutable"
            :return-working="returnWorking"
            :return-pending="returnPending"
            :return-danger="returnDanger"
            :return-message="returnMessage"
            @execute-return="visionRef?.execute()"
            @cancel-return="visionRef?.cancel()"
          />
          <TelemetryDock
            :workspace="workspace"
            :fresh="fresh"
            :has-last-real-pose="hasLastRealPose"
            :frozen-ticks="displayTicks"
            :pose-disabled-reason="poseDisabledReason"
            :can-jog="canJog"
            :selected="selection"
            :visible="panel && !presenting"
            @select="selection = $event"
            :telemetry="telemetry"
            :calibration="calibration"
            :ghost-ticks="ghostTicks"
            :ghost-mode="ghostMode"
            :ghost-dirty="ghostDirty"
            @update:ghost-ticks="handleGhostTicksChange"
            @update:ghost-mode="setMode"
            @apply-ghost-to-robot="handleApplyGhostToRobot"
            @live-jog="handleLiveJog"
            @save-calibration="handleSaveCalibration"
            @preview-calibration="
              (c) => {
                calibration = c
              }
            "
          />
          <ControlSidebar
            ref="sidebarRef"
            :workspace="workspace"
            :fresh="fresh"
            :pose-disabled-reason="poseDisabledReason"
            :bins="bins"
            :backend-url="backendUrl"
            :telemetry="telemetry"
            :trajectories="trajectories"
            :yaml-config="yamlConfig"
            :id2-max-limit="id2MaxLimit"
            :open-gripper-val="openGripperVal"
            :datasets="datasets"
            :policies="policies"
            :job-status="jobStatus"
            :lightbox-config="lightboxConfig"
            :busy="busy || !!telemetry.midpoint"
            @refresh-trajectories="refreshTrajectories"
            @preview-trajectory="handlePreviewTrajectory"
            @play-trajectory="handlePlayTrajectory"
            @start-record="handleStartRecord"
            @stop-record="handleStopRecord"
            :return-working="returnWorking"
            @plan-return="planReturn"
            @save-pose="(pose) => runAction(() => studioApi.savePose(pose), `已保存当前实测位置为 ${pose}`)"
            @set-gripper="
              (act) =>
                runAction(
                  () => studioApi.setGripper(act),
                  act === 'open' ? '已受理张开夹爪请求（异步执行中）' : '已受理合拢夹爪请求（异步执行中）',
                )
            "
            @test-arm="
              (p) =>
                runAction(
                  () => studioApi.testArm(p.target, p.profile, p.include_base),
                  `已受理${p.target === 'follower' ? '从臂' : '主臂'}分轴自检请求 (${p.profile === 'two_axis' ? '两轴排错' : p.include_base ? '6轴含底座' : '5轴不含底座'})`,
                )
            "
            @connect="handleConnect"
            @disconnect="() => runAction(() => studioApi.disconnect(), '已断开并释放串口')"
            @probe-ports="handleProbePorts"
            @save-hardware="
              (p) =>
                runAction(async () => {
                  await studioApi.saveHardwareConfig(p)
                  await refreshInitialState()
                }, '已保存硬件配置与软限位')
            "
            @save-lightbox="handleSaveLightbox"
            @start-job="(p) => runAction(() => studioApi.startJob(p.kind, p.params), `已启动任务 ${p.kind}`)"
          />
        </div>
      </aside>
    </main>
    <BottomAnalyticsDrawer
      :telemetry="telemetry"
      :logs="logs"
      :fresh="fresh"
      :has-last-real-pose="hasLastRealPose"
      :frozen-tcp="displayTcp"
      :pose-disabled-reason="poseDisabledReason"
      :fps="fps"
      :presenting="presenting"
      @clear-logs="logs = []"
    />
    <button v-if="toast" role="status" class="notice" :class="toast.kind" @click="toast = null">
      {{ toast.text }}<X />
    </button>
  </div>
</template>
