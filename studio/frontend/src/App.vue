<script setup lang="ts">
import { computed, onMounted, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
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
  Search,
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
import FirmwareControls from './components/FirmwareControls.vue'
import MidpointWizard from './components/MidpointWizard.vue'
import BottomAnalyticsDrawer from './components/BottomAnalyticsDrawer.vue'
import { setFollowerSession, studioApi, useLogSocket, useTelemetrySocket } from './services/studioApi'
import {
  axisValue,
  firmwareModes,
  type ArmConnection,
  type PortProbeResult,
  type FirmwareAction,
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
const firmware = computed(() => telemetry.value.firmware)
watch(() => firmware.value?.session, setFollowerSession, { immediate: true, flush: 'sync' })
const probing = ref(false)
const probeResult = shallowRef<PortProbeResult>()
const probeNotice = ref('')
// undefined = no scan yet. A failed or ambiguous scan deliberately clears the
// connection target instead of falling back to the previous USB assignment.
const selectedPorts = shallowRef<ArmConnection | null>()
const connection = computed<ArmConnection | null>(() => {
  const snap = telemetry.value
  if (!snap.follower_connected && snap.sync_mode !== 'released' && selectedPorts.value !== undefined) {
    return selectedPorts.value
  }
  return {
    follower_port: snap.follower_port,
    leader_port: snap.leader_port,
    firmware_v1: snap.follower_connected ? firmware.value?.version === 1 : snap.sync_mode !== 'released',
  }
})
const useV1 = computed(() => connection.value?.firmware_v1 ?? true)
const pulseError = ref(false)
const question = shallowRef<{ text: string; resolve: (answer: boolean) => void }>()

// A native confirm pauses the renderer and starves the UI keepalive. The
// top-bar stop button must also stay usable while a V1 confirmation is open.
function confirmControl(text: string): Promise<boolean> {
  if (!firmware.value) return Promise.resolve(window.confirm(text))
  if (question.value) return Promise.resolve(false)
  return new Promise((resolve) => { question.value = { text, resolve } })
}
function answerControl(accepted: boolean) {
  question.value?.resolve(accepted)
  question.value = undefined
}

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
  void pulseFromFrame(snap)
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

async function handleConnect(connectLeader = false, manual?: ArmConnection) {
  if (handoffBlocked.value || firmware.value || telemetry.value.follower_connected || probing.value) return
  if (manual && telemetry.value.sync_mode === 'released') return
  const target = manual ?? connection.value
  if (!target) return
  const p = { ...target, follower_port: target.follower_port.trim(), leader_port: target.leader_port.trim() }
  if (!p.follower_port || (connectLeader && !p.leader_port) || p.follower_port.toUpperCase() === p.leader_port.toUpperCase()) {
    notify('请检查主从串口，两个端口不能相同', 'warn')
    return
  }
  const v1 = p.firmware_v1
  if (!v1 && !confirmPcControl(p.follower_port)) return
  ghostMode.value = 'preview'
  await runAction(async () => {
    const snap = await studioApi.connect({ ...p, connect_leader: connectLeader })
    if (v1 && snap.firmware?.version !== 1) throw new Error('没有收到从臂 V1 协议确认')
    if (v1 && firmware.value && firmware.value.session !== snap.firmware?.session) return
    selectedPorts.value = p
    if (manual) {
      probeResult.value = undefined
      probeNotice.value = ''
    }
    syncSample(snap)
    if (v1) navigate('control')
  }, v1 ? `从臂 ${p.follower_port} 已连接 · V1 握手成功` : `已接管从臂 ${p.follower_port} · 板端模式由操作员确认`)
}

async function handleReleasePc() {
  if (handoffBlocked.value || firmware.value || !connected.value || telemetry.value.sync_mode !== 'pc') return
  if (!window.confirm(
    '交给 ESP-NOW 前将断开主从串口。工控台不会启动无线跟随、回位或改变力矩，断开后也无法急停板端无线运动。确认释放 PC 控制？',
  )) return
  ghostMode.value = 'preview'
  await runAction(async () => {
    telemetry.value = await studioApi.switchSyncMode('espnow')
  }, '已释放 PC 控制 · 无线状态未确认')
}

async function handleDisconnect() {
  const board = firmware.value
  if (board && !await confirmControl('断开前将请求从臂锁存，断开后请现场核实状态。下次连接前须先复位本地急停，重新连接不会自动解锁。')) return
  if (board?.session !== firmware.value?.session) return
  await runAction(async () => {
    telemetry.value = await studioApi.disconnect()
  }, board ? '已释放串口 · 请确认机械臂已停止' : '已断开并释放串口')
}

async function handleFirmwareAction(action: FirmwareAction, mac?: string) {
  const board = firmware.value
  if (!board || firmwareBlocked.value || !connected.value) return
  const prompts = {
    unlock: '请确认机械臂已经静止，急停原因已排除。解锁后仅进入空闲，不会恢复上次动作。',
    listen: `确认监听主臂 ${mac}？此前的写入授权会失效，监听不会自动上电或启动跟随。`,
    follow: `确认跟随主臂 ${board.mac}？核验通过后从臂将开始运动。请先对齐两臂姿态，清空工作区，并保持工控台在线。`,
  }
  if (action === 'follow' && (!board.fresh || !board.authorized)) return
  if (action !== 'pc' && action !== 'idle' && !await confirmControl(prompts[action])) return
  if (firmwareBlocked.value || board.session !== firmware.value?.session || board.mode !== firmware.value.mode) return
  if (action === 'follow' && (!firmware.value.fresh || !firmware.value.authorized || !fresh.value ||
      telemetry.value.pulse_owner === false)) return
  ghostMode.value = 'preview'
  await runAction(async () => {
    const snap = await studioApi.controlFollower(action, board.session, mac, telemetry.value.pulse_token)
    // WebSocket is authoritative. Never restore an old owner from a delayed HTTP response.
    if (snap.firmware && !snap.estop && !stopPending.value) {
      notify(`从臂 V1 · ${firmwareModes[snap.firmware.mode]}`)
    }
  })
}

const stopPending = ref(false)
async function handleEstopToggle() {
  answerControl(false)
  if (telemetry.value.estop && !firmware.value) {
    if (useV1.value && !window.confirm('这只会复位工控台本地急停，不会解锁从臂。请先核实机械臂已静止。')) return
    await runAction(async () => { telemetry.value = await studioApi.resetEstop() }, '已复位 PC 急停，旧任务不会恢复')
  } else {
    try {
      stopPending.value = true
      ghostMode.value = 'preview'
      telemetry.value = await studioApi.estop()
      stopPending.value = false
      notify(
        firmware.value
          ? firmware.value.mode === 'locked'
            ? '从臂已确认锁存 · 已发动作无法撤回，请核实机械臂已停止'
            : '板端急停未确认，请重发急停并现场检查'
          : 'PC 急停已锁存 · 无法停止板端无线指令，请确认设备已静止',
        'err',
      )
    } catch (err) {
      // Do not renew V1 after a lost E1 response. Keep the emergency button
      // usable until telemetry confirms the lock or a retry succeeds.
      stopPending.value = !!firmware.value && !telemetry.value.estop
      notify(stopPending.value ? '急停请求未确认，请重发急停并现场检查' : String(err), 'err')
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
    if (telemetry.value.follower_port !== sample.follower_port || !connected.value || telemetry.value.midpoint ||
        firmware.value?.session !== sample.firmware?.session || stopPending.value) {
      throw new Error('连接已变化，请重新读取位置')
    }
    syncSample({ ...telemetry.value, ...sample, estop: telemetry.value.estop || sample.estop })
  }, '已读取从臂六轴位置并同步预演')
}

async function handleTorque(enable: boolean) {
  const board = firmware.value
  if (enable ? !canPower.value : !canRelease.value) return
  if (enable && board) {
    if (!await confirmControl('将向从臂六轴请求上力矩，舵机可能受力。请确认机械臂姿态稳定，周围无人接触。')) return
  } else if (!enable && !await confirmControl('请先托住机械臂。全部掉电将释放从臂六轴力矩，机械臂可能下落。确认已托稳并继续？')) return
  if (board?.session !== firmware.value?.session || (enable ? !canPower.value : !canRelease.value)) return
  ghostMode.value = 'preview'
  runAction(async () => {
    const snap = await studioApi.setTorque(enable, board?.session, telemetry.value.pulse_token)
    if (!board && connected.value && telemetry.value.follower_port === snap.follower_port) {
      telemetry.value.torque_enabled = snap.torque_enabled
      telemetry.value.torque_requested = snap.torque_requested
      telemetry.value.torque_verified = snap.torque_verified
    }
  }, enable ? '已请求全部上电 · 硬件未确认' : '已请求全部掉电 · 硬件未确认')
}

function handleMidpoint(action: MidpointAction, confirmed = false) {
  if (firmware.value || busy.value || (action === 'begin' && !canOperate.value)) return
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
  if (!canProbe.value) return
  if (!window.confirm(
    '打开串口可能复位控制板。请稳放两臂、断开舵机电源，退出原厂桥接并释放串口，确认 CH340 设备只有 NexArm。\n\n仅对唯一静默候选查询一次 E0 状态。识别出唯一主从组合后会同步端口，不自动连接。继续探测？',
  )) return
  selectedPorts.value = null
  probeResult.value = undefined
  probeNotice.value = ''
  probing.value = true
  try {
    const res = await studioApi.probePorts()
    if (telemetry.value.estop || telemetry.value.state !== 'DISCONNECTED' || telemetry.value.sync_mode !== 'unknown') {
      throw new Error('探测期间连接或急停状态已变化，请重新核对串口。')
    }
    probeResult.value = res
    const f = res.follower_port?.trim() ?? ''
    const l = res.leader_port?.trim() ?? ''
    if (res.ambiguous || (f && f.toUpperCase() === l.toUpperCase())) {
      throw new Error('未能唯一识别串口。请检查下方各端口的识别结果。')
    }
    if (!f || !['factory', 'v1'].includes(res.follower_firmware ?? '')) {
      throw new Error(res.ports.length ? '未确认从臂及其固件，请核对下方各端口的识别结果。' : '没有找到候选串口，请检查两臂的 USB 连接和驱动。')
    }
    const v1 = res.follower_firmware === 'v1'
    selectedPorts.value = { follower_port: f, leader_port: l, firmware_v1: v1 }
    if (res.synced && l) yamlConfig.value = { ...yamlConfig.value, follower_port: f, leader_port: l }
    const outcome = res.synced && l ? '配置已同步' : '仅本次连接，未更新配置'
    probeNotice.value = `从臂 ${f}（${v1 ? 'V1' : '原厂'}）· ${l ? '主臂 ' + l : '未确认主臂'} · ${outcome}`
    notify(probeNotice.value, res.synced ? 'ok' : 'warn')
  } catch (err) {
    probeNotice.value = err instanceof Error ? err.message : String(err)
    notify(probeNotice.value, 'err')
    navigate('settings')
  } finally {
    probing.value = false
  }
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
const firmwareBlocked = computed(() =>
  !connected.value || busy.value || stopPending.value || !!question.value || jobStatus.value.running ||
  !['IDLE_MONITOR', 'ESTOP'].includes(telemetry.value.state) ||
  !!telemetry.value.midpoint || returnWorking.value || !!returnPending.value ||
  (!!firmware.value && telemetry.value.estop && firmware.value.mode !== 'locked'),
)
const canMove = computed(() =>
  fresh.value && !telemetry.value.estop && !busy.value && !question.value && !stopPending.value && !telemetry.value.midpoint &&
  (!firmware.value || (firmware.value.mode === 'pc' && firmware.value.authorized && telemetry.value.pulse_owner !== false)) &&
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
  if (firmware.value && !firmware.value.authorized) return '从臂 V1 · 请在控制页接管 PC 并上电'
  if (firmware.value?.mode === 'following') return '从臂 V1 · 正在跟随主臂'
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
watch([connected, () => firmware.value?.mode, () => firmware.value?.session, () => telemetry.value.estop], () => {
  if (telemetry.value.estop || !firmware.value) stopPending.value = false
  answerControl(false)
  ghostMode.value = 'preview'
  if (firmware.value) {
    handleSyncGhostToReal()
    previewTrajectory.value = null
  }
})
watch([inControl, fresh, () => telemetry.value.estop], () => {
  if (!inControl.value || !fresh.value || telemetry.value.estop) ghostMode.value = 'preview'
})
function navigate(id: Workspace) {
  answerControl(false)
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
  busy.value || probing.value || stopPending.value || !!telemetry.value.midpoint || telemetry.value.estop || !wsConnected.value || timedOut.value ||
  jobStatus.value.running || returnWorking.value || !!returnPending.value ||
  !['DISCONNECTED', 'IDLE_MONITOR'].includes(telemetry.value.state),
)
const canProbe = computed(() =>
  !handoffBlocked.value && !firmware.value && !question.value && !telemetry.value.follower_connected &&
  !telemetry.value.leader_connected && telemetry.value.state === 'DISCONNECTED' && telemetry.value.sync_mode === 'unknown',
)
const canRead = computed(() =>
  connected.value && !busy.value && !question.value && !stopPending.value && !telemetry.value.midpoint && !jobStatus.value.running &&
  !returnWorking.value && !returnPending.value &&
  (firmware.value ? !['unknown', 'verifying'].includes(firmware.value.mode) : telemetry.value.sync_mode === 'pc') &&
  ['IDLE_MONITOR', 'ESTOP'].includes(telemetry.value.state),
)
const canOperate = computed(() => canRead.value && canMove.value && telemetry.value.state === 'IDLE_MONITOR')
const canPower = computed(() => firmware.value
  ? canRead.value && fresh.value && !telemetry.value.estop && !firmware.value.authorized &&
    (firmware.value.mode === 'pc' || (firmware.value.mode === 'listening' && firmware.value.fresh))
  : canOperate.value,
)
const canRelease = computed(() => canRead.value && (fresh.value || !!firmware.value))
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
  if (e.key === 'Escape') {
    answerControl(false)
    presenting.value = false
  }
}
watch(presenting, (show) => {
  answerControl(false)
  pip.value = ''
  if (!show && document.fullscreenElement) void document.exitFullscreen()
})
// Only a newly delivered telemetry frame can trigger a page heartbeat. Background
// timers may run seconds late, including the timer that would abort a hung fetch.
const pulseInterval = 250
const pulseTimeout = 500
let lastPulse = -Infinity
let pendingPulse: AbortController | undefined
function resetPulse() {
  pendingPulse?.abort()
  pendingPulse = undefined
  lastPulse = -Infinity
  pulseError.value = false
}
async function pulseFromFrame(snap: TelemetrySnapshot) {
  const board = snap.firmware
  if (!board || !connected.value || snap.estop || stopPending.value || board.mode === 'locked' ||
      board.mode === 'unknown' || snap.pulse_owner === false) return
  // Only pre-upgrade servers omit both fields. Never downgrade a bound session.
  if (snap.pulse_owner && !snap.pulse_token) return
  const now = performance.now()
  if (now - lastPulse < (pendingPulse ? pulseTimeout : pulseInterval)) return
  if (pendingPulse) {
    pendingPulse.abort()
    pulseError.value = true
  }
  lastPulse = now
  const request = new AbortController()
  pendingPulse = request
  try {
    const result = await studioApi.pulse(board.session, request.signal, snap.pulse_token)
    if (pendingPulse === request) pulseError.value = !result.ok
  } catch {
    if (pendingPulse === request) pulseError.value = true
  } finally {
    if (pendingPulse === request) pendingPulse = undefined
  }
}
watch([() => firmware.value?.session, () => telemetry.value.estop, connected, stopPending],
  resetPulse, { flush: 'sync' })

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
  setFollowerSession(undefined)
  answerControl(false)
  resetPulse()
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
          ><i class="led" :class="{ on: fresh }" /> 从臂 {{ connection?.follower_port || '待识别' }}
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
          v-if="!presenting && !telemetry.follower_connected && !firmware"
          class="probe-action"
          :disabled="!canProbe"
          title="识别主从串口及从臂固件，打开端口可能复位控制板"
          @click="handleProbePorts"
        ><Search /> {{ probing ? '探测中…' : '智能探测' }}</button>
        <button
          v-if="firmware"
          :class="{ warn: telemetry.estop }"
          title="打开从臂控制权面板"
          @click="presenting = false; navigate('control')"
        ><Radio /> V1 · {{ connected ? firmwareModes[firmware.mode] : '状态未知' }}</button>
        <button
          v-else-if="!presenting && !telemetry.follower_connected"
          :disabled="handoffBlocked || !connection?.follower_port"
          :title="connection ? (useV1 ? '只读握手 · ' : '确认 PC 接管 · ') + connection.follower_port : '请先智能探测或在设置中手动连接'"
          @click="handleConnect()"
        ><Laptop /> {{ !connection ? '等待识别' : useV1 ? '连接 V1' : '接管 PC 控制' }}</button>
        <button
          v-else-if="!presenting"
          :disabled="handoffBlocked || !connected || telemetry.sync_mode !== 'pc'"
          title="仅释放 PC 串口，需单独确认板端模式"
          @click="handleReleasePc"
        >
          <Radio />释放 PC 控制
        </button>
        <span v-if="!presenting && telemetry.sync_mode === 'released'" class="warn">ESP-NOW 未确认</span>
        <button :class="{ active: presenting }" @click="presenting = !presenting">
          <MonitorPlay />{{ presenting ? '退出演示' : '演示模式' }}
        </button>
        <button v-if="telemetry.estop && !firmware" class="reset" :disabled="busy || jobStatus.running" @click="handleEstopToggle"><RotateCw />{{ useV1 ? '复位本地急停' : '复位急停' }}</button>
        <button v-else class="stop" @click="handleEstopToggle"><AlertOctagon />{{ firmware?.mode === 'unknown' || (stopPending && firmware) ? '重发急停' : '急停 E-STOP' }}</button>
      </div>
    </header>

    <main class="workspace" :inert="!!question">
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
          :confirm-control="confirmControl"
          :stop-pending="stopPending"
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
          <FirmwareControls
            v-if="firmware && workspace === 'control'"
            :board="firmware"
            :online="connected"
            :stop-pending="stopPending"
            :disabled="firmwareBlocked"
            :fresh="fresh"
            :pulse-error="pulseError"
            :pulse-owner="telemetry.pulse_owner !== false"
            @action="handleFirmwareAction"
            @power="handleTorque(true)"
          />
          <p v-if="workspace === 'calibration' && firmware" class="meta py-3">
            从臂 V1 不支持原厂中位校准。URDF 和灯箱标定仍可使用。
          </p>
          <MidpointWizard
            v-else-if="workspace === 'calibration'"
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
            :can-power="canPower && firmware?.mode !== 'listening'"
            :can-release="canRelease"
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
            :connection="connection"
            :probe-result="probeResult"
            :probe-notice="probeNotice"
            :can-probe="canProbe"
            :probing="probing"
            :handoff-blocked="handoffBlocked"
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
            :busy="busy || probing || !!telemetry.midpoint || stopPending"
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
            @disconnect="handleDisconnect"
            @probe-ports="handleProbePorts"
            @save-hardware="
              (p) =>
                runAction(async () => {
                  await studioApi.saveHardwareConfig(p)
                  if (connection && (yamlConfig.follower_port !== p.follower_port || yamlConfig.leader_port !== p.leader_port)) {
                    selectedPorts = {
                      follower_port: p.follower_port,
                      leader_port: p.leader_port,
                      firmware_v1: connection.follower_port === p.follower_port ? connection.firmware_v1 : true,
                    }
                    probeResult = undefined
                    probeNotice = ''
                  }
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
    <div v-if="question" class="control-confirm" @click.self="answerControl(false)">
      <section role="dialog" aria-labelledby="operation-title" aria-describedby="operation-prompt">
        <h2 id="operation-title">从臂 V1 · 操作确认</h2>
        <p id="operation-prompt">{{ question.text }}</p>
        <div class="flex justify-end gap-2">
          <button @click="answerControl(false)">取消</button>
          <button class="active" @click="answerControl(true)">确认继续</button>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
@media (min-width: 720px) {
  .station .top-actions button.probe-action { display: inline-flex; }
}
.control-confirm {
  position: fixed;
  inset: 56px 0 0;
  display: grid;
  place-items: center;
  background: #05080da6;
  z-index: 10;
}
.control-confirm section {
  width: min(400px, 94vw);
  background: var(--panel);
  border: 1px solid #445060;
  border-radius: 10px;
  padding: 20px;
}
.control-confirm h2 {
  font-weight: 600;
  font-size: 15px;
}
.control-confirm p {
  line-height: 1.7;
  margin: 12px 0 18px;
  color: #c9d2df;
}
</style>
