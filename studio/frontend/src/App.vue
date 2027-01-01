<script setup lang="ts">
import { printSpec } from './utils/tableLayout'
import { computed, onMounted, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import {
  AlertOctagon,
  Camera,
  Cpu,
  Focus,
  Gem,
  Home,
  Laptop,
  MonitorPlay,
  PanelRightClose,
  Radio,
  RotateCw,
  Search,
  Settings2,
  SlidersHorizontal,
  Square,
  Wifi,
  WifiOff,
  X,
  Video,
} from 'lucide-vue-next'
import VisionWorkspace from './components/VisionWorkspace.vue'
import CameraStream from './components/CameraStream.vue'
import UsbDiagnostics from './components/UsbDiagnostics.vue'
import GraspWorkspace from './components/GraspWorkspace.vue'
import JadeWorkspace from './components/jade/JadeWorkspace.vue'
import MechanicalWorkspace from './components/MechanicalWorkspace.vue'
import ColorSortWorkspace from './components/ColorSortWorkspace.vue'
import { usesContestStones, type TableConfig } from './services/colorSort'
import DigitalTwinViewport from './components/DigitalTwinViewport.vue'
import ControlSidebar from './components/ControlSidebar.vue'
import TelemetryDock from './components/TelemetryDock.vue'
import ServoControls from './components/ServoControls.vue'
import FirmwareControls from './components/FirmwareControls.vue'
import BottomAnalyticsDrawer from './components/BottomAnalyticsDrawer.vue'
import { useArmSwitch } from './services/armSwitch'
import { useLeaderPreflight } from './services/leaderPreflight'
import { StudioRequestError, setFollowerSession, studioApi, useLogSocket, useTelemetrySocket } from './services/studioApi'
import {
  axisValue,
  CAMERA_LABELS,
  canDriveFollower,
  firmwareModes,
  isFactoryControl,
  isIndependentFollow,
  supportsLeaderPreview,
  v1Firmware,
  type ArmConnection,
  type CameraName,
  type PortProbeResult,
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
  type TcpPose,
  type TelemetrySnapshot,
  type LocalDataset,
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
const yamlConfig = ref<HardwareYamlConfig>({
  follower_port: '',
  leader_port: '',
  front_cam: '0',
  wrist_cam: '1',
  fps: 30,
})
const id2MaxLimit = ref(4095)
const openGripperVal = ref(1550)
const datasets = ref<LocalDataset[]>([])
const sidebar = ref<InstanceType<typeof ControlSidebar>>()
const openTable = shallowRef<TableConfig|null>(null)
const sortingTools = ref(false)
const trainingMode = ref<'policy' | 'jade'>('policy')
const jadeBusy = ref(false)
const autoAnnotationRequest = ref(0)
const pickBusy = ref(false)
const sortBusy = ref(false)
function rememberDataset(dataset: LocalDataset) {
  datasets.value = [dataset, ...datasets.value.filter(d => d.repo_id !== dataset.repo_id)]
}
function configureTraining(dataset: LocalDataset) {
  rememberDataset(dataset)
  sidebar.value?.selectPickDataset(dataset)
  trainingMode.value = 'policy'
  navigate('training')
}
function previewTraining(config: { repo_id: string; fps: number }) {
  sidebar.value?.previewPickDataset(config)
  trainingMode.value = 'policy'
  navigate('training')
}
function openJade() {
  trainingMode.value = 'jade'
  navigate('training')
}
const jobStatus = ref<JobStatus>({ running: false, kind: '', pid: null })
const logs = ref<LogEntry[]>([])

// Ghost preview jog state
const ghostMode = ref<'preview' | 'live'>('preview')
const ghostTicks = ref<number[]>([...referenceTicks])
const ghostDirty = ref(false)
const busy = ref(false)
const firmware = computed(() => v1Firmware(telemetry.value))
watch(() => firmware.value?.session, setFollowerSession, { immediate: true, flush: 'sync' })
const probing = ref(false)
const probeResult = shallowRef<PortProbeResult>()
const probeNotice = ref('')
// undefined = no scan yet. A failed or ambiguous scan deliberately clears the
// connection target instead of falling back to the previous USB assignment.
const selectedPorts = shallowRef<ArmConnection | null>()
const connection = computed<ArmConnection | null>(() => {
  const snap = telemetry.value
  if (!snap.follower_connected && selectedPorts.value !== undefined) {
    return selectedPorts.value
  }
  return {
    follower_port: snap.follower_port,
    leader_port: snap.leader_port,
  }
})
const pulseError = ref(false)
const pairedMac = ref('')
const pairingBusy = ref(false)
const pairingState = ref<'loading' | 'ready' | 'invalid' | 'offline'>('loading')
const pairingLoaded = computed(() => pairingState.value === 'ready')
const pairingError = computed(() => {
  if (pairingState.value === 'invalid') return '无法读取原配对。可在设置中重新核对并保存。'
  return pairingState.value === 'offline' ? '无法读取配对记录。' : ''
})
const arm = useArmSwitch(ticks => {
  ghostMode.value = 'preview'
  ghostDirty.value = false
  ghostTicks.value = [...ticks]
}, requestStop)
const { progress: switching, failure: switchFailure } = arm

const question = shallowRef<{ text: string; title: string; action: string; resolve: (answer: boolean) => void }>()

// A native confirm pauses the renderer and starves the UI keepalive. The
// top-bar stop button must also stay usable while a V1 confirmation is open.
function confirmControl(text: string, action = '确认继续', title = '确认操作'): Promise<boolean> {
  if (question.value) return Promise.resolve(false)
  return new Promise((resolve) => { question.value = { text, title, action, resolve } })
}
function answerControl(accepted: boolean) {
  question.value?.resolve(accepted)
  question.value = undefined
}

// 断开串口或遥测超时时冻结并保留最后的实机姿态。
const hasLastRealPose = ref(false)
const lastRealTicks = ref<number[]>([...referenceTicks])
const lastRealUrdfJoints = ref<Record<string, number>>({})
const lastRealTcp = ref<TcpPose>({ x_mm: 0, y_mm: 0, z_mm: 0, roll_deg: 0, pitch_deg: 0, yaw_deg: 0 })

function captureRealPose(snap: TelemetrySnapshot) {
  // The gateway also timestamps its initial, synthetic pose before any hardware read.
  if (!v1Firmware(snap) || snap.telemetry_stale) return
  const hasJoints = snap.urdf_joints && Object.keys(snap.urdf_joints).length > 0
  const hasTicks = snap.follower_ticks?.length === 6
  if (!hasJoints || !hasTicks) return
  hasLastRealPose.value = true
  lastRealTicks.value = [...snap.follower_ticks]
  lastRealUrdfJoints.value = { ...snap.urdf_joints }
  if (snap.tcp) lastRealTcp.value = { ...snap.tcp }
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
  arm.receive(snap)
  void pulseFromFrame(snap)
  if (snap.job) jobStatus.value = snap.job
  captureRealPose(snap)
  if (snap.follower_connected && !snap.telemetry_stale && !ghostDirty.value && snap.follower_ticks?.length === 6) {
    if (snap.follower_ticks.some((v, i) => ghostTicks.value[i] !== v)) ghostTicks.value = [...snap.follower_ticks]
  }
})

function pushLog(entry: LogEntry) {
  logs.value.push(entry)
  if (logs.value.length > 400) logs.value.shift()
}
function showDemoLog(message: string) {
  pushLog({ id: -Date.now(), ts: new Date().toLocaleTimeString(), level: 'info', message })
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

let hardwareSaved = false
async function saveHardware(p: Parameters<typeof studioApi.saveHardwareConfig>[0]) {
  await runAction(async () => {
    const saved = await studioApi.saveHardwareConfig(p)
    // A window refreshed before the gateway restarts may still be on the old API.
    const yaml = saved.yaml ?? (await studioApi.health()).yaml
    if (connection.value && (yamlConfig.value.follower_port !== yaml.follower_port ||
        yamlConfig.value.leader_port !== yaml.leader_port)) {
      selectedPorts.value = { follower_port: yaml.follower_port, leader_port: yaml.leader_port }
      probeResult.value = undefined
      probeNotice.value = ''
    }
    hardwareSaved = true
    yamlConfig.value = yaml
    id2MaxLimit.value = saved.joint_limits[1][1]
    openGripperVal.value = saved.open_gripper
    if (yaml.front_cam !== String(Number(p.front_cam)) || yaml.wrist_cam !== String(Number(p.wrist_cam))) {
      throw new Error('摄像头 ID 回读与设置不一致，请检查硬件配置')
    }
    notify(`已保存硬件配置与软限位 · 全局 ${yaml.front_cam} · 夹爪 ${yaml.wrist_cam}`, 'ok')
  })
}

async function refreshInitialState() {
  const initialYaml = yamlConfig.value
  try {
    const h = await studioApi.health()
    openTable.value = h.sort_table ?? (h.scene_type === 'open_table' ? h.scene_preview ?? null : null)
    if (!wsConnected.value || !lastSeen.value) {
      telemetry.value = h.telemetry
      jobStatus.value = h.job
    }
    bins.value = Object.values(h.sorting_config?.bins ?? {})
    backendUrl.value = h.sorting_config?.backend_url ?? ''
    if (!hardwareSaved) {
      // USB probing can update the ports before the initial health request completes.
      yamlConfig.value = yamlConfig.value === initialYaml ? h.yaml : {
        ...h.yaml, follower_port: yamlConfig.value.follower_port, leader_port: yamlConfig.value.leader_port,
      }
      if (h.sorting_config?.joint_limits?.[1]?.[1]) {
        id2MaxLimit.value = h.sorting_config.joint_limits[1][1]
      }
      if (typeof h.sorting_config?.open_gripper === 'number') {
        openGripperVal.value = h.sorting_config.open_gripper
      }
    }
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
    captureRealPose(h.telemetry)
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

async function handleConnect(connectLeader = false, manual?: ArmConnection) {
  if (!canProbe.value) return
  const target = manual ?? connection.value
  if (!target) return
  const p = { ...target, follower_port: target.follower_port.trim(), leader_port: target.leader_port.trim() }
  if (!p.follower_port || (connectLeader && !p.leader_port) || p.follower_port.toUpperCase() === p.leader_port.toUpperCase()) {
    notify('请检查主从串口，两个端口不能相同', 'warn')
    return
  }
  ghostMode.value = 'preview'
  await runAction(async () => {
    const snap = await studioApi.connect({ ...p, connect_leader: connectLeader })
    const board = v1Firmware(snap)
    if (!board) throw new Error('无法识别从臂，请核对串口')
    if (firmware.value && firmware.value.session !== board.session) throw new Error('从臂连接已变化，请核对当前会话')
    selectedPorts.value = p
    if (manual) {
      probeResult.value = undefined
      probeNotice.value = ''
    }
    // Use the socket for controller identity. The HTTP response has no page token.
    switchFailure.value = ''
    if (!firmware.value) syncSample(snap)
    navigate('control')
    if (board.mode === 'idle') await arm.prepareComputer(board.session, 'idle')
  }, `从臂 ${p.follower_port} 已连接`)
}

async function handleDisconnect() {
  const board = firmware.value
  const independent = isIndependentFollow(board)
  const message = independent
    ? '断开串口不会停止跟随。断开后工控台无法急停。要先结束跟随，请取消并点「只停止跟随」。'
    : isFactoryControl(board) ? '断开后从臂继续由原厂控制。'
    : '断开时会请求从臂锁定。请现场确认机械臂已停止。再次连接前需要先解除工控台的急停。'
  if (board && !await confirmControl(message, '断开连接')) return
  if (board?.session !== firmware.value?.session) return
  await runAction(async () => {
    telemetry.value = await studioApi.disconnect()
  }, independent ? '已断开串口 · 主从跟随仍在运行' : '已断开并释放串口')
}

async function loadPairing() {
  if (pairingBusy.value) return
  pairingBusy.value = true
  try {
    pairedMac.value = (await studioApi.pairing()).mac
    pairingState.value = 'ready'
  } catch (err) {
    pairedMac.value = ''
    pairingState.value = err instanceof StudioRequestError && err.status === 409 ? 'invalid' : 'offline'
  } finally {
    pairingBusy.value = false
  }
}

async function savePairing(mac: string) {
  if (!canPair.value) return
  if (!pairingLoaded.value && !await confirmControl('原配对记录无法读取。请核实新主臂无线地址，确认后将替换本机记录。', '确认替换配对')) return
  if (!canPair.value) return
  pairingBusy.value = true
  try {
    pairedMac.value = (await studioApi.savePairing(mac)).mac
    pairingState.value = 'ready'
    notify('已保存主臂配对，换 USB 接口后也可继续使用。')
  } catch (err) {
    notify(err instanceof Error ? err.message : String(err), 'err')
  } finally {
    pairingBusy.value = false
  }
}

async function unlock() {
  const board = firmware.value
  if (board?.mode !== 'locked' || firmwareBlocked.value) return
  const confirmed = isFactoryControl(board)
    ? await confirmControl('请先停止原厂操作，确认机械臂已静止。接管后进入电脑控制，不自动上电。', '确认接管', '由工控台接管')
    : await confirmControl('请确认机械臂已经静止，急停原因已排除。解锁后不会自动上电或恢复之前的动作。', '确认解锁', '解除从臂锁定')
  if (!confirmed) return
  if (firmwareBlocked.value || firmware.value?.session !== board.session) return
  await runAction(async () => {
    const reply = await studioApi.controlFollower('unlock', board.session)
    const unlocked = v1Firmware(reply)
    if (unlocked?.mode !== 'idle' || reply.estop || stopPending.value) throw new Error('从臂未确认解锁，请检查设备。')
    switchFailure.value = ''
    await arm.prepareComputer(unlocked.session, 'idle')
  })
}

async function previewLeader() {
  const start = firmware.value
  if (!start || !canPreviewLeader.value) return
  if (toast.value?.kind === 'ok') toast.value = null
  ghostMode.value = 'preview'
  await runAction(() => arm.previewLeader(start, pairedMac.value))
}

async function changeControl(follow: boolean) {
  const start = firmware.value
  if (!start || (follow ? !canFollow.value : firmwareBlocked.value || start.mode !== 'following')) return
  // A quick retry can otherwise leave the previous mode's success message on screen.
  if (toast.value?.kind === 'ok') toast.value = null
  ghostMode.value = 'preview'
  const drained = start.mode === 'listening' && monitor.drain()
  await runAction(async () => {
    if (drained) {
      await drained
      if (!inControl.value || document.hidden || stopPending.value || !previewing.value || !firmware.value?.fresh) return
    }
    await arm.switchMode(start, follow ? pairedMac.value : undefined)
  })
}

async function stopFollowing() {
  const start = firmware.value
  if (!start || !['following', 'listening'].includes(start.mode) || firmwareBlocked.value) return
  const drained = start.mode === 'listening' && monitor.drain()
  await runAction(async () => {
    if (drained) await drained
    const session = await arm.prepareComputer(start.session, start.mode, start.authorized)
    // A radio read may still be draining after stopping. Only sync from the new session.
    await new Promise(resolve => window.setTimeout(resolve, 80))
    if (stopPending.value) throw new Error('正在急停，已取消位置同步。')
    arm.requireFrame(session, 'pc', false)
    const sample = await studioApi.readPosition()
    arm.requireFrame(session, 'pc', false)
    if (v1Firmware(sample)?.session !== session || sample.telemetry_stale || sample.follower_ticks?.length !== 6)
      throw new Error('已停止跟随，位置未更新。请点「读取位置」后再操作。')
    syncSample({ ...telemetry.value, ...sample })
    switchFailure.value = ''
  }, '已返回电脑控制。如需操作实机，请重新上电。')
}

const stopPending = ref(false)
async function handleEstopToggle() {
  answerControl(false)
  arm.cancelForStop()
  if (telemetry.value.estop && !telemetry.value.follower_connected) {
    if (!await confirmControl('请确认机械臂已静止。解除工控台急停后可以重新连接，从臂仍需单独解锁。', '允许重新连接')) return
    await runAction(async () => { telemetry.value = await studioApi.resetEstop() }, '现在可以重新连接从臂，旧任务不会恢复')
  } else {
    await requestStop()
  }
}

async function requestStop() {
  try {
    stopPending.value = true
    ghostMode.value = 'preview'
    telemetry.value = await studioApi.estop()
    stopPending.value = false
    notify(
      firmware.value
        ? firmware.value.mode === 'locked'
          ? '从臂已锁定，请现场确认机械臂已停止'
          : '从臂未确认急停，请现场检查并重发急停'
        : '工控台已急停，从臂状态未确认，请现场检查',
      'err',
    )
  } catch (err) {
    // Do not renew V1 after a lost E1 response. Keep the emergency button
    // usable until telemetry confirms the lock or a retry succeeds.
    stopPending.value = !!firmware.value && !telemetry.value.estop
    notify(stopPending.value ? '急停请求未确认，请重发急停并现场检查' : String(err), 'err')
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
  ghostMode.value = 'preview'
  handleSyncGhostToReal()
}

function handleReadPosition() {
  if (!canRead.value) return
  runAction(async () => {
    const sample = await studioApi.readPosition()
    if (telemetry.value.follower_port !== sample.follower_port || !connected.value ||
        firmware.value?.session !== v1Firmware(sample)?.session || stopPending.value) {
      throw new Error('连接已变化，请重新读取位置')
    }
    syncSample({ ...telemetry.value, ...sample, estop: telemetry.value.estop || sample.estop })
  }, '已读取从臂六轴位置并同步预演')
}

async function handleTorque(enable: boolean) {
  const board = firmware.value
  if (!board || (enable ? !canPower.value : !canRelease.value)) return
  if (enable) {
    if (!await confirmControl('六个关节将同时请求上电。请确认机械臂放稳，周围无人接触。上电后滑块仍是 3D 预演。', '确认上电', '给从臂全部上电')) return
  } else if (!await confirmControl('全部掉电后机械臂可能下落。请先托住机械臂，确认托稳后再继续。', '已托稳，确认掉电', '给从臂全部掉电')) return
  if (board.session !== firmware.value?.session || (enable ? !canPower.value : !canRelease.value)) return
  ghostMode.value = 'preview'
  runAction(async () => {
    const session = enable && board.mode === 'idle' ? await arm.prepareComputer(board.session, 'idle') : board.session
    if (stopPending.value || !connected.value) throw new Error('连接已变化，操作已取消。')
    const token = enable ? arm.requireFrame(session, 'pc', false).pulse_token : undefined
    await studioApi.setTorque(enable, session, token)
    switchFailure.value = ''
  }, enable ? '已请求全部上电 · 硬件未确认' : '已请求全部掉电 · 硬件未确认')
}

async function handleApplyGhostToRobot() {
  if (!canJog.value || ghostMode.value !== 'preview' || !ghostDirty.value) return
  await runAction(async () => {
    await studioApi.jogTo(ghostTicks.value, 0.8)
    ghostDirty.value = false
  }, '已发送实机动作，请核对从臂位置')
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
  if (!await confirmControl(
    '打开串口可能复位控制板。请稳放两臂、断开舵机电源，保留 USB 连接并退出占用串口的软件。\n\n' +
    '请确认接入的 CH340 都是 NexArm（最多两台）。工控台会监听串口，必要时逐台查询状态。\n\n' +
    '只识别到从臂时可单独连接。主从臂都确认后才保存端口，不会自动连接。', '确认并探测', '智能探测串口',
  ) || !canProbe.value) return
  selectedPorts.value = null
  probeResult.value = undefined
  probeNotice.value = ''
  probing.value = true
  try {
    const res = await studioApi.probePorts({ confirmed_nexarm_only: true })
    if (telemetry.value.estop || telemetry.value.state !== 'DISCONNECTED' || telemetry.value.sync_mode !== 'unknown') {
      throw new Error('探测期间连接或急停状态已变化，请重新核对串口。')
    }
    probeResult.value = res
    const f = res.follower_port?.trim() ?? ''
    const l = res.leader_port?.trim() ?? ''
    const unsupported = res.ports.find(row => row.role === 'unsupported' || row.firmware === 'factory')
    if (unsupported) {
      throw new Error(`${unsupported.port} · 设备不兼容，请核对从臂和端口。`)
    }
    if (res.ports.filter(row => row.role === 'follower' && row.firmware === 'v1').length > 1) {
      throw new Error('识别到多台从臂。请核对串口，在「高级 · 手动连接」中选择要连接的从臂。')
    }
    if (res.ambiguous || (f && f.toUpperCase() === l.toUpperCase())) {
      throw new Error('未能唯一识别串口。请检查下方各端口的识别结果。')
    }
    if (!f || res.follower_firmware !== 'v1') {
      throw new Error(res.ports.length ? '未识别出兼容的从臂，请核对下方各端口的识别结果。' : '没有找到候选串口，请检查两臂的 USB 连接和驱动。')
    }
    selectedPorts.value = { follower_port: f, leader_port: l }
    if (res.synced && l) yamlConfig.value = { ...yamlConfig.value, follower_port: f, leader_port: l }
    probeNotice.value = res.synced && l
      ? `从臂 ${f} · 主臂 ${l} · 配置已同步`
      : `已识别从臂 ${f}，可单独连接。未确认主臂，保留原配置。`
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
  { id: 'pick', label: '抓取示教', title: '抓取示教', icon: Video },
  { id: 'training', label: '训练', title: '模型训练', icon: Cpu },
  { id: 'vision', label: '判类', title: '原石视觉判类', icon: Camera },
  { id: 'sorting', label: '分拣', title: '按颜色抓放', icon: Gem },
  { id: 'calibration', label: '标定', title: '设备标定', icon: Focus },
  { id: 'settings', label: '设置', title: '系统设置', icon: Settings2 },
] as const
const workspace = ref<Workspace>('control')
const showUsb = ref(false)
const mechanical = ref(false)
const measuring = computed(() => mechanical.value && workspace.value === 'calibration' && !presenting.value)
const sorting = computed(() => workspace.value === 'sorting' && !presenting.value)
const training = computed(() => workspace.value === 'training' && !presenting.value)
const jade = computed(() => training.value && trainingMode.value === 'jade')
const trainingBlock = computed(() => {
  if (sortBusy.value) return '分拣中，请先结束本轮抓放。'
  if (pickBusy.value) return '请先结束抓取示教。'
  if (jobStatus.value.running) return '请先结束当前任务。'
  if (telemetry.value.estop || !['IDLE_MONITOR', 'DISCONNECTED'].includes(telemetry.value.state) ||
      (firmware.value && !['idle', 'pc'].includes(firmware.value.mode)) ||
      busy.value || probing.value || stopPending.value || pairingBusy.value || telemetry.value.handover_pending) {
    return '请等待设备空闲后再操作。'
  }
  return ''
})
const current = computed(() => modules.find((m) => m.id === workspace.value)!)
const bins = ref<SortingBin[]>([])
const backendUrl = ref('')
const panel = ref(true)
const presenting = ref(false)
const pip = ref<CameraName | ''>('')
const selection = ref(-1)
const fps = ref(0)
const scrollPanel = ref<HTMLElement>()
const waiting = ref(true)
const timedOut = ref(false)
const lastSeen = ref(0)
let watchdog = 0
const connected = computed(
  () => wsConnected.value && !timedOut.value && !!lastSeen.value && !!firmware.value,
)
const fresh = computed(() => connected.value && !telemetry.value.telemetry_stale)
const firmwareBlocked = computed(() =>
  !connected.value || busy.value || sortBusy.value || pairingBusy.value || stopPending.value || !!question.value || jobStatus.value.running ||
  !!telemetry.value.handover_pending || telemetry.value.pulse_owner === false ||
  !['IDLE_MONITOR', 'ESTOP'].includes(telemetry.value.state) ||
  returnWorking.value || !!returnPending.value ||
  (!!firmware.value && telemetry.value.estop && firmware.value.mode !== 'locked'),
)
const canMove = computed(() =>
  fresh.value && !busy.value && !pickBusy.value && !sortBusy.value && !question.value && !stopPending.value && !jobStatus.value.running &&
  !telemetry.value.handover_pending && !returnWorking.value && !returnPending.value &&
  canDriveFollower(telemetry.value),
)
const canJog = computed(
  () =>
    canMove.value && ['IDLE_MONITOR', 'JOG_CONTROL'].includes(telemetry.value.state) && panel.value && !presenting.value && workspace.value === 'control',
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
const canPair = computed(() => (pairingLoaded.value || pairingState.value === 'invalid') && !pairingBusy.value && wsConnected.value && !timedOut.value &&
  !busy.value && !probing.value && !stopPending.value && !question.value && !jobStatus.value.running &&
  !returnWorking.value && !returnPending.value && !telemetry.value.handover_pending &&
  ['DISCONNECTED', 'IDLE_MONITOR', 'ESTOP'].includes(telemetry.value.state) &&
  (!telemetry.value.follower_connected || (!!firmware.value && !firmware.value.authorized &&
    ['pc', 'idle', 'locked'].includes(firmware.value.mode))))
const previewing = computed(() => {
  const board = firmware.value
  return board?.mode === 'listening' && !board.authorized && supportsLeaderPreview(board) &&
    board.session === arm.previewSession.value
})
const radioAvailable = computed(() => !firmwareBlocked.value && fresh.value && !!pairedMac.value &&
  pairingLoaded.value && !pulseError.value && !!(firmware.value?.radio_ready || firmware.value?.autonomous_follow) &&
  !telemetry.value.estop && telemetry.value.pulse_owner === true && !!telemetry.value.pulse_token)
const monitor = useLeaderPreflight(() =>
  previewing.value && inControl.value && radioAvailable.value && firmware.value?.fresh
    ? firmware.value.session : undefined, arm.checkTarget)
const { result: preflight, issue: preflightIssue } = monitor
const canFollow = computed(() => radioAvailable.value && !!firmware.value &&
  (['pc', 'idle'].includes(firmware.value.mode) ||
    (previewing.value && preflight.value?.ok === true && preflight.value.session === firmware.value.session)))
const canPreviewLeader = computed(() => canFollow.value && !!firmware.value && supportsLeaderPreview(firmware.value) &&
  !firmware.value.authorized && ['pc', 'idle'].includes(firmware.value.mode))

const modeLabel = computed(() => {
  const board = firmware.value
  if (!connected.value || !board) return '状态未确认'
  if (stopPending.value) return '急停待确认'
  if (isFactoryControl(board)) return '原厂控制 · 工控台未接管'
  if (board.mode === 'following' && board.aligning) return '正在平滑对齐'
  if (switching.value && !['locked', 'unknown'].includes(board.mode)) return '正在切换'
  if (previewing.value) return board.direct_follow ? '主臂位置预览' : '主臂预检'
  if (board.mode === 'pc' && !board.authorized) return '电脑控制 · 待上电'
  return firmwareModes[board.mode]
})
function describe(title: string, note: string, tone: 'normal' | 'attention' | 'danger' | 'ready' = 'normal') {
  return { title, note, tone }
}
// An abort acknowledgement can arrive after the actual failure. Keep both
// channels' diagnostics, using the cancellation text only as a fallback.
function switchDetail(primary: string, secondary: string, fallback = '') {
  const messages = [...new Set([primary, secondary].map(s => s?.trim().replace(/[。！]+$/, '')).filter(Boolean))]
  const details = messages.filter(s => s !== '已取消切换，请核对当前控制方式' && s !== '切换已中止，请核对从臂状态')
  return details.join('。') || fallback || messages[0] || ''
}
const controlState = computed(() => {
  const snap = telemetry.value
  const board = firmware.value
  if (waiting.value) return describe('正在连接工控台', '收到实时数据后即可连接从臂。')
  if (!wsConnected.value || timedOut.value) return describe('正在重连工控台', '从臂状态未确认，请现场检查。重连不会重复执行上次操作。', 'attention')
  if (!board) {
    if (snap.follower_connected) return describe('无法识别从臂', '请在设置中断开并重新连接。', 'attention')
    if (snap.estop) return describe('工控台已急停', '检查设备后点「允许重新连接」，再连接从臂。', 'attention')
    return describe('还没有连接从臂', connection.value?.follower_port
      ? '请点顶栏「连接从臂」。如果换过 USB 接口，请先点「智能探测」。'
      : '请点顶栏「智能探测」，或在设置中手动选择端口。')
  }
  if (isFactoryControl(board) && !stopPending.value && !snap.estop) {
    return describe(modeLabel.value, snap.error || '连接未切换控制方式。需要用工控台操作时，请先接管。')
  }
  if (board.mode === 'unknown' || stopPending.value || board.mode === 'locked' || snap.estop) {
    const fault = ({ 2: '无线模块未就绪', 4: '两臂姿态差距过大', 5: '通信超时', 6: '数据异常', 7: '通信异常' } as Record<number,string>)[board.fault]
    const detail = switchDetail(snap.error, switchFailure.value, fault)
    if (board.mode === 'unknown' || stopPending.value) {
      return describe('急停未确认', '请现场确认机械臂是否静止，检查连接并重发急停。' + detail, 'danger')
    }
    return describe('从臂已锁定', (detail ? detail + '。' : '') + '请先确认机械臂已静止、急停原因已排除。', 'attention')
  }
  if (switching.value) return describe(switching.value, '请保持主臂稳定、页面在线。需要中止时请按急停。')
  if (snap.handover_pending) return describe('正在切换控制方式', '请等待切换完成，不要重复操作。')
  if (snap.pulse_owner === false) return describe('其他窗口正在控制', '请回到原来的控制窗口操作。', 'attention')
  if (pulseError.value && board.authorized && !isIndependentFollow(board)) return describe('连接不稳定', '请检查网关连接，并确认从臂状态。', 'attention')
  if (board.mode === 'following') {
    if (isIndependentFollow(board) && !fresh.value) {
      return describe('从臂状态未更新', '主从跟随可能仍在运行。请检查供电和连接。', 'attention')
    }
    if (board.direct_follow && !board.gradual_supported && !board.fresh) {
      return describe('等待主臂信号', '主从控制仍然开启，信号恢复后会立即跟随。', 'attention')
    }
    if (!fresh.value) return describe(modeLabel.value, '从臂位置未更新。请先停止跟随，检查供电和连接。', 'attention')
    if (board.aligning) return describe(modeLabel.value, '请保持主臂稳定，等对齐完成后再移动。' +
      (board.direct_follow ? '' : '夹爪会单独限速。'))
    return describe(modeLabel.value, '切回电脑会同步当前位置、重新请求上电，滑块回到预演。', 'ready')
  }
  if (board.mode === 'verifying') return describe(modeLabel.value, '正在读取两臂位置，请保持主臂稳定。')
  if (previewing.value) {
    const label = board.direct_follow ? '主臂位置预览' : '主臂预检'
    if (!board.fresh) return describe(label + ' · 等待信号', '请检查配对主臂的供电和无线连接。', 'attention')
    if (!fresh.value) return describe(label + ' · 等待从臂', '从臂位置未更新，请检查供电和连接。', 'attention')
    if (preflightIssue.value) return describe(label + '暂停', preflightIssue.value, 'attention')
    const report = preflight.value
    if (board.direct_follow) {
      if (report?.stage !== 'direct') return describe(label, '正在读取两臂位置，不请求上电或跟随。')
      return describe(label, board.gradual_supported
        ? '仅显示位置。点「主从控制」将上电、渐进对齐并跟随。'
        : '仅显示位置。点「主从控制」将上电并直接跟随。')
    }
    if (!report) return describe('正在预检主臂目标', '仅检查姿态和路径，不请求上电或跟随。')
    if (!report.ok) {
      const title = report.stage === 'start' ? '从臂起姿需调整'
        : report.stage === 'target' ? '主臂目标需调整'
        : report.stage === 'path' ? '接管路径未通过' : '主臂预检 · 调整姿态'
      return describe(title, report.message, 'attention')
    }
    return describe('主臂预检通过', (report.unfolding ? '接管时将渐进展开。' : '') +
      '保持主臂稳定，点「主从控制」后重新检查、上电并跟随。', 'ready')
  }
  if (board.mode === 'listening') {
    const detail = switchDetail(switchFailure.value, snap.error)
    return describe('未开始跟随', detail || '本次切换未完成，请返回电脑控制后重试。', 'attention')
  }
  if (!fresh.value) return describe('从臂位置未更新', '请检查舵机供电和连接，再点「读取位置」。', 'attention')
  if (jobStatus.value.running) return describe('有任务正在运行', '请等任务结束或先停止任务，再切换控制方式。')
  if (returnWorking.value || returnPending.value) return describe('正在规划或执行动作', '请等待完成或先取消当前操作。')
  if (snap.demo_following) return describe('抓取示教中', '回到「抓取示教」停止采集。')
  if (snap.state === 'TELEOP_RECORD') return describe('抓取示教中', '回到「抓取示教」停止采集。')
  if (pickBusy.value) return describe('正在抓取示教', '请回到「抓取示教」结束当前跟随。')
  if (sortBusy.value) return describe('正在按颜色分拣', '请回到「分拣」查看进度或停止任务。')
  if (snap.state === 'TRAJ_PLAYBACK') return describe('正在回放轨迹', '请先结束回放，再切换控制方式。')
  if (snap.state !== 'IDLE_MONITOR') return describe('正在执行动作', '请等待动作完成后再切换控制方式。')
  if (busy.value) return describe('正在处理，请稍候', '正在等待从臂回复。')
  if (switchFailure.value) return describe('切换未完成', switchFailure.value + ' 请核对当前状态后重新操作。', 'attention')
  const pairingTip = !pairedMac.value ? '请先在设置中配对主臂。' : !board.radio_ready && !board.autonomous_follow ? '无线连接未就绪，请检查从臂。' : ''
  if (!snap.pulse_token) return describe('正在确认控制连接', '请等待从臂最新状态。若一直没有响应，请检查连接。')
  const followTip = '切到主从会请求上电并跟随。请清空工作区，保持主臂稳定。'
  if (board.mode === 'idle' || !board.authorized)
    return describe('电脑控制 · 待上电', pairingTip ? '电脑操作实机前请点「全部上电」。' + pairingTip : followTip)
  return describe('电脑控制 · 已请求上电', pairingTip || followTip, 'ready')
})
const poseDisabledReason = computed(() => controlState.value.note)
watch(fresh, (value) => {
  ghostDirty.value = false
  if (!value) {
    ghostTicks.value = hasLastRealPose.value ? [...lastRealTicks.value] : [...referenceTicks]
  } else {
    ghostTicks.value = [...telemetry.value.follower_ticks]
  }
})
const jobNames: Record<string, string> = {
  train: '训练',
  yolo_train: '玉石识别训练',
  jade_sorting: '视觉演练',
  check_backend: '后端检查',
  classify_once: '单次识别',
}

watch(panel, (open) => localStorage.setItem('studio.panel', open ? 'open' : 'closed'))
watch(wsConnected, (online) => {
  if (!online) {
    arm.clear()
    lastSeen.value = 0
    waiting.value = false
  }
})
watch([connected, () => firmware.value?.mode, () => firmware.value?.session, () => telemetry.value.estop], () => {
  if (telemetry.value.estop || !firmware.value) stopPending.value = false
  if (telemetry.value.estop) arm.cancelForStop()
  else if (!connected.value) arm.cancel()
  answerControl(false)
  ghostMode.value = 'preview'
  if (firmware.value) {
    handleSyncGhostToReal()
  }
})
watch([inControl, fresh, () => telemetry.value.estop], () => {
  if (!inControl.value || !fresh.value || telemetry.value.estop) ghostMode.value = 'preview'
})
function navigate(id: Workspace) {
  showUsb.value = false
  answerControl(false)
  if (id !== workspace.value) arm.cancel()
  workspace.value = id
  panel.value = true
  selection.value = -1
  if (scrollPanel.value) scrollPanel.value.scrollTop = 0
}
function previewMeasurement(ticks: number[]) {
  if (!measuring.value || !canOperate.value || pulseError.value) return
  if (ticks.length !== 6 || ticks.some((tick, i) => {
    const bounds = telemetry.value.joint_limits[i]
    return !Number.isInteger(tick) || !bounds || tick < bounds[0] || tick > bounds[1]
  })) {
    notify('测量基准超出当前关节范围，未载入。请核对设备和软限位。', 'err')
    return
  }
  ghostMode.value = 'preview'
  navigate('control')
  handleGhostTicksChange([...ticks])
  notify('已载入测量基准，仅更新 3D 预演。请先核对路径和周围空间。', 'ok')
}
function planReturn(destination: 'home' | 'high_home') {
  if (!canReturn.value) return
  if (!inControl.value) {
    presenting.value = false
    navigate('control')
  }
  ghostMode.value = 'preview'
  if (scrollPanel.value) scrollPanel.value.scrollTop = 0
  visionRef.value?.calculate(destination)
}
const returnPlan = computed(() => {
  const p = visionRef.value?.plan
  return p && p.destination !== 'photo' ? p : undefined
})
const returnExecutable = computed(() => Boolean(visionRef.value?.executable))
const returnWorking = computed(() => Boolean(visionRef.value?.working))
const returnPending = computed(() => String(visionRef.value?.pending ?? ''))
const canProbe = computed(() =>
  !busy.value && !probing.value && !stopPending.value && !telemetry.value.estop && wsConnected.value && !timedOut.value &&
  !jobStatus.value.running && !returnWorking.value && !returnPending.value && !question.value &&
  !telemetry.value.follower_connected && !telemetry.value.leader_connected &&
  telemetry.value.state === 'DISCONNECTED' && telemetry.value.sync_mode === 'unknown',
)
const canRead = computed(() =>
  connected.value && !busy.value && !sortBusy.value && !question.value && !stopPending.value && !jobStatus.value.running &&
  !telemetry.value.handover_pending &&
  !returnWorking.value && !returnPending.value &&
  !!firmware.value && !isFactoryControl(firmware.value) && !['unknown', 'verifying'].includes(firmware.value.mode) &&
  ['IDLE_MONITOR', 'ESTOP'].includes(telemetry.value.state),
)
const canOperate = computed(() => canRead.value && canMove.value && telemetry.value.state === 'IDLE_MONITOR')
const canReturn = computed(() =>
  canOperate.value && telemetry.value.torque_enabled && !pulseError.value && !switching.value &&
  !pairingBusy.value && !probing.value,
)
const canPower = computed(() =>
  !!firmware.value && canRead.value && fresh.value && !telemetry.value.estop && !firmware.value.authorized &&
  ['pc', 'idle'].includes(firmware.value.mode) && telemetry.value.pulse_owner !== false && !!telemetry.value.pulse_token,
)
const canRelease = computed(() =>
  canRead.value && (!firmware.value?.authorized || telemetry.value.pulse_owner !== false),
)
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
    notify('浏览器未开启全屏，已切换为窗口大屏', 'warn')
  }
}
function onFullscreenChange() {
  if (!document.fullscreenElement) presenting.value = false
}
function onKey(e: KeyboardEvent) {
  if (e.key === 'Escape') {
    if (showUsb.value && !question.value) {
      showUsb.value = false
      return
    }
    answerControl(false)
    presenting.value = false
  }
}
watch(presenting, (show) => {
  showUsb.value = false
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
  const board = v1Firmware(snap)
  if (!board || !connected.value || snap.estop || stopPending.value || board.mode === 'locked' ||
      board.mode === 'unknown' || isIndependentFollow(board) || snap.pulse_owner === false) return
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
  void loadPairing()
  window.addEventListener('pagehide', arm.cancel)
  refreshInitialState()
  document.addEventListener('fullscreenchange', onFullscreenChange)
  window.addEventListener('keydown', onKey)
  watchdog = window.setInterval(() => {
    if (performance.now() - lastSeen.value > 2000) {
      waiting.value = false
      timedOut.value = true
      arm.clear()
    }
  }, 500)
})
onBeforeUnmount(() => {
  arm.clear()
  window.removeEventListener('pagehide', arm.cancel)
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
        <button :class="wsConnected && !timedOut ? 'ok' : 'muted'" title="USB 设备诊断"
          class="px-0" data-testid="usb-toggle" :aria-expanded="showUsb" @click="showUsb = !showUsb">
          <component :is="wsConnected ? Wifi : WifiOff" />网关{{
            waiting ? '连接中' : !wsConnected ? '离线' : timedOut ? '超时' : '在线'
          }}<small>USB ▾</small>
        </button>
        <span :class="{ warn: connected && !fresh }"
          ><i class="led" :class="{ on: fresh }" /> 从臂 {{ connection?.follower_port || '待识别' }}
          {{ fresh ? '在线' : !connected ? '离线' : isFactoryControl(firmware) ? '未接管' : '数据过期' }}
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
          title="识别主从臂串口，打开端口可能复位控制板"
          @click="handleProbePorts"
        ><Search /> {{ probing ? '探测中…' : '智能探测' }}</button>
        <button
          v-if="firmware"
          :class="{ warn: telemetry.estop }"
          title="查看控制方式" data-testid="header-mode"
          @click="presenting = false; navigate('control')"
        ><Radio /> {{ modeLabel }}</button>
        <button
          v-else-if="!presenting && !telemetry.follower_connected"
          :disabled="!canProbe || !connection?.follower_port"
          data-testid="header-connect"
          :title="connection ? '连接从臂 · ' + connection.follower_port : '请先智能探测或在设置中手动连接'"
          @click="handleConnect()"
        ><Laptop /> {{ connection?.follower_port ? '连接从臂' : '等待识别' }}</button>
        <span v-else-if="telemetry.follower_connected" class="warn">未识别从臂</span>
        <button
          class="home-shortcut"
          data-testid="header-home"
          aria-label="回待命位"
          :disabled="!canReturn"
          :title="canReturn ? '规划返回待命位，确认后移动' : poseDisabledReason"
          @click="planReturn('home')"
        ><Home /><span>回待命位</span></button>
        <button :class="{ active: presenting }" @click="presenting = !presenting">
          <MonitorPlay />{{ presenting ? '退出全屏' : '全屏模式' }}
        </button>
        <button v-if="telemetry.estop && !telemetry.follower_connected" class="reset" :disabled="busy || jobStatus.running" @click="handleEstopToggle"><RotateCw />允许重新连接</button>
        <button v-else class="stop" data-testid="estop" @click="handleEstopToggle"><AlertOctagon />{{ firmware?.mode === 'unknown' || (stopPending && firmware) ? '重发急停' : '急停' }}</button>
      </div>
    </header>

    <main class="workspace" :inert="!!question">
      <nav v-show="!presenting" aria-label="工作模块">
        <button
          v-for="m in modules"
          :key="m.id"
          :data-testid="`nav-${m.id}`"
          :title="m.title"
          :aria-current="workspace === m.id ? 'page' : undefined"
          :class="{ active: workspace === m.id }"
          @click="navigate(m.id)"
        >
          <component :is="m.icon" />{{ m.label }}
        </button>
      </nav>
      <div class="stage" :class="{ measuring, sorting, training, jade }">
        <div v-if="training" class="training-bar">
          <h2><Cpu />模型训练</h2>
          <div class="segmented" role="group" aria-label="训练类型">
            <button data-testid="training-policy" :aria-pressed="!jade" :class="{ active: !jade }" @click="trainingMode = 'policy'">抓取策略 · LeRobot</button>
            <button data-testid="training-jade" :aria-pressed="jade" :class="{ active: jade }" @click="trainingMode = 'jade'"><Gem />玉石识别 · YOLO</button>
          </div>
          <small v-if="jade" class="ml-auto">{{printSpec(openTable)?.label??'开放桌面'}}　/　全景取料区　·　实例分割</small>
        </div>
        <JadeWorkspace
          :active="jade"
          :contest-table="usesContestStones(openTable) ? openTable : null"
          :auto-request="autoAnnotationRequest"
          :blocked="trainingBlock"
          :job="jobStatus"
          :logs="logs"
          :confirm-control="confirmControl"
          @job="jobStatus = $event"
          @busy="jadeBusy = $event"
          @notify="notify"
        />
        <ColorSortWorkspace
          :active="sorting"
          :calibration="calibration"
          @control="navigate('control')"
          :open-table="openTable"
          :panel="panel"
          :telemetry="telemetry"
          :can-operate="canOperate && !pulseError"
          :disabled-reason="poseDisabledReason"
          :locked="jobStatus.running || jadeBusy || busy || pickBusy || stopPending || probing || !!telemetry.handover_pending"
          :yaml="yamlConfig"
          :confirm-control="confirmControl"
          @busy="sortBusy = $event"
          @table="openTable=$event"
          @tools="sortingTools=$event"
          @show-panel="panel = true"
          @show-sorting="presenting = false; navigate('sorting')"
          @train-jade="openJade"
          @annotate-auto="autoAnnotationRequest++; openJade()"
          @notify="notify"
        />
        <MechanicalWorkspace
          :active="measuring"
          :panel="panel"
          :can-sample="canOperate && !pulseError"
          :jogging="telemetry.state === 'JOG_CONTROL'"
          :disabled-reason="poseDisabledReason"
          :session="firmware?.session"
          :confirm-control="confirmControl"
          @show-panel="panel = true"
          @control="navigate('control')"
          @preview="previewMeasurement"
          @notify="notify"
        />
        <GraspWorkspace
          :active="workspace === 'pick' && !presenting"
          :open-table="!!openTable"
          :panel="panel"
          :telemetry="telemetry"
          :fresh="fresh"
          :can-operate="canOperate && !pulseError"
          :job="jobStatus"
          :yaml="yamlConfig"
          :datasets="datasets"
          :confirm-control="confirmControl"
          @busy="pickBusy = $event"
          @show-panel="panel = true"
          @show-pick="presenting = false; navigate('pick')"
          @demo-log="showDemoLog"
          @preview-training="previewTraining"
          @saved="rememberDataset"
          @train="configureTraining"
          @notify="notify"
        />
        <VisionWorkspace
          ref="visionRef"
          :yaml="yamlConfig"
          :can-return="canReturn"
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
          :table="openTable"
          v-model:backend-url="backendUrl"
        >
          <DigitalTwinViewport
            :table="workspace === 'calibration' && !mechanical && !presenting ? null : openTable"
            :photo="photo"
            :plan="plan"
            @reviewed="reviewed"
            :telemetry="telemetry"
            :real-joints="displayUrdfJoints"
            :has-last-real-pose="hasLastRealPose"
            :reference="photo && sample && !hasLastRealPose ? sample : reference"
            :arm-visible="armVisible && workspace !== 'pick' && !measuring && !sorting"
            :fresh="fresh"
            :selected="inControl && fresh ? selection : -1"
            :presenting="presenting"
            :panel="panel"
            :live="fresh && ghostMode === 'live'"
            :ghost-urdf-joints="fresh ? ghostUrdfJoints : null"
            :ghost-active="fresh && ghostDirty && ghostMode === 'preview' && workspace === 'control'"
            :preview-trajectory="fresh && plan?.state === 'ready' && (photo || workspace === 'control')
              ? (plan.trajectory ?? null) : null"
            :lightbox-config="lightboxConfig"
            @fps="fps = $event"
            @toggle-present="toggleFullscreen"
            @show-panel="panel = true"
          />
        </VisionWorkspace>
        <UsbDiagnostics v-if="showUsb"
          :yaml="yamlConfig" :confirm-control="confirmControl"
          :locked="jobStatus.running || jadeBusy || busy || sortBusy || pickBusy || stopPending || probing || !!telemetry.handover_pending ||
            !['DISCONNECTED', 'IDLE_MONITOR', 'ESTOP'].includes(telemetry.state)"
          @close="showUsb = false" @notify="notify" />
        <div v-if="jobStatus.running && !jade" class="task-line">
          <Cpu />{{ jobNames[jobStatus.kind] || jobStatus.kind }} · PID {{ jobStatus.pid }}
          <button v-if="jobStatus.kind === 'yolo_train'" @click="openJade">查看进度</button>
          <button @click="runAction(() => studioApi.stopJob(), '已发送停止信号')"><Square />停止任务</button>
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
            <select v-model="pip" aria-label="画中画">
              <option value="">画中画关闭</option>
              <option value="front">{{ CAMERA_LABELS.front }}</option>
              <option value="wrist">{{ CAMERA_LABELS.wrist }}</option>
            </select>
            <CameraStream
              v-if="pip"
              :key="pip"
              :camera="pip"
              :yaml="yamlConfig"
              :wide-left="pip === 'front' && openTable?.camera?.wide_left === true"
              :share-view="pip === 'front'"
              alt="未获取到相机画面"
            />
          </div>
        </template>
      </div>
      <aside v-show="panel && !presenting && !jade" class="properties">
        <div class="panel-heading">
          <h2>{{ current.title }}</h2>
          <small v-if="workspace === 'control'">5 轴 + 夹爪</small>
          <button title="收起面板" @click="panel = false"><PanelRightClose /></button>
        </div>
        <div class="panel-scroll" :class="{ measuring }" ref="scrollPanel">
          <div id="vision-tools"></div>
          <div id="pick-tools"></div>
          <div id="sorting-tools"></div>
          <div v-if="workspace === 'calibration'">
            <div class="segmented mt-3">
              <button :class="{ active: !mechanical }" :aria-pressed="!mechanical" @click="mechanical = false">零位与灯箱</button>
              <button :class="{ active: mechanical }" :aria-pressed="mechanical" @click="mechanical = true">机械误差测量</button>
            </div>
            <p v-if="openTable && !mechanical" class="muted mt-3">此页预览灯箱。开放桌面请到「分拣 → 开放标定」设置。</p>
          </div>
          <div id="mechanical-tools"></div>
          <FirmwareControls
            v-if="workspace === 'control'"
            :board="firmware"
            :paired="!!pairedMac && pairingLoaded"
            :state="controlState"
            :disabled="firmwareBlocked"
            :switching="!!switching"
            :allow-follow="canFollow"
            :allow-preview="canPreviewLeader"
            :preflight="preflight"
            @preview="previewLeader"
            @unlock="unlock"
            @follow="changeControl(true)"
            @computer="changeControl(false)"
            @stop="stopFollowing"
            @settings="navigate('settings')"
          />
          <button v-if="pairingError && ['control', 'settings'].includes(workspace)"
                  class="warn" :disabled="pairingBusy" @click="loadPairing">{{ pairingError }} 点击重试</button>
          <ServoControls
            v-if="workspace === 'control'"
            :telemetry="telemetry"
            :fresh="fresh"
            :can-read="canRead"
            :can-operate="canReturn"
            :can-power="canPower"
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
          <ControlSidebar ref="sidebar" v-show="!(sorting && sortingTools)"
            :can-return="canReturn"
            @usb-diagnostics="showUsb = true"
            :paired-mac="pairedMac"
            :pairing-busy="pairingBusy"
            :can-pair="canPair"
            @save-pairing="savePairing"
            :connection="connection"
            :probe-result="probeResult"
            :probe-notice="probeNotice"
            :can-probe="canProbe"
            :probing="probing"
            :workspace="workspace"
            :fresh="fresh"
            :pose-disabled-reason="poseDisabledReason"
            :bins="bins"
            :backend-url="backendUrl"
            :telemetry="telemetry"
            :yaml-config="yamlConfig"
            :id2-max-limit="id2MaxLimit"
            :open-gripper-val="openGripperVal"
            :datasets="datasets"
            :job-status="jobStatus"
            :lightbox-config="lightboxConfig"
            :busy="busy || pickBusy || sortBusy || jadeBusy || probing || stopPending || !!question || pairingBusy || !!telemetry.handover_pending"
            :can-operate="canOperate"
            @plan-return="planReturn"
            @save-pose="(pose) => canOperate && runAction(() => studioApi.savePose(pose), `已保存当前实测位置为 ${pose}`)"
            @set-gripper="
              (act) => canOperate &&
                runAction(
                  () => studioApi.setGripper(act),
                  act === 'open' ? '已受理张开夹爪请求（异步执行中）' : '已受理合拢夹爪请求（异步执行中）',
                )
            "
            @test-arm="
              (p) => canOperate &&
                runAction(
                  () => studioApi.testArm(p.profile, p.include_base),
                  `已受理从臂分轴自检请求 (${p.profile === 'two_axis' ? '两轴排错' : p.include_base ? '6轴含底座' : '5轴不含底座'})`,
                )
            "
            @connect="handleConnect"
            @disconnect="handleDisconnect"
            @probe-ports="handleProbePorts"
            @save-hardware="saveHardware"
            @save-lightbox="handleSaveLightbox"
            @start-job="(p) => runAction(() => studioApi.startJob(p), `已启动${jobNames[p.kind]}`)"
          >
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
          </ControlSidebar>
        </div>
      </aside>
    </main>
    <BottomAnalyticsDrawer
      :compact="jade"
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
    <button v-if="toast" role="status" class="notice" :class="[toast.kind,{sorting,jade}]" @click="toast = null">
      {{ toast.text }}<X />
    </button>
    <div v-if="question" class="control-confirm" @click.self="answerControl(false)">
      <section role="dialog" aria-labelledby="operation-title" aria-describedby="operation-prompt">
        <div class="flex items-center justify-between">
          <h2 id="operation-title">{{ question.title }}</h2>
          <button data-testid="close-action" aria-label="关闭确认框" @click="answerControl(false)"><X /></button>
        </div>
        <p id="operation-prompt">{{ question.text }}</p>
        <div class="flex justify-end gap-2">
          <button data-testid="cancel-action" @click="answerControl(false)">取消</button>
          <button data-testid="confirm-action" class="confirm-action" @click="answerControl(true)">{{ question.action }}</button>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.notice.sorting { top: auto; bottom: 46px; }
.notice.jade { top: auto; bottom: 36px; max-width: 40vw; }
.training-bar, .training-bar h2 {
  display: flex;
  align-items: center;
  gap: 10px;
}
.training-bar {
  height: 52px;
  border-bottom: 1px solid var(--line);
  background: var(--panel);
  padding: 0 18px;
  gap: 22px;
  overflow: auto;
  white-space: nowrap;
}
.training-bar h2 { font-size: 16px; font-weight: 600; }
.training-bar .segmented { flex: none; }
.training-bar .segmented button { padding: 0 14px; }
.stage.training :deep(.vision-stage) { top: 52px; }
.stage.training .task-line { top: 64px; }
.stage.jade :deep(.vision-stage),
.stage.sorting :deep(.vision-stage),
.stage.measuring :deep(.vision-stage),
.panel-scroll.measuring > :deep(.tool-forms) {
  display: none;
}
@media (min-width: 720px) {
  .station .top-actions button.probe-action,
  .station .top-actions button[data-testid="header-mode"] { display: inline-flex; }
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
  width: min(420px, 94vw);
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
.control-confirm .confirm-action {
  background: #245dbf;
  color: white;
  border: 1px solid #4786e2;
  min-height: 36px;
}
.control-confirm .confirm-action:hover {
  background: #2c6dd7;
}
</style>
