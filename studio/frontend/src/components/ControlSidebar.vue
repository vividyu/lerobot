<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  Activity,
  BookmarkCheck,
  Eye,
  FlaskConical,
  Grip,
  Home,
  Play,
  Plug,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  Sparkles,
  Square,
  Unplug,
  Video,
} from 'lucide-vue-next'
import {
  canDriveFollower,
  DEFAULT_LIGHTBOX_CONFIG,
  type StudioJob,
  type HardwareYamlConfig,
  type Workspace,
  type SortingBin,
  type JobStatus,
  type LightboxConfig,
  type ArmConnection,
  type PortProbeItem,
  type PortProbeResult,
  type TelemetrySnapshot,
  type TrajectorySummary,
} from '../types/studio'

const props = defineProps<{
  connection: ArmConnection | null
  probeResult?: PortProbeResult
  probeNotice: string
  canProbe: boolean
  probing: boolean
  pairedMac: string
  pairingBusy: boolean
  canPair: boolean
  workspace: Workspace
  fresh: boolean
  poseDisabledReason: string
  bins: SortingBin[]
  backendUrl: string
  telemetry: TelemetrySnapshot
  trajectories: TrajectorySummary[]
  yamlConfig: HardwareYamlConfig
  id2MaxLimit: number
  openGripperVal: number
  datasets: { repo_id: string; root: string }[]
  jobStatus: JobStatus
  lightboxConfig: LightboxConfig
  busy: boolean
  returnWorking?: boolean
}>()

const emit = defineEmits<{
  (e: 'refresh-trajectories'): void
  (e: 'preview-trajectory', name: string): void
  (e: 'play-trajectory', payload: { name: string; reverse: boolean; speed: number; play_hz: number }): void
  (e: 'start-record', payload: { name: string; mode: 'teleop' | 'leader'; fps: number }): void
  (e: 'stop-record'): void
  (e: 'plan-return', destination: 'home' | 'high_home'): void
  (e: 'save-pose', pose: string): void
  (e: 'set-gripper', action: 'open' | 'close'): void
  (
    e: 'test-arm',
    payload: { profile: 'two_axis' | 'full'; include_base: boolean },
  ): void
  (e: 'connect', connectLeader: boolean, manual?: ArmConnection): void
  (e: 'disconnect'): void
  (e: 'probe-ports'): void
  (e: 'save-pairing', mac: string): void
  (
    e: 'save-hardware',
    payload: {
      follower_port: string
      leader_port: string
      front_cam: string
      wrist_cam: string
      fps: number
      id2_max_limit: number
      open_gripper: number
    },
  ): void
  (e: 'save-lightbox', payload: LightboxConfig): void
  (e: 'start-job', payload: StudioJob): void
}>()

// Motion / Trajectory state
const selectedTraj = ref('lightbox')
const playSpeed = ref(1.0)
const playHz = ref(100)
const recName = ref('lightbox')
const recMode = ref<'teleop' | 'leader'>('teleop')
const recFps = ref(60)
const selfTestProfile = ref<'two_axis' | 'full'>('two_axis')
const selfTestIncludeBase = ref(false)

// External jobs form state
const repoId = ref('local/nexarm_pick')
const trainPolicy = ref('act')
const trainSteps = ref(100000)
const trainBatch = ref(16)
const trainOutput = ref('outputs/train/nexarm_act')

// Keep edits separate from the last pairing confirmed by the server.
const pairingDraft = ref('')
const editingPairing = ref(false)
const confirmingPairing = ref(false)
const normalizedMac = computed(() => {
  const value = pairingDraft.value.trim().toUpperCase()
  if (!/^(?:[\dA-F]{12}|(?:[\dA-F]{2}:){5}[\dA-F]{2}|(?:[\dA-F]{2}-){5}[\dA-F]{2})$/.test(value)) return ''
  const hex = value.replace(/[:-]/g, '')
  if (hex === '000000000000' || (parseInt(hex.slice(0, 2), 16) & 1)) return ''
  return hex.match(/../g)!.join(':')
})
const pairingBlockedReason = computed(() => {
  if (props.canPair || props.pairingBusy) return ''
  const board = props.telemetry.firmware
  if (board && ['listening', 'verifying', 'following'].includes(board.mode)) {
    return '请在控制页退出主从控制后再配对。'
  }
  if (board?.authorized) return '请先托稳从臂，在控制页点击「全部掉电」。'
  if (props.probing) return '请等待串口探测结束。'
  if (props.jobStatus.running || props.busy) return '请等待当前操作结束。'
  return '请检查工控台连接，结束当前操作后再试。'
})
function resetPairing() {
  pairingDraft.value = ''
  confirmingPairing.value = false
  editingPairing.value = false
}
watch(() => props.pairedMac, resetPairing)
watch(() => props.workspace, resetPairing)
watch(() => props.canPair, allowed => {
  if (!allowed) confirmingPairing.value = false
})
function savePairing(confirmed = false) {
  if (!props.canPair || props.pairingBusy || !normalizedMac.value || normalizedMac.value === props.pairedMac) return
  if (props.pairedMac && !confirmed) {
    confirmingPairing.value = true
    return
  }
  confirmingPairing.value = false
  emit('save-pairing', normalizedMac.value)
}

function portHint(port: PortProbeItem) {
  if (port.role === 'unsupported' || port.firmware === 'factory') return '此从臂与工控台不兼容，请检查连接的设备。'
  if (port.role === 'leader' || port.role === 'follower') return ''
  if (port.role === 'error') return '无法打开串口，请关闭占用串口的程序，检查 USB 连接。'
  return '未能识别。请检查 USB 连接，并确认只接入了主臂和从臂。'
}

// Hardware config local draft
const hwFollowerPort = ref(props.yamlConfig.follower_port)
const hwLeaderPort = ref(props.yamlConfig.leader_port)
const hwFrontCam = ref(props.yamlConfig.front_cam || '0')
const hwWristCam = ref(props.yamlConfig.wrist_cam || '1')
const hwFps = ref(props.yamlConfig.fps || 30)
const hwId2Limit = ref(props.id2MaxLimit || 4095)
const hwOpenGripper = ref(props.openGripperVal || 1550)
const connectLeaderAlso = ref(false)
const manualFollower = ref('')
const manualLeader = ref('')
const manualConflict = computed(() =>
  !!manualFollower.value && manualFollower.value.toUpperCase() === manualLeader.value.toUpperCase(),
)
function manualConnect() {
  if (!props.canProbe || manualConflict.value || !manualFollower.value) return
  emit('connect', !!manualLeader.value, {
    follower_port: manualFollower.value, leader_port: manualLeader.value,
  })
}
watch(() => props.probing, (scanning) => {
  if (scanning) {
    connectLeaderAlso.value = false
    manualFollower.value = ''
    manualLeader.value = ''
  }
})
const enclosureFields = {
  frame_left_width_mm: '左门框宽度',
  frame_right_width_mm: '右门框宽度',
  threshold_depth_mm: '门槛深度',
  wall_thickness_mm: '壁板厚度',
  floor_thickness_mm: '底板厚度',
} as const
const lbDraft = ref<LightboxConfig>({
  ...DEFAULT_LIGHTBOX_CONFIG,
  ...props.lightboxConfig,
  ap_ratio_ci: [...(props.lightboxConfig?.ap_ratio_ci ?? DEFAULT_LIGHTBOX_CONFIG.ap_ratio_ci)],
  g_over_l_ratio_ci: [...(props.lightboxConfig?.g_over_l_ratio_ci ?? DEFAULT_LIGHTBOX_CONFIG.g_over_l_ratio_ci)],
})

watch(
  () => props.lightboxConfig,
  (v) => {
    if (!v) return
    lbDraft.value = {
      ...DEFAULT_LIGHTBOX_CONFIG,
      ...v,
      ap_ratio_ci: [...(v.ap_ratio_ci ?? DEFAULT_LIGHTBOX_CONFIG.ap_ratio_ci)],
      g_over_l_ratio_ci: [...(v.g_over_l_ratio_ci ?? DEFAULT_LIGHTBOX_CONFIG.g_over_l_ratio_ci)],
    }
  },
  { deep: true },
)

watch(
  () => props.yamlConfig,
  (v) => {
    hwFollowerPort.value = v.follower_port
    hwLeaderPort.value = v.leader_port
    hwFrontCam.value = v.front_cam || '0'
    hwWristCam.value = v.wrist_cam || '1'
    hwFps.value = v.fps || 30
  },
  { deep: true },
)

watch(
  () => props.id2MaxLimit,
  (v) => {
    hwId2Limit.value = v
  },
)
watch(
  () => props.openGripperVal,
  (v) => {
    hwOpenGripper.value = v
  },
)
watch(
  () => props.trajectories,
  (list) => {
    if (list.length && !list.some((t) => t.name === selectedTraj.value)) {
      selectedTraj.value = list[0].name
    }
  },
  { immediate: true },
)
const isRecording = computed(() => props.telemetry.state === 'TELEOP_RECORD')
const canStartJob = computed(() =>
  !props.jobStatus.running && !props.busy && !props.telemetry.estop &&
  ['IDLE_MONITOR', 'DISCONNECTED'].includes(props.telemetry.state) &&
  (!props.telemetry.firmware || ['idle', 'pc'].includes(props.telemetry.firmware.mode)),
)
const canCommandMotion = computed(() =>
  props.fresh && canDriveFollower(props.telemetry) && !props.busy &&
  props.telemetry.state === 'IDLE_MONITOR' && !props.jobStatus.running,
)

const selectedTrajMeta = computed(() => props.trajectories.find((t) => t.name === selectedTraj.value) ?? null)

</script>

<template>
  <div class="tool-forms">
    <details v-if="workspace === 'control'" class="quick" :class="{ 'pose-section-disabled': !fresh }" open>
      <summary>快捷姿态与夹爪</summary>
      <section>
        <div v-if="!fresh || !canDriveFollower(telemetry)" class="pose-disabled-banner">{{ poseDisabledReason }}</div>
        <p v-else class="meta">夹爪按钮直接操作实机。高位待命先预演，确认后移动。</p>
        <div class="grid grid-cols-2 gap-1.5">
          <button
            class="btn-industrial"
            :disabled="!canCommandMotion || returnWorking"
            title="预演返回高位待命，保持夹爪开度"
            @click="emit('plan-return', 'high_home')"
          >
            <Home class="w-3.5 h-3.5 text-teal-400" /> 高位待命
          </button>
          <button class="btn-industrial" :disabled="!canCommandMotion" title="将实机当前位置保存为待命位" @click="emit('save-pose', 'home')">
            <BookmarkCheck class="w-3.5 h-3.5 text-emerald-400" /> 记为待命位
          </button>
          <button class="btn-industrial" :disabled="!canCommandMotion" @click="emit('set-gripper', 'open')">
            <Grip class="w-3.5 h-3.5 text-cyan-400" /> 张开夹爪
          </button>
          <button class="btn-industrial" :disabled="!canCommandMotion" @click="emit('set-gripper', 'close')">
            <Grip class="w-3.5 h-3.5 text-amber-400" /> 合拢夹爪
          </button>
        </div>
      </section>
    </details>
    <template v-if="workspace === 'trajectory'">
      <section :class="{ 'pose-section-disabled': !fresh }">
        <div v-if="!fresh || !canDriveFollower(telemetry)" class="pose-disabled-banner">{{ poseDisabledReason }}</div>
        <div class="flex items-center justify-between">
          <span class="text-xs font-semibold text-sky-300">轨迹库</span>
          <button
            class="text-slate-400 hover:text-slate-200 p-0.5"
            title="刷新轨迹列表"
            @click="emit('refresh-trajectories')"
          >
            <RefreshCw class="w-3.5 h-3.5" />
          </button>
        </div>
        <div class="flex gap-1.5">
          <select
            v-model="selectedTraj"
            :disabled="!fresh"
            class="flex-1 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 outline-none focus:border-sky-500 disabled:opacity-50"
          >
            <option v-if="!trajectories.length" value="lightbox">lightbox (未录制)</option>
            <option v-for="t in trajectories" :key="t.name" :value="t.name">
              {{ t.name }} ({{ t.frame_count }}帧 · {{ t.duration_s.toFixed(1) }}s · {{ t.fps }}Hz)
            </option>
          </select>
          <button
            class="btn-industrial primary"
            title="仅播放 3D 轨迹，实机不动"
            :disabled="!fresh || !selectedTrajMeta"
            @click="emit('preview-trajectory', selectedTraj)"
          >
            <Eye class="w-3.5 h-3.5" /> 预演
          </button>
        </div>
        <p v-if="selectedTrajMeta" class="meta">
          {{ selectedTrajMeta.duration_s.toFixed(2) }} s · {{ selectedTrajMeta.frame_count }} 帧 ·
          {{ selectedTrajMeta.fps }} Hz
        </p>
        <div class="grid grid-cols-2 gap-1.5 text-xs text-slate-400">
          <label class="field">
            <span>倍速</span>
            <select v-model.number="playSpeed" :disabled="!fresh" class="bg-transparent text-slate-200 outline-none font-mono">
              <option :value="0.5">0.5x</option>
              <option :value="0.75">0.75x</option>
              <option :value="1.0">1.0x</option>
              <option :value="1.25">1.25x</option>
              <option :value="1.5">1.5x</option>
            </select>
          </label>
          <label class="field">
            <span>执行频率</span>
            <select v-model.number="playHz" :disabled="!fresh" class="bg-transparent text-slate-200 outline-none font-mono">
              <option :value="60">60 Hz</option>
              <option :value="100">100 Hz</option>
              <option :value="120">120 Hz</option>
            </select>
          </label>
        </div>
        <div class="grid grid-cols-2 gap-1.5">
          <button
            class="btn-industrial caution"
            :disabled="!canCommandMotion || !selectedTrajMeta"
            @click="
              emit('play-trajectory', { name: selectedTraj, reverse: false, speed: playSpeed, play_hz: playHz })
            "
          >
            <Play class="w-3.5 h-3.5" /> 实机正向
          </button>
          <button
            class="btn-industrial caution"
            :disabled="!canCommandMotion || !selectedTrajMeta"
            @click="emit('play-trajectory', { name: selectedTraj, reverse: true, speed: playSpeed, play_hz: playHz })"
          >
            <RotateCcw class="w-3.5 h-3.5" /> 实机反向
          </button>
        </div>
      </section>
      <!-- 60Hz Parallel Trajectory Recorder -->
      <section :class="{ 'pose-section-disabled': !fresh && !isRecording }">
        <div class="flex items-center justify-between">
          <span class="text-xs font-semibold text-rose-300">高频轨迹示教录制</span>
          <span v-if="isRecording" class="text-xs font-mono text-rose-400 animate-pulse">
            REC {{ telemetry.record_frames }} 帧 · {{ telemetry.record_fps.toFixed(0) }}Hz
          </span>
        </div>
        <div class="grid grid-cols-2 gap-1.5">
          <input
            aria-label="轨迹名称"
            v-model="recName"
            type="text"
            :disabled="!fresh"
            placeholder="轨迹名 (lightbox)"
            class="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 outline-none focus:border-sky-500 disabled:opacity-50"
          />
          <select
            aria-label="示教来源"
            v-model="recMode"
            :disabled="!fresh"
            class="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 outline-none disabled:opacity-50"
          >
            <option value="teleop">主从同步</option>
            <option value="leader">仅录主臂</option>
          </select>
        </div>
        <div class="grid grid-cols-2 gap-2">
          <select
            aria-label="录制频率"
            v-model.number="recFps"
            :disabled="!fresh"
            class="w-24 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 font-mono outline-none disabled:opacity-50"
          >
            <option :value="30">30 Hz</option>
            <option :value="50">50 Hz</option>
            <option :value="60">60 Hz</option>
            <option :value="80">80 Hz</option>
          </select>
          <button
            v-if="!isRecording"
            class="btn-industrial caution"
            :disabled="!canCommandMotion || !recName.trim() || !telemetry.leader_port"
            @click="emit('start-record', { name: recName.trim(), mode: recMode, fps: recFps })"
          >
            <Video class="w-3.5 h-3.5" /> 开始录制
          </button>
          <button v-else class="btn-industrial" @click="emit('stop-record')">
            <Square class="w-3.5 h-3.5 fill-current" /> 停止并保存
          </button>
        </div>
        <p v-if="!isRecording" class="meta">
          {{ telemetry.leader_port ? '录制将使主臂卸力，请先托稳主臂。' : '请在设置中确认主臂串口后重新连接。' }}
        </p>
      </section>
    </template>
    <datalist id="datasets">
      <option v-for="d in datasets" :key="d.root" :value="d.repo_id">{{ d.root }}</option>
    </datalist>
    <section v-if="workspace === 'training'">
      <h3>训练参数</h3>
      <label>数据集 ID<input v-model="repoId" list="datasets" /></label>
      <label
        >策略模型
        <select
          v-model="trainPolicy"
          class="bg-slate-900 border border-slate-700 rounded px-1.5 py-1 text-xs text-slate-200"
        >
          <option value="act">ACT</option>
          <option value="diffusion">Diffusion</option>
        </select>
      </label>
      <label>模型输出目录<input v-model="trainOutput" /></label>
      <label>批大小<input v-model.number="trainBatch" min="1" type="number" /></label>
      <label>训练步数<input v-model.number="trainSteps" min="1" type="number" /></label>
      <p class="meta">自动混合精度 · 图像增强</p>
      <button
        class="btn-industrial w-full primary"
        :disabled="!canStartJob"
        @click="
          emit('start-job', {
            kind: 'train',
            params: {
              repo_id: repoId,
              policy: trainPolicy,
              output_dir: trainOutput,
              batch_size: trainBatch,
              steps: trainSteps,
              use_amp: true,
              image_transforms: true,
            },
          })
        "
      >
        <Activity class="w-3.5 h-3.5" /> 启动 GPU 训练 (不中断 3D 孪生)
      </button>
    </section>
    <template v-if="workspace === 'sorting'">
      <section>
        <div class="text-xs font-semibold text-cyan-300 flex items-center gap-1.5">
          <Sparkles class="w-3.5 h-3.5" /> 分拣视觉演练
        </div>
        <p class="text-xs text-slate-400">判类服务 · {{ backendUrl }}</p>
        <p class="meta">仅使用相机判类，不移动机械臂，不写入台账。</p>
        <button
          class="btn-industrial w-full"
          :disabled="!canStartJob"
          @click="
            emit('start-job', {
              kind: 'jade_sorting',
              params: { backend_url: backendUrl, vision_only: true },
            })
          "
        >
          <Sparkles class="w-3.5 h-3.5" /> 启动视觉演练
        </button>
      </section>
      <section>
        <h3>
          料筐配置
          <small>{{ bins.filter((b) => b.drop_pose?.length === 6).length }} / {{ bins.length }} 已示教</small>
        </h3>
        <div v-for="b in bins" :key="b.number" class="bin-row">
          <b>{{ b.number }}</b
          >{{ b.label }}
          <span :class="{ ok: b.drop_pose?.length === 6 }" :title="b.drop_pose?.join(', ')">{{
            b.drop_pose?.length === 6 ? '已示教' : '未示教'
          }}</span>
        </div>
        <p class="meta">显示 sorting_bins.json 中保存的落料点。</p>
      </section>
    </template>
    <template v-if="workspace === 'settings'">
      <section aria-label="主臂配对">
        <h3 class="flex items-center justify-between">
          主臂配对
          <span class="text-xs" :class="pairedMac ? 'ok' : 'warn'">{{ pairedMac ? '已配对' : '未配对' }}</span>
        </h3>
        <template v-if="pairedMac && !editingPairing">
          <p class="meta">使用主从控制时会自动使用已保存的主臂。</p>
          <button
            class="btn-industrial" data-testid="pairing-edit" :disabled="!canPair || pairingBusy"
            @click="editingPairing = true"
          >更换主臂</button>
        </template>
        <template v-else>
          <p class="meta">{{ pairedMac ? '确认更换前，当前配对保持不变。' : '首次使用主从控制前，请填写主臂的无线地址。电脑控制无需配对。' }}</p>
          <label>
            {{ pairedMac ? '新主臂无线地址' : '主臂无线地址' }}
            <input
              v-model.trim="pairingDraft" data-testid="pairing-mac" autocomplete="off" spellcheck="false"
              placeholder="例如 02:03:04:05:06:07" class="font-mono" :disabled="pairingBusy || confirmingPairing"
            />
          </label>
          <small v-if="pairingDraft && !normalizedMac" class="warn">地址无效，请核对主臂的 12 位无线地址。</small>
          <small v-else-if="pairedMac && normalizedMac === pairedMac" class="warn">与当前主臂相同，无需更换。</small>
          <p v-if="confirmingPairing" class="warn text-xs">更换后，从臂将只跟随新主臂。确认替换当前配对？</p>
          <div class="flex gap-2">
            <button
              v-if="confirmingPairing" class="btn-industrial caution flex-1" data-testid="pairing-confirm"
              :disabled="!canPair || pairingBusy" @click="savePairing(true)"
            >确认更换</button>
            <button
              v-else class="btn-industrial primary flex-1" data-testid="pairing-save"
              :disabled="!canPair || pairingBusy || !normalizedMac || normalizedMac === pairedMac"
              @click="savePairing()"
            >{{ pairingBusy ? '保存中…' : pairedMac ? '更换配对' : '保存配对' }}</button>
            <button
              v-if="pairedMac" class="btn-industrial flex-1" data-testid="pairing-cancel"
              :disabled="pairingBusy" @click="resetPairing"
            >取消</button>
          </div>
        </template>
        <small v-if="pairingBlockedReason" class="muted">{{ pairingBlockedReason }}</small>
      </section>
      <section>
        <h3>连接机械臂</h3>
        <p v-if="telemetry.follower_connected || telemetry.leader_connected" class="meta">
          更换 USB 口前，请先停止动作并断开连接。
        </p>
        <p v-else-if="telemetry.estop" class="meta">请先复位工控台急停，再探测串口。从臂需要单独解除锁定。</p>
        <p v-else class="meta">更换 USB 口后，请重新探测。识别到两臂后会保存串口，连接需手动确认。</p>
        <button class="btn-industrial w-full primary" :disabled="!canProbe" @click="emit('probe-ports')">
          <Search class="w-3.5 h-3.5" /> {{ probing ? '探测中…' : '智能探测' }}
        </button>
        <p v-if="probeNotice" role="status" :class="probeResult?.synced ? 'ok' : 'warn'">{{ probeNotice }}</p>
        <div v-if="probeResult?.ports.length" class="space-y-2 text-xs bg-slate-950/70 p-2 rounded border border-slate-800">
          <div v-for="port in probeResult.ports" :key="port.port">
            <div class="flex items-center justify-between">
              <b class="font-mono">{{ port.port }}</b>
              <span v-if="port.role === 'unsupported' || port.firmware === 'factory'" class="warn">不支持此设备</span>
              <span v-else-if="port.role === 'follower' && port.firmware === 'v1'" class="ok">从臂</span>
              <span v-else-if="port.role === 'leader'" class="blue">主臂</span>
              <span v-else class="muted">未确认</span>
            </div>
            <small v-if="portHint(port)" class="block break-words">{{ portHint(port) }}</small>
          </div>
        </div>
        <p v-if="connection?.follower_port" class="meta">
          {{ telemetry.follower_connected ? '当前从臂' : '待连接从臂' }} {{ connection.follower_port }}
        </p>
        <label v-if="!telemetry.follower_connected && connection?.leader_port" class="flex items-center gap-2 text-xs text-slate-400">
          <input v-model="connectLeaderAlso" type="checkbox" :disabled="!canProbe" class="rounded bg-slate-900 border-slate-600" />
          同时读取主臂位置（{{ connection.leader_port }}）
        </label>
        <div class="grid grid-cols-2 gap-1.5">
          <button
            class="btn-industrial primary"
            :disabled="!canProbe || !connection?.follower_port"
            @click="emit('connect', connectLeaderAlso && !!connection?.leader_port)"
          >
            <Plug class="w-3.5 h-3.5" /> 连接从臂
          </button>
          <button data-testid="disconnect" class="btn-industrial" :disabled="busy || !telemetry.follower_connected" @click="emit('disconnect')">
            <Unplug class="w-3.5 h-3.5" /> 断开连接
          </button>
        </div>
        <details v-if="!telemetry.follower_connected" class="space-y-2">
          <summary class="cursor-pointer muted" data-testid="manual-options">高级 · 手动连接</summary>
          <p class="meta">填写主臂串口后，会同时读取主臂位置。</p>
          <div class="grid grid-cols-2 gap-1.5">
            <label>从臂串口<input v-model.trim="manualFollower" data-testid="manual-follower" placeholder="必填" :disabled="!canProbe" /></label>
            <label>主臂串口<input v-model.trim="manualLeader" data-testid="manual-leader" placeholder="可留空" :disabled="!canProbe" /></label>
          </div>
          <p v-if="manualConflict" class="warn">主从串口不能相同</p>
          <button class="btn-industrial w-full" data-testid="manual-connect" :disabled="!canProbe || !manualFollower || manualConflict" @click="manualConnect">手动连接</button>
        </details>
      </section>
      <!-- YAML & Soft Limits -->
      <section>
        <h3>硬件设置与关节限位</h3>
        <div class="grid grid-cols-2 gap-2 text-xs">
          <label class="space-y-1">
            <span class="text-xs text-slate-400">从臂串口</span>
            <input
              v-model="hwFollowerPort"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-1">
            <span class="text-xs text-slate-400">主臂串口</span>
            <input
              v-model="hwLeaderPort"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-1">
            <span class="text-xs text-slate-400">全局摄像头</span>
            <input
              v-model="hwFrontCam"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-1">
            <span class="text-xs text-slate-400">夹爪摄像头</span>
            <input
              v-model="hwWristCam"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-1">
            <span class="text-xs text-amber-300">ID2 上限 (4095=不限)</span>
            <input
              v-model.number="hwId2Limit"
              type="number"
              class="w-full bg-slate-900 border border-amber-700/60 rounded px-2 py-1 font-mono text-amber-200"
            />
          </label>
          <label class="space-y-1">
            <span class="text-xs text-slate-400">夹爪张开值</span>
            <input
              v-model.number="hwOpenGripper"
              type="number"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
        </div>
        <button
          class="btn-industrial w-full primary"
          :disabled="busy || telemetry.follower_connected || telemetry.leader_connected"
          @click="
            emit('save-hardware', {
              follower_port: hwFollowerPort,
              leader_port: hwLeaderPort,
              front_cam: hwFrontCam,
              wrist_cam: hwWristCam,
              fps: hwFps,
              id2_max_limit: hwId2Limit,
              open_gripper: hwOpenGripper,
            })
          "
        >
          <Save class="w-3.5 h-3.5" /> 保存并同步硬件配置
        </button>
      </section>
      <section>
        <h3>从臂自检</h3>
        <p v-if="!fresh || !canDriveFollower(telemetry)" class="meta">{{ poseDisabledReason }}</p>
        <p v-else class="meta">自检会移动实机，先动肘部，再动肩部。请清空周围空间。</p>
        <div class="grid grid-cols-2 gap-1">
          <button
            class="btn-industrial"
            :class="
              selfTestProfile === 'two_axis'
                ? 'bg-sky-600/30 text-sky-200 border-sky-500/60'
                : 'bg-slate-900/70 text-slate-400 border-slate-700/60 hover:text-slate-200'
            "
            @click="selfTestProfile = 'two_axis'"
          >
            两轴自检
          </button>
          <button
            class="btn-industrial"
            :class="
              selfTestProfile === 'full'
                ? 'bg-sky-600/30 text-sky-200 border-sky-500/60'
                : 'bg-slate-900/70 text-slate-400 border-slate-700/60 hover:text-slate-200'
            "
            @click="selfTestProfile = 'full'"
          >
            完整自检（5 轴）
          </button>
        </div>
        <label
          v-if="selfTestProfile === 'full'"
          class="flex items-center gap-1.5 text-xs text-slate-400 select-none cursor-pointer"
        >
          <input
            v-model="selfTestIncludeBase"
            type="checkbox"
            class="rounded border-slate-600 bg-slate-900 text-sky-500 focus:ring-0"
          />
          <span>加测底座（左右各 90 刻度，请确认灯箱和线缆不挡路）</span>
        </label>
        <div>
          <button
            class="btn-industrial w-full"
            :disabled="!canCommandMotion"
            @click="
              emit('test-arm', {
                profile: selfTestProfile,
                include_base: selfTestProfile === 'full' && selfTestIncludeBase,
              })
            "
          >
            <FlaskConical class="w-3.5 h-3.5" /> 开始自检
          </button>
        </div>
      </section>
    </template>
    <template v-if="workspace === 'calibration'">
      <section>
        <div class="flex items-center justify-between">
          <div class="text-xs font-semibold text-cyan-300">灯箱边界与偏移标定 (3D)</div>
          <span
            class="text-xs px-1.5 py-0.5 rounded border font-mono"
            :class="
              lbDraft.calibrated
                ? 'border-emerald-500/50 text-emerald-300 bg-emerald-500/10'
                : 'border-amber-500/50 text-amber-300 bg-amber-500/10'
            "
          >
            {{ lbDraft.calibrated ? '已标定' : '未标定·示意' }}
          </span>
        </div>
        <div class="rounded border border-emerald-500/35 bg-emerald-950/30 px-2 py-1.5 text-[11px] leading-relaxed text-emerald-200/90">
          统一原点 <b>(0, 0, 0)</b> = <b>从臂底座右侧中点</b>（桌面 Z=0）<br />
          <span class="text-emerald-100/95">灯箱横轴中点 <b>M</b> 默认对齐底座中点 (Y=0)，X/Y 偏移均以此为准</span><br />
          <span class="text-slate-300">+X 向右(朝灯箱) · +Y 向后(屏幕内) · +Z 向上</span>
        </div>
        <label class="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
          <input v-model="lbDraft.calibrated" type="checkbox" class="rounded bg-slate-900 border-slate-600" />
          <span>已现场卷尺实测（未勾选时不显示推测毫米）</span>
        </label>
        <div class="grid grid-cols-2 gap-1.5 text-xs">
          <label class="space-y-0.5">
            <span class="text-xs text-emerald-300">中点偏移 X (mm)</span>
            <input
              v-model.number="lbDraft.origin_x_mm"
              type="number"
              step="any"
              class="w-full bg-slate-900 border border-emerald-700/60 rounded px-2 py-1 font-mono text-emerald-200"
            />
          </label>
          <label class="space-y-0.5">
            <span class="text-xs text-emerald-300">中点偏移 Y (mm)</span>
            <input
              v-model.number="lbDraft.origin_y_mm"
              type="number"
              step="any"
              class="w-full bg-slate-900 border border-emerald-700/60 rounded px-2 py-1 font-mono text-emerald-200"
            />
          </label>
          <label class="space-y-0.5">
            <span class="text-xs text-slate-400">内宽 W (AB, mm)</span>
            <input
              v-model.number="lbDraft.width_mm"
              type="number"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-0.5">
            <span class="text-xs text-slate-400">内深 L (AD, mm)</span>
            <input
              v-model.number="lbDraft.depth_mm"
              type="number"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-0.5">
            <span class="text-xs text-slate-400">内高 H (mm)</span>
            <input
              v-model.number="lbDraft.height_mm"
              type="number"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-0.5">
            <span class="text-xs text-slate-400">底板高度 z₀ (mm)</span>
            <input
              v-model.number="lbDraft.floor_z_mm"
              type="number"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-0.5">
            <span class="text-xs text-amber-300">右侧中点→入口M (mm)</span>
            <input
              v-model.number="lbDraft.g_mm"
              type="number"
              :disabled="!lbDraft.calibrated"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200 disabled:opacity-50"
            />
          </label>
          <label class="space-y-0.5">
            <span class="text-xs text-slate-400">偏航角 yaw (°)</span>
            <input
              v-model.number="lbDraft.yaw_deg"
              type="number"
              step="1"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="col-span-2 space-y-0.5">
            <span class="text-xs text-slate-400">门槛高 / 上帘降 (mm)</span>
            <div class="grid grid-cols-2 gap-1">
              <input
                v-model.number="lbDraft.threshold_height_mm"
                type="number"
                class="w-full bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-slate-200"
              />
              <input
                v-model.number="lbDraft.curtain_drop_mm"
                type="number"
                class="w-full bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-slate-200"
              />
            </div>
          </label>
        </div>
        <details open>
          <summary class="cursor-pointer text-slate-300">门框与板厚 (mm)</summary>
          <div class="grid grid-cols-2 gap-2 mt-2">
            <label v-for="(label, key) in enclosureFields" :key="key" class="text-xs text-slate-400">
              {{ label }}
              <input
                v-model.number="lbDraft[key]"
                type="number"
                step="any"
                class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
              />
            </label>
          </div>
        </details>
        <button
          class="btn-industrial w-full"
          :disabled="busy"
          @click="
            emit('save-lightbox', {
              ...lbDraft,
              ap_ratio: 0.5,
              ap_mm: Math.round(Math.max(80, lbDraft.width_mm) * 0.5 * 100) / 100,
            })
          "
        >
          <Save class="w-3.5 h-3.5" /> 应用并保存灯箱边界
        </button>
      </section>
    </template>
  </div>
</template>
