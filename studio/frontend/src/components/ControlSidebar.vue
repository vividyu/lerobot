<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  Activity,
  BookmarkCheck,
  FlaskConical,
  Grip,
  Home,
  Plug,
  Route,
  Save,
  Search,
  Sparkles,
  Unplug,
  Usb,
} from 'lucide-vue-next'
import {
  CAMERA_LABELS,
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
  type LocalDataset,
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
  yamlConfig: HardwareYamlConfig
  id2MaxLimit: number
  openGripperVal: number
  datasets: LocalDataset[]
  jobStatus: JobStatus
  lightboxConfig: LightboxConfig
  busy: boolean
  canOperate: boolean
  canReturn: boolean
}>()

const emit = defineEmits<{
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
  (e: 'usb-diagnostics'): void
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

const selfTestProfile = ref<'two_axis' | 'full'>('two_axis')
const selfTestIncludeBase = ref(false)

// External jobs form state
const training = ref({ repoId: 'local/nexarm_pick', policy: 'act', steps: 100000, batch: 16, output: 'outputs/train/nexarm_act' })
// A preview never replaces the operator's real training draft, even for a matching dataset ID.
const preview = ref<(typeof training.value & { fps: number }) | null>(null)
const form = computed(() => preview.value ?? training.value)
const pickFps = computed(() => form.value.policy === 'act'
  ? preview.value?.fps ?? props.datasets.find(d => d.repo_id === training.value.repoId.trim())?.pick_fps
  : undefined)
function pickSettings(repoId: string) {
  return { repoId, policy: 'act', batch: 2, steps: 100, output: 'outputs/train/' + repoId.split('/').pop() + '_' + Date.now() }
}
function selectPickDataset(dataset: LocalDataset) {
  preview.value = null
  training.value = pickSettings(dataset.repo_id)
}
function previewPickDataset(config: { repo_id: string; fps: number }) {
  preview.value = { ...pickSettings(config.repo_id), fps: config.fps }
}
watch(() => props.workspace, page => { if (page !== 'training') preview.value = null })
defineExpose({ selectPickDataset, previewPickDataset })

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
  if (port.probe_state === 'silent') return port.detail
  return '未能识别。请检查 USB 连接，并确认只接入了主臂和从臂。'
}

// Hardware config local draft
const hwFollowerPort = ref(props.yamlConfig.follower_port)
const hwLeaderPort = ref(props.yamlConfig.leader_port)
const hwFrontCam = ref(props.yamlConfig.front_cam || '0')
const hwWristCam = ref(props.yamlConfig.wrist_cam || '1')
const cameraIssue = computed(() => {
  if (![hwFrontCam.value, hwWristCam.value].every(id => /^\d+$/.test(id))) return '摄像头编号需要填写非负整数'
  if (Number(hwFrontCam.value) === Number(hwWristCam.value)) return '全局和夹爪摄像头不能使用同一编号'
  return ''
})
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
const canStartJob = computed(() =>
  !props.jobStatus.running && !props.busy && !props.telemetry.estop &&
  ['IDLE_MONITOR', 'DISCONNECTED'].includes(props.telemetry.state) &&
  (!props.telemetry.firmware || ['idle', 'pc'].includes(props.telemetry.firmware.mode)),
)
const canCommandMotion = computed(() => props.canOperate && !props.busy)

</script>

<template>
  <div :class="{ 'tool-forms': workspace !== 'control' }">
    <details v-if="workspace === 'control'" class="quick tool-forms" :class="{ 'pose-section-disabled': !fresh }" open>
      <summary>快捷姿态与夹爪</summary>
      <section>
        <div v-if="!fresh || !canDriveFollower(telemetry)" class="pose-disabled-banner">{{ poseDisabledReason }}</div>
        <p v-else class="meta">返程规划好即可确认移动。夹爪按钮直接控制实机。</p>
        <div class="grid grid-cols-2 gap-1.5">
          <button
            class="btn-industrial"
            :disabled="!canReturn"
            title="规划返回已保存的待命位，保持夹爪开度"
            @click="emit('plan-return', 'home')"
          >
            <Home class="w-3.5 h-3.5 text-sky-400" /> 回待命位
          </button>
          <button
            class="btn-industrial"
            :disabled="!canReturn"
            title="规划返回高位待命，保持夹爪开度"
            @click="emit('plan-return', 'high_home')"
          >
            <Route class="w-3.5 h-3.5 text-teal-400" /> 高位待命
          </button>
          <button class="btn-industrial" :disabled="!canCommandMotion" @click="emit('set-gripper', 'open')">
            <Grip class="w-3.5 h-3.5 text-cyan-400" /> 张开夹爪
          </button>
          <button class="btn-industrial" :disabled="!canCommandMotion" @click="emit('set-gripper', 'close')">
            <Grip class="w-3.5 h-3.5 text-amber-400" /> 合拢夹爪
          </button>
          <button
            class="btn-industrial col-span-2"
            :disabled="!canCommandMotion"
            title="将实机当前位置保存为待命位"
            @click="emit('save-pose', 'home')"
          >
            <BookmarkCheck class="w-3.5 h-3.5 text-emerald-400" /> 记为待命位
          </button>
        </div>
      </section>
      <section aria-labelledby="follower-test-heading">
        <h3 id="follower-test-heading">从臂自检</h3>
        <div class="segmented" role="group" aria-label="自检方式">
          <button
            :class="{ active: selfTestProfile === 'two_axis' }"
            :aria-pressed="selfTestProfile === 'two_axis'"
            @click="selfTestProfile = 'two_axis'"
          >
            两轴自检
          </button>
          <button
            :class="{ active: selfTestProfile === 'full' }"
            :aria-pressed="selfTestProfile === 'full'"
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
          <span>加测底座（左右各 90 刻度，请确认支架和线缆不挡路）</span>
        </label>
        <p class="meta">自检会移动实机，先动肘部，再动肩部。请清空周围空间。</p>
        <button
          class="btn-industrial"
          :disabled="!canCommandMotion"
          @click="
            emit('test-arm', {
              profile: selfTestProfile,
              include_base: selfTestProfile === 'full' && selfTestIncludeBase,
            })
          "
        >
          <FlaskConical class="w-3.5 h-3.5 text-sky-400" /> 开始自检
        </button>
      </section>
    </details>
    <slot />
    <datalist id="datasets">
      <option v-for="d in datasets" :key="d.root" :value="d.repo_id">{{ d.root }}</option>
    </datalist>
    <section v-if="workspace === 'training'">
      <h3>训练参数</h3>
      <p v-if="preview" class="blue" data-testid="pick-train-preview">已载入本次示教数据集参数。</p>
      <label>数据集 ID<input v-model="form.repoId" list="datasets" :disabled="!!preview" /></label>
      <label
        >策略模型
        <select
          v-model="form.policy" :disabled="!!preview"
          class="bg-slate-900 border border-slate-700 rounded px-1.5 py-1 text-xs text-slate-200"
        >
          <option value="act">ACT</option>
          <option value="diffusion">Diffusion</option>
        </select>
      </label>
      <label>模型输出目录<input v-model="form.output" :disabled="!!preview" /></label>
      <label>批大小<input v-model.number="form.batch" min="1" type="number" :disabled="!!preview" /></label>
      <label>训练步数<input v-model.number="form.steps" min="1" type="number" :disabled="!!preview" /></label>
      <p v-if="pickFps" class="meta" data-testid="pick-train-options">
        抓取示教 · {{ pickFps }} Hz · 双摄 PyAV<br />
        ACT 每次预测 2 秒（{{ pickFps * 2 }} 帧），每次执行 1 帧。
        若无本地 ResNet18 权重，将离线从头训练。
      </p>
      <p class="meta">自动混合精度 · 图像增强</p>
      <button v-if="preview" class="btn-industrial w-full" data-testid="pick-end-preview" @click="preview = null">
        切换训练数据集
      </button>
      <button
        v-else
        class="btn-industrial w-full primary"
        :disabled="!canStartJob"
        @click="
          emit('start-job', {
            kind: 'train',
            params: {
              repo_id: training.repoId.trim(),
              ...(pickFps ? { pick_fps: pickFps } : {}),
              policy: training.policy,
              output_dir: training.output,
              batch_size: training.batch,
              steps: training.steps,
              use_amp: true,
              image_transforms: true,
            },
          })
        "
      >
        <Activity class="w-3.5 h-3.5" /> 启动 GPU 训练 (不中断 3D 孪生)
      </button>
    </section>
    <details v-if="workspace === 'sorting'" class="quick">
      <summary>分类演练与固定料筐</summary>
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
        <p class="meta">按颜色抓放时会重新定位盘子，不使用此处的固定落料点。</p>
      </section>
    </details>
    <template v-if="workspace === 'settings'">
      <button class="btn-industrial w-full mt-3" data-testid="open-usb-diagnostics" @click="emit('usb-diagnostics')">
        <Usb />USB 诊断与双摄绑定
      </button>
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
            <span class="text-xs text-slate-400">{{ CAMERA_LABELS.front }}</span>
            <input
              v-model.trim="hwFrontCam"
              inputmode="numeric"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200"
            />
          </label>
          <label class="space-y-1">
            <span class="text-xs text-slate-400">{{ CAMERA_LABELS.wrist }}</span>
            <input
              v-model.trim="hwWristCam"
              inputmode="numeric"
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
        <p v-if="cameraIssue" class="warn" role="alert">{{ cameraIssue }}</p>
        <button
          class="btn-industrial w-full primary"
          :disabled="!!cameraIssue || busy || telemetry.follower_connected || telemetry.leader_connected"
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
