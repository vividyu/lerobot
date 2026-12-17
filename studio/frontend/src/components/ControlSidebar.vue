<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  Activity,
  BookmarkCheck,
  Eye,
  FlaskConical,
  Grip,
  Home,
  Lock,
  Play,
  Plug,
  Radio,
  RefreshCw,
  RotateCcw,
  Save,
  Search,
  Sparkles,
  Square,
  Unlock,
  Unplug,
  Video,
} from 'lucide-vue-next'
import {
  DEFAULT_LIGHTBOX_CONFIG,
  type HardwareYamlConfig,
  type Workspace,
  type SortingBin,
  type JobStatus,
  type LightboxConfig,
  type PhotoPlan,
  type PortProbeItem,
  type TelemetrySnapshot,
  type TrajectorySummary,
} from '../types/studio'

const props = defineProps<{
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
  policies: { label: string; path: string }[]
  jobStatus: JobStatus
  lightboxConfig: LightboxConfig
  busy: boolean
  returnPlan?: PhotoPlan
  returnExecutable?: boolean
  returnWorking?: boolean
  returnPending?: string
  returnDanger?: string
  returnMessage?: string
}>()

const emit = defineEmits<{
  (e: 'refresh-trajectories'): void
  (e: 'preview-trajectory', name: string): void
  (e: 'play-trajectory', payload: { name: string; reverse: boolean; speed: number; play_hz: number }): void
  (e: 'start-record', payload: { name: string; mode: 'teleop' | 'follower' | 'leader'; fps: number }): void
  (e: 'stop-record'): void
  (e: 'plan-return', destination: 'home' | 'high_home'): void
  (e: 'execute-return'): void
  (e: 'cancel-return'): void
  (e: 'save-pose', pose: string): void
  (e: 'set-torque', enable: boolean): void
  (e: 'set-gripper', action: 'open' | 'close'): void
  (
    e: 'test-arm',
    payload: { target: 'follower' | 'leader'; profile: 'two_axis' | 'full'; include_base: boolean },
  ): void
  (e: 'connect', payload: { follower_port: string; leader_port: string; connect_leader: boolean }): void
  (e: 'disconnect'): void
  (e: 'probe-ports'): void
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
  (e: 'start-job', payload: { kind: string; params: Record<string, unknown> }): void
}>()

// Motion / Trajectory state
const selectedTraj = ref('lightbox')
const playSpeed = ref(1.0)
const playHz = ref(100)
const recName = ref('lightbox')
const recMode = ref<'teleop' | 'follower' | 'leader'>('teleop')
const recFps = ref(60)
const selfTestProfile = ref<'two_axis' | 'full'>('two_axis')
const selfTestIncludeBase = ref(false)

// External jobs form state
const repoId = ref('local/nexarm_pick')
const numEpisodes = ref(50)
const episodeTimeS = ref(10)
const taskPrompt = ref('pick up the jade stone')
const trainPolicy = ref('act')
const trainSteps = ref(100000)
const trainBatch = ref(16)
const trainOutput = ref('outputs/train/nexarm_act')
const duration = ref(30)
const rolloutPolicyPath = ref('outputs/train/nexarm_act/checkpoints/last/pretrained_model')
const jadeDryRun = ref(false)

// Hardware config local draft
const hwFollowerPort = ref(props.yamlConfig.follower_port)
const hwLeaderPort = ref(props.yamlConfig.leader_port)
const hwFrontCam = ref(props.yamlConfig.front_cam || '0')
const hwWristCam = ref(props.yamlConfig.wrist_cam || '1')
const hwFps = ref(props.yamlConfig.fps || 30)
const hwId2Limit = ref(props.id2MaxLimit || 4095)
const hwOpenGripper = ref(props.openGripperVal || 1550)
const connectLeaderAlso = ref(false)
const probedPorts = ref<PortProbeItem[]>([])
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
watch(
  () => props.policies,
  (list) => {
    if (list.length) rolloutPolicyPath.value = list[0].path
  },
  { immediate: true },
)

const isRecording = computed(() => props.telemetry.state === 'TELEOP_RECORD')
const canCommandMotion = computed(() => props.fresh && !props.telemetry.estop && !props.busy)

const selectedTrajMeta = computed(() => props.trajectories.find((t) => t.name === selectedTraj.value) ?? null)

function setProbedPorts(ports: PortProbeItem[]) {
  probedPorts.value = ports
  const f = ports.find((p) => p.role === 'follower')
  const l = ports.find((p) => p.role === 'leader')
  if (f) hwFollowerPort.value = f.port
  if (l) hwLeaderPort.value = l.port
}

defineExpose({ setProbedPorts })
</script>

<template>
  <div class="tool-forms">
    <details v-if="workspace === 'control'" class="quick" :class="{ 'pose-section-disabled': !fresh }" open>
      <summary>实机快捷操作 · 姿态 / 夹爪 / 力矩</summary>
      <section>
        <div v-if="!fresh" class="pose-disabled-banner">{{ poseDisabledReason }} · 快捷操作已禁用</div>
        <div class="text-xs font-semibold text-slate-300">快捷姿态 / 力矩 / 夹爪</div>
        <div class="grid grid-cols-2 gap-1.5">
          <button
            class="btn-industrial"
            :disabled="!canCommandMotion || returnWorking"
            title="在当前控制页用 MuJoCo 计算并预演返程，确认后执行"
            @click="emit('plan-return', 'home')"
          >
            <Home class="w-3.5 h-3.5 text-sky-400" /> 回待命位
          </button>
          <button
            class="btn-industrial"
            :disabled="!canCommandMotion || returnWorking"
            title="待命位 J3 增加 160 ticks，在当前控制页规划并预演"
            @click="emit('plan-return', 'high_home')"
          >
            <Home class="w-3.5 h-3.5 text-teal-400" /> 高位待命
          </button>
          <div
            v-if="returnPlan || returnDanger"
            class="col-span-2 rounded border border-slate-700/70 bg-slate-900/70 p-2 space-y-1.5 text-xs"
          >
            <template v-if="returnPlan">
              <div class="flex items-center justify-between text-slate-200 font-medium">
                <span>{{ returnPlan.state === 'planning' ? '正在规划' : '返程目标' }} · {{ returnPlan.destination_label }}</span>
                <span v-if="returnPlan.state === 'executing'" class="text-amber-300 font-mono">
                  {{ Math.round(telemetry.motion_progress * 100) }}%
                </span>
              </div>
              <div v-if="returnPlan.trajectory" class="text-[11px] text-slate-400 font-mono">
                {{ returnPlan.kind === 'direct' ? '直达' : '绕行' }} · {{ returnPlan.length_mm }} mm ·
                {{ returnPlan.duration_s?.toFixed(2) }} s · 净距 ≥ {{ returnPlan.min_clearance_mm }} mm
              </div>
              <div
                v-if="returnPlan.message"
                :class="returnPlan.state === 'completed' ? 'text-emerald-300' : 'text-amber-300'"
              >
                {{ returnPlan.message }}
              </div>
              <div v-else-if="returnPlan.reasons.length" class="text-amber-300">
                仅预演 · {{ returnPlan.reasons.join(' · ') }}
              </div>
              <div v-else-if="returnPlan.state === 'ready'" class="text-emerald-300">
                {{ returnExecutable ? '预演完成，点击下方按钮执行返程' : '正在 3D 预演轨迹，请查看路径…' }}
              </div>
              <button
                v-if="returnWorking"
                class="btn-industrial w-full !bg-rose-950/80 !text-rose-300 !border-rose-700/70"
                :disabled="!!returnPending"
                @click="emit('cancel-return')"
              >
                <Square class="w-3.5 h-3.5" /> {{ returnPlan.state === 'executing' ? '停止返程运动' : '取消规划' }}
              </button>
              <button
                v-else-if="returnPlan.state === 'ready'"
                class="btn-industrial w-full caution"
                :disabled="!returnExecutable"
                @click="emit('execute-return')"
              >
                <Play class="w-3.5 h-3.5" /> 执行返程 · {{ returnPlan.destination_label }}
              </button>
            </template>
            <div v-if="returnDanger" class="text-rose-400">{{ returnDanger }}</div>
            <div v-else-if="returnMessage && !returnPlan" class="text-emerald-300">{{ returnMessage }}</div>
          </div>
          <button class="btn-industrial col-span-2" :disabled="!canCommandMotion" @click="emit('save-pose', 'home')">
            <BookmarkCheck class="w-3.5 h-3.5 text-emerald-400" /> 记为待命位
          </button>
          <button class="btn-industrial" :disabled="!canCommandMotion" @click="emit('set-gripper', 'open')">
            <Grip class="w-3.5 h-3.5 text-cyan-400" /> 张开夹爪
          </button>
          <button class="btn-industrial" :disabled="!canCommandMotion" @click="emit('set-gripper', 'close')">
            <Grip class="w-3.5 h-3.5 text-amber-400" /> 合拢夹爪
          </button>
          <button class="btn-industrial" :disabled="!canCommandMotion" @click="emit('set-torque', true)">
            <Lock class="w-3.5 h-3.5" /> 锁定力矩
          </button>
          <button
            class="btn-industrial"
            :disabled="!canCommandMotion"
            title="卸力前请先托住机械臂"
            @click="emit('set-torque', false)"
          >
            <Unlock class="w-3.5 h-3.5" /> 卸力示教
          </button>
        </div>
      </section>
    </details>
    <template v-if="workspace === 'trajectory'">
      <section :class="{ 'pose-section-disabled': !fresh }">
        <div v-if="!fresh" class="pose-disabled-banner">{{ poseDisabledReason }} · 轨迹预演与执行已禁用</div>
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
            title="仅在 3D 场景播放虚影，真机不动"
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
            <option value="follower">手掰从臂</option>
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
            :disabled="!canCommandMotion || !recName.trim()"
            @click="emit('start-record', { name: recName.trim(), mode: recMode, fps: recFps })"
          >
            <Video class="w-3.5 h-3.5" /> 开始录制
          </button>
          <button v-else class="btn-industrial" @click="emit('stop-record')">
            <Square class="w-3.5 h-3.5 fill-current" /> 停止并保存
          </button>
        </div>
      </section>
    </template>
    <datalist id="datasets">
      <option v-for="d in datasets" :key="d.root" :value="d.repo_id">{{ d.root }}</option>
    </datalist>
    <datalist id="policies">
      <option v-for="p in policies" :key="p.path" :value="p.path">{{ p.label }}</option>
    </datalist>
    <template v-if="workspace === 'capture'">
      <section>
        <div class="text-xs font-semibold text-sky-300">LeRobot 遥操作与数据采集</div>
        <button
          class="btn-industrial w-full"
          :disabled="jobStatus.running || busy || telemetry.estop"
          @click="emit('start-job', { kind: 'teleop', params: { display_data: false } })"
        >
          <Radio class="w-3.5 h-3.5 text-sky-400" /> 启动 LeRobot 主从遥操作
        </button>
        <div class="space-y-3 pt-3 border-t border-slate-800">
          <label class="field"
            >数据集 ID
            <input
              v-model="repoId"
              list="datasets"
              type="text"
              placeholder="数据集 repo_id"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 font-mono"
            />
          </label>
          <div class="grid grid-cols-2 gap-1.5">
            <label class="field">
              <span>采集回合</span>
              <input
                v-model.number="numEpisodes"
                type="number"
                class="w-full bg-transparent text-right text-slate-200 font-mono outline-none"
              />
            </label>
            <label class="field">
              <span>每回合时长（秒）</span>
              <input
                v-model.number="episodeTimeS"
                type="number"
                class="w-full bg-transparent text-right text-slate-200 font-mono outline-none"
              />
            </label>
          </div>
          <label class="field">任务描述<input v-model="taskPrompt" type="text" placeholder="任务描述" /></label>
          <button
            class="btn-industrial w-full primary"
            :disabled="jobStatus.running || busy || telemetry.estop"
            @click="
              emit('start-job', {
                kind: 'record',
                params: {
                  repo_id: repoId,
                  num_episodes: numEpisodes,
                  episode_time_s: episodeTimeS,
                  task: taskPrompt,
                },
              })
            "
          >
            <Video class="w-3.5 h-3.5" /> 采集训练数据集 (独立终端)
          </button>
        </div>
      </section>
    </template>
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
        :disabled="jobStatus.running || busy || telemetry.estop"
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
    <section v-if="workspace === 'inference' || workspace === 'sorting'">
      <h3>策略模型</h3>
      <select v-if="policies.length" v-model="rolloutPolicyPath" aria-label="已训练模型">
        <option v-for="p in policies" :key="p.path" :value="p.path">{{ p.label }}</option>
      </select>
      <label>模型目录<input list="policies" v-model="rolloutPolicyPath" :title="rolloutPolicyPath" /></label>
      <template v-if="workspace === 'inference'">
        <label>推理时长（秒）<input type="number" v-model.number="duration" min="1" /></label>
        <p class="meta">相对目标限幅 200 Ticks · 启动后将控制实机</p>
        <button
          class="btn-industrial w-full caution"
          :disabled="jobStatus.running || busy || telemetry.estop"
          @click="
            emit('start-job', {
              kind: 'rollout',
              params: { policy_path: rolloutPolicyPath, duration, max_relative_target: 200 },
            })
          "
        >
          <Play class="w-3.5 h-3.5" /> 启动真机自主推理 (安全限幅)
        </button>
      </template>
    </section>
    <template v-if="workspace === 'sorting'">
      <section>
        <div class="text-xs font-semibold text-cyan-300 flex items-center gap-1.5">
          <Sparkles class="w-3.5 h-3.5" /> 连续分拣任务
        </div>
        <p class="text-xs text-slate-400">判类服务 · {{ backendUrl }}</p>
        <label class="flex items-center gap-2 text-xs text-slate-400">
          <input v-model="jadeDryRun" type="checkbox" class="rounded border-slate-600 bg-slate-900" />
          仅视觉演练 (--vision-only，不动臂、不写台账)
        </label>
        <button
          class="btn-industrial w-full"
          :disabled="jobStatus.running || busy || telemetry.estop"
          @click="
            emit('start-job', {
              kind: 'jade_sorting',
              params: { backend_url: backendUrl, policy_path: rolloutPolicyPath, vision_only: jadeDryRun },
            })
          "
        >
          <Sparkles class="w-3.5 h-3.5" /> 启动原石抓放分拣联动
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
        <p class="meta">读取 sorting_bins.json，落料点请通过终端示教。</p>
      </section>
    </template>
    <template v-if="workspace === 'settings'">
      <section>
        <div class="text-xs font-semibold text-sky-300">串口连接与智能探测</div>
        <button class="btn-industrial w-full primary" :disabled="busy" @click="emit('probe-ports')">
          <Search class="w-3.5 h-3.5" /> 一键免拔线识别主/从臂串口
        </button>
        <div
          v-if="probedPorts.length"
          class="space-y-1 text-xs font-mono bg-slate-950/70 p-2 rounded border border-slate-800"
        >
          <div v-for="p in probedPorts" :key="p.port" class="flex items-center justify-between">
            <span class="text-slate-200 font-semibold">{{ p.port }}</span>
            <span
              :class="
                p.role === 'follower' ? 'text-emerald-400' : p.role === 'leader' ? 'text-sky-400' : 'text-slate-500'
              "
            >
              {{ p.role }}
            </span>
          </div>
        </div>
        <label class="flex items-center gap-2 text-xs text-slate-400 pt-1">
          <input v-model="connectLeaderAlso" type="checkbox" class="rounded bg-slate-900 border-slate-600" />
          同时连接主臂 ({{ hwLeaderPort }}) 遥测
        </label>
        <div class="grid grid-cols-2 gap-1.5">
          <button
            class="btn-industrial primary"
            :disabled="busy"
            @click="
              emit('connect', {
                follower_port: hwFollowerPort,
                leader_port: hwLeaderPort,
                connect_leader: connectLeaderAlso,
              })
            "
          >
            <Plug class="w-3.5 h-3.5" /> 连接机械臂
          </button>
          <button class="btn-industrial" :disabled="!telemetry.follower_connected" @click="emit('disconnect')">
            <Unplug class="w-3.5 h-3.5" /> 断开释放
          </button>
        </div>
      </section>
      <!-- YAML & Soft Limits -->
      <section>
        <div class="text-xs font-semibold text-amber-300">硬件参数与软限位同步</div>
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
          :disabled="busy"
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
          <Save class="w-3.5 h-3.5" /> 保存配置并同步全部 YAML
        </button>
      </section>
      <section>
        <div class="flex items-center justify-between">
          <div class="text-xs font-semibold text-slate-300">分轴闭环自检 (先 ID3 后 ID2)</div>
        </div>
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
            两轴排错 (ID3→ID2)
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
            完整自检 (5轴)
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
          <span>含底座 ID1 ±90（需确认灯箱/线缆净空）</span>
        </label>
        <div class="grid grid-cols-2 gap-1.5">
          <button
            class="btn-industrial"
            :disabled="!canCommandMotion"
            @click="
              emit('test-arm', {
                target: 'follower',
                profile: selfTestProfile,
                include_base: selfTestProfile === 'full' && selfTestIncludeBase,
              })
            "
          >
            <FlaskConical class="w-3.5 h-3.5" /> 自检从臂
          </button>
          <button
            class="btn-industrial"
            :disabled="jobStatus.running || busy || telemetry.estop"
            @click="
              emit('test-arm', {
                target: 'leader',
                profile: selfTestProfile,
                include_base: selfTestProfile === 'full' && selfTestIncludeBase,
              })
            "
          >
            <FlaskConical class="w-3.5 h-3.5" /> 自检主臂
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
