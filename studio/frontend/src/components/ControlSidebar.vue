<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  Activity,
  BookmarkCheck,
  Cpu,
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
  Settings,
  Sliders,
  Sparkles,
  Square,
  Unlock,
  Unplug,
  Video,
} from 'lucide-vue-next'
import {
  DEFAULT_LIGHTBOX_CONFIG,
  type HardwareYamlConfig,
  type JobStatus,
  type LightboxConfig,
  type PortProbeItem,
  type TelemetrySnapshot,
  type TrajectorySummary,
} from '../types/studio'

const props = defineProps<{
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
}>()

const emit = defineEmits<{
  (e: 'refresh-trajectories'): void
  (e: 'preview-trajectory', name: string): void
  (e: 'play-trajectory', payload: { name: string; reverse: boolean; speed: number; play_hz: number }): void
  (e: 'start-record', payload: { name: string; mode: 'teleop' | 'follower' | 'leader'; fps: number }): void
  (e: 'stop-record'): void
  (e: 'move-pose', payload: { pose: string; gripper_mode: 'keep' | 'open' | 'target' }): void
  (e: 'save-pose', pose: string): void
  (e: 'set-torque', enable: boolean): void
  (e: 'set-gripper', action: 'open' | 'close'): void
  (e: 'test-arm', payload: { target: 'follower' | 'leader'; profile: 'two_axis' | 'full'; include_base: boolean }): void
  (e: 'connect', payload: { follower_port: string; leader_port: string; connect_leader: boolean }): void
  (e: 'disconnect'): void
  (e: 'probe-ports'): void
  (e: 'save-hardware', payload: {
    follower_port: string
    leader_port: string
    front_cam: string
    wrist_cam: string
    fps: number
    id2_max_limit: number
    open_gripper: number
  }): void
  (e: 'save-lightbox', payload: LightboxConfig): void
  (e: 'start-job', payload: { kind: string; params: Record<string, unknown> }): void
  (e: 'stop-job'): void
}>()

const activeTab = ref<'motion' | 'jobs' | 'hardware'>('motion')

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
const rolloutPolicyPath = ref('outputs/train/nexarm_act/checkpoints/last/pretrained_model')
const gemBackendUrl = ref('http://127.0.0.1:8000')
const jadeDryRun = ref(false)

// Hardware config local draft
const hwFollowerPort = ref(props.yamlConfig.follower_port || 'COM4')
const hwLeaderPort = ref(props.yamlConfig.leader_port || 'COM6')
const hwFrontCam = ref(props.yamlConfig.front_cam || '0')
const hwWristCam = ref(props.yamlConfig.wrist_cam || '1')
const hwFps = ref(props.yamlConfig.fps || 30)
const hwId2Limit = ref(props.id2MaxLimit || 4095)
const hwOpenGripper = ref(props.openGripperVal || 1550)
const connectLeaderAlso = ref(false)
const probedPorts = ref<PortProbeItem[]>([])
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
    hwFollowerPort.value = v.follower_port || 'COM4'
    hwLeaderPort.value = v.leader_port || 'COM6'
    hwFrontCam.value = v.front_cam || '0'
    hwWristCam.value = v.wrist_cam || '1'
    hwFps.value = v.fps || 30
  },
  { deep: true },
)

watch(() => props.id2MaxLimit, (v) => { hwId2Limit.value = v })
watch(() => props.openGripperVal, (v) => { hwOpenGripper.value = v })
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
const canCommandMotion = computed(
  () => props.telemetry.follower_connected && !props.telemetry.estop && !props.busy,
)

const selectedTrajMeta = computed(() =>
  props.trajectories.find((t) => t.name === selectedTraj.value) ?? null,
)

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
  <aside class="panel-card w-[300px] shrink-0 flex flex-col overflow-hidden">
    <!-- Left Dock Navigation Tabs -->
    <div class="grid grid-cols-3 border-b border-studio-border bg-[#0e1624] p-1 gap-1 shrink-0">
      <button
        class="btn-industrial py-1.5"
        :class="activeTab === 'motion' ? 'bg-sky-600/25 text-sky-300 border border-sky-500/40' : 'text-slate-400 hover:text-slate-200'"
        @click="activeTab = 'motion'"
      >
        <Sliders class="w-3.5 h-3.5" /> 轨迹快控
      </button>
      <button
        class="btn-industrial py-1.5"
        :class="activeTab === 'jobs' ? 'bg-sky-600/25 text-sky-300 border border-sky-500/40' : 'text-slate-400 hover:text-slate-200'"
        @click="activeTab = 'jobs'"
      >
        <Cpu class="w-3.5 h-3.5" /> AI 作业
      </button>
      <button
        class="btn-industrial py-1.5"
        :class="activeTab === 'hardware' ? 'bg-sky-600/25 text-sky-300 border border-sky-500/40' : 'text-slate-400 hover:text-slate-200'"
        @click="activeTab = 'hardware'"
      >
        <Settings class="w-3.5 h-3.5" /> 硬件配置
      </button>
    </div>

    <!-- Scrollable Content -->
    <div class="flex-1 overflow-y-auto p-3 space-y-3.5">
      <!-- ==================== TAB 1: MOTION & TRAJECTORIES ==================== -->
      <template v-if="activeTab === 'motion'">
        <!-- Trajectory Replay & 3D Ghost Preview -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="flex items-center justify-between">
            <span class="text-xs font-semibold text-sky-300">轨迹 3D 预演 & 100Hz 执行</span>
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
              class="flex-1 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 outline-none focus:border-sky-500"
            >
              <option v-if="!trajectories.length" value="lightbox">lightbox (未录制)</option>
              <option v-for="t in trajectories" :key="t.name" :value="t.name">
                {{ t.name }} ({{ t.frame_count }}帧 · {{ t.duration_s.toFixed(1) }}s)
              </option>
            </select>
            <button
              class="btn-industrial bg-sky-600/25 hover:bg-sky-600/40 text-sky-200 border border-sky-500/40 px-2.5"
              title="仅在 3D 场景播放虚影，真机不动"
              :disabled="!selectedTrajMeta"
              @click="emit('preview-trajectory', selectedTraj)"
            >
              <Eye class="w-3.5 h-3.5" /> 预演
            </button>
          </div>

          <div class="grid grid-cols-2 gap-1.5 text-[11px] text-slate-400">
            <label class="flex items-center justify-between bg-slate-900/70 px-2 py-1 rounded border border-slate-800">
              <span>倍速</span>
              <select v-model.number="playSpeed" class="bg-transparent text-slate-200 outline-none font-mono">
                <option :value="0.5">0.5x</option>
                <option :value="0.75">0.75x</option>
                <option :value="1.0">1.0x</option>
                <option :value="1.25">1.25x</option>
                <option :value="1.5">1.5x</option>
              </select>
            </label>
            <label class="flex items-center justify-between bg-slate-900/70 px-2 py-1 rounded border border-slate-800">
              <span>平滑率</span>
              <select v-model.number="playHz" class="bg-transparent text-slate-200 outline-none font-mono">
                <option :value="60">60 Hz</option>
                <option :value="100">100 Hz</option>
                <option :value="120">120 Hz</option>
              </select>
            </label>
          </div>

          <div class="grid grid-cols-2 gap-1.5">
            <button
              class="btn-industrial bg-emerald-600 hover:bg-emerald-500 text-white font-semibold"
              :disabled="!canCommandMotion || !selectedTrajMeta"
              @click="emit('play-trajectory', { name: selectedTraj, reverse: false, speed: playSpeed, play_hz: playHz })"
            >
              <Play class="w-3.5 h-3.5" /> 正向执行
            </button>
            <button
              class="btn-industrial bg-amber-600/85 hover:bg-amber-500 text-white font-semibold"
              :disabled="!canCommandMotion || !selectedTrajMeta"
              @click="emit('play-trajectory', { name: selectedTraj, reverse: true, speed: playSpeed, play_hz: playHz })"
            >
              <RotateCcw class="w-3.5 h-3.5" /> 反向退出
            </button>
          </div>
        </section>

        <!-- 60Hz Parallel Trajectory Recorder -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="flex items-center justify-between">
            <span class="text-xs font-semibold text-rose-300">高频轨迹示教录制</span>
            <span v-if="isRecording" class="text-[11px] font-mono text-rose-400 animate-pulse">
              REC {{ telemetry.record_frames }} 帧 · {{ telemetry.record_fps.toFixed(0) }}Hz
            </span>
          </div>

          <div class="grid grid-cols-2 gap-1.5">
            <input
              v-model="recName"
              type="text"
              placeholder="轨迹名 (lightbox)"
              class="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 outline-none focus:border-sky-500"
            />
            <select
              v-model="recMode"
              class="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 outline-none"
            >
              <option value="teleop">主从同步 (60Hz)</option>
              <option value="follower">手掰从臂</option>
              <option value="leader">仅录主臂</option>
            </select>
          </div>

          <div class="flex items-center gap-1.5">
            <select
              v-model.number="recFps"
              class="w-24 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 font-mono outline-none"
            >
              <option :value="30">30 Hz</option>
              <option :value="50">50 Hz</option>
              <option :value="60">60 Hz</option>
              <option :value="80">80 Hz</option>
            </select>
            <button
              v-if="!isRecording"
              class="btn-industrial flex-1 bg-rose-600/85 hover:bg-rose-500 text-white font-semibold"
              :disabled="!canCommandMotion || !recName.trim()"
              @click="emit('start-record', { name: recName.trim(), mode: recMode, fps: recFps })"
            >
              <Video class="w-3.5 h-3.5" /> 开始录制
            </button>
            <button
              v-else
              class="btn-industrial flex-1 bg-slate-200 hover:bg-white text-slate-900 font-bold"
              @click="emit('stop-record')"
            >
              <Square class="w-3.5 h-3.5 fill-current" /> 停止并保存
            </button>
          </div>
        </section>

        <!-- Safe Quick Poses & Torque/Gripper -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="text-xs font-semibold text-slate-300">快捷姿态 / 力矩 / 夹爪</div>

          <div class="grid grid-cols-2 gap-1.5">
            <button
              class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700"
              :disabled="!canCommandMotion"
              @click="emit('move-pose', { pose: 'home', gripper_mode: 'keep' })"
            >
              <Home class="w-3.5 h-3.5 text-sky-400" /> 回待命位
            </button>
            <button
              class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700"
              :disabled="!telemetry.follower_connected"
              @click="emit('save-pose', 'home')"
            >
              <BookmarkCheck class="w-3.5 h-3.5 text-emerald-400" /> 记为待命位
            </button>
            <button
              class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700"
              :disabled="!canCommandMotion"
              @click="emit('set-gripper', 'open')"
            >
              <Grip class="w-3.5 h-3.5 text-cyan-400" /> 张开夹爪
            </button>
            <button
              class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700"
              :disabled="!canCommandMotion"
              @click="emit('set-gripper', 'close')"
            >
              <Grip class="w-3.5 h-3.5 text-amber-400" /> 合拢夹爪
            </button>
            <button
              class="btn-industrial bg-emerald-900/40 hover:bg-emerald-800/60 text-emerald-200 border border-emerald-700/50"
              :disabled="!telemetry.follower_connected || telemetry.estop"
              @click="emit('set-torque', true)"
            >
              <Lock class="w-3.5 h-3.5" /> 锁定力矩
            </button>
            <button
              class="btn-industrial bg-amber-900/40 hover:bg-amber-800/60 text-amber-200 border border-amber-700/50"
              :disabled="!telemetry.follower_connected || telemetry.estop"
              title="卸力前请先托住机械臂"
              @click="emit('set-torque', false)"
            >
              <Unlock class="w-3.5 h-3.5" /> 卸力示教
            </button>
          </div>
        </section>

        <!-- Per-Axis Staged Closed-Loop Self-Test (ID3 -> ID2 -> Wrist/Gripper -> Return) -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="flex items-center justify-between">
            <div class="text-xs font-semibold text-slate-300">分轴闭环自检 (先 ID3 后 ID2)</div>
          </div>

          <div class="grid grid-cols-2 gap-1">
            <button
              class="btn-industrial py-1 text-[11px] border"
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
              class="btn-industrial py-1 text-[11px] border"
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
            class="flex items-center gap-1.5 text-[11px] text-slate-400 select-none cursor-pointer"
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
              class="btn-industrial bg-sky-900/45 hover:bg-sky-800/60 text-sky-200 border border-sky-700/50"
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
              class="btn-industrial bg-indigo-900/45 hover:bg-indigo-800/60 text-indigo-200 border border-indigo-700/50"
              :disabled="jobStatus.running"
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

      <!-- ==================== TAB 2: AI JOBS & JADE SORTING ==================== -->
      <template v-else-if="activeTab === 'jobs'">
        <div
          v-if="jobStatus.running"
          class="rounded-md bg-violet-950/60 border border-violet-500/60 p-2.5 flex items-center justify-between"
        >
          <div class="text-xs">
            <div class="font-semibold text-violet-200">外部任务运行中: {{ jobStatus.kind }}</div>
            <div class="text-[10px] text-violet-300/80 font-mono">PID: {{ jobStatus.pid }}</div>
          </div>
          <button
            class="btn-industrial bg-rose-600 hover:bg-rose-500 text-white"
            @click="emit('stop-job')"
          >
            <Square class="w-3 h-3 fill-current" /> 停止
          </button>
        </div>

        <!-- LeRobot Teleop & Record -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="text-xs font-semibold text-sky-300">LeRobot 遥操作与数据采集</div>
          <button
            class="btn-industrial w-full bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700"
            :disabled="jobStatus.running"
            @click="emit('start-job', { kind: 'teleop', params: { display_data: false } })"
          >
            <Radio class="w-3.5 h-3.5 text-sky-400" /> 启动 LeRobot 主从遥操作
          </button>
          <div class="space-y-1.5 pt-1 border-t border-slate-800">
            <input
              v-model="repoId"
              type="text"
              placeholder="数据集 repo_id"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200 font-mono"
            />
            <div class="grid grid-cols-2 gap-1.5">
              <label class="text-[11px] text-slate-400 flex items-center gap-1 bg-slate-900 px-2 py-1 rounded border border-slate-800">
                <span>回合</span>
                <input v-model.number="numEpisodes" type="number" class="w-full bg-transparent text-right text-slate-200 font-mono outline-none" />
              </label>
              <label class="text-[11px] text-slate-400 flex items-center gap-1 bg-slate-900 px-2 py-1 rounded border border-slate-800">
                <span>时长s</span>
                <input v-model.number="episodeTimeS" type="number" class="w-full bg-transparent text-right text-slate-200 font-mono outline-none" />
              </label>
            </div>
            <input
              v-model="taskPrompt"
              type="text"
              placeholder="任务描述"
              class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs text-slate-200"
            />
            <button
              class="btn-industrial w-full bg-sky-600 hover:bg-sky-500 text-white font-semibold"
              :disabled="jobStatus.running"
              @click="emit('start-job', {
                kind: 'record',
                params: { repo_id: repoId, num_episodes: numEpisodes, episode_time_s: episodeTimeS, task: taskPrompt },
              })"
            >
              <Video class="w-3.5 h-3.5" /> 采集训练数据集 (独立终端)
            </button>
          </div>
        </section>

        <!-- Train & Rollout -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="text-xs font-semibold text-emerald-300">策略训练 (ACT+AMP) & 安全推理</div>
          <div class="grid grid-cols-3 gap-1.5">
            <select v-model="trainPolicy" class="bg-slate-900 border border-slate-700 rounded px-1.5 py-1 text-xs text-slate-200">
              <option value="act">ACT</option>
              <option value="diffusion">Diffusion</option>
            </select>
            <input v-model.number="trainBatch" type="number" class="bg-slate-900 border border-slate-700 rounded px-1.5 py-1 text-xs font-mono text-slate-200" title="Batch Size" />
            <input v-model.number="trainSteps" type="number" class="bg-slate-900 border border-slate-700 rounded px-1.5 py-1 text-xs font-mono text-slate-200" title="Steps" />
          </div>
          <button
            class="btn-industrial w-full bg-emerald-700/80 hover:bg-emerald-600 text-white"
            :disabled="jobStatus.running"
            @click="emit('start-job', {
              kind: 'train',
              params: { repo_id: repoId, policy: trainPolicy, batch_size: trainBatch, steps: trainSteps, use_amp: true, image_transforms: true },
            })"
          >
            <Activity class="w-3.5 h-3.5" /> 启动 GPU 训练 (不中断 3D 孪生)
          </button>

          <input
            v-model="rolloutPolicyPath"
            type="text"
            placeholder="pretrained_model 路径"
            class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-[11px] font-mono text-slate-300"
          />
          <button
            class="btn-industrial w-full bg-amber-600/85 hover:bg-amber-500 text-white"
            :disabled="jobStatus.running"
            @click="emit('start-job', { kind: 'rollout', params: { policy_path: rolloutPolicyPath, max_relative_target: 200 } })"
          >
            <Play class="w-3.5 h-3.5" /> 启动真机自主推理 (安全限幅)
          </button>
        </section>

        <!-- gem-ai Jade Sorting Integration -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="text-xs font-semibold text-cyan-300 flex items-center gap-1.5">
            <Sparkles class="w-3.5 h-3.5" /> gem-ai 玉石视觉判类联动
          </div>
          <input
            v-model="gemBackendUrl"
            type="text"
            class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-xs font-mono text-slate-200"
          />
          <div class="grid grid-cols-2 gap-1.5">
            <button
              class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700"
              :disabled="jobStatus.running"
              @click="emit('start-job', { kind: 'check_backend', params: { backend_url: gemBackendUrl } })"
            >
              检测后端
            </button>
            <button
              class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700"
              :disabled="jobStatus.running"
              @click="emit('start-job', { kind: 'classify_once', params: { backend_url: gemBackendUrl, camera: 'wrist' } })"
            >
              单次拍照判类
            </button>
          </div>
          <label class="flex items-center gap-2 text-xs text-slate-400">
            <input v-model="jadeDryRun" type="checkbox" class="rounded border-slate-600 bg-slate-900" />
            仅视觉演练 (--vision-only，不动臂、不写台账)
          </label>
          <button
            class="btn-industrial w-full bg-cyan-600/85 hover:bg-cyan-500 text-white font-semibold"
            :disabled="jobStatus.running"
            @click="emit('start-job', { kind: 'jade_sorting', params: { backend_url: gemBackendUrl, policy_path: rolloutPolicyPath, vision_only: jadeDryRun } })"
          >
            <Sparkles class="w-3.5 h-3.5" /> 启动玉石抓放分拣联动
          </button>
        </section>
      </template>

      <!-- ==================== TAB 3: HARDWARE & LIMITS ==================== -->
      <template v-else>
        <!-- Serial Connection & Zero-Unplug Probe -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="text-xs font-semibold text-sky-300">串口连接与智能探测</div>
          <button
            class="btn-industrial w-full bg-sky-600/25 hover:bg-sky-600/40 text-sky-200 border border-sky-500/40"
            :disabled="busy"
            @click="emit('probe-ports')"
          >
            <Search class="w-3.5 h-3.5" /> 一键免拔线识别主/从臂串口
          </button>

          <div v-if="probedPorts.length" class="space-y-1 text-[11px] font-mono bg-slate-950/70 p-2 rounded border border-slate-800">
            <div v-for="p in probedPorts" :key="p.port" class="flex items-center justify-between">
              <span class="text-slate-200 font-semibold">{{ p.port }}</span>
              <span
                :class="p.role === 'follower' ? 'text-emerald-400' : p.role === 'leader' ? 'text-sky-400' : 'text-slate-500'"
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
              class="btn-industrial bg-emerald-600 hover:bg-emerald-500 text-white"
              :disabled="busy"
              @click="emit('connect', { follower_port: hwFollowerPort, leader_port: hwLeaderPort, connect_leader: connectLeaderAlso })"
            >
              <Plug class="w-3.5 h-3.5" /> 连接机械臂
            </button>
            <button
              class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700"
              :disabled="!telemetry.follower_connected"
              @click="emit('disconnect')"
            >
              <Unplug class="w-3.5 h-3.5" /> 断开释放
            </button>
          </div>
        </section>

        <!-- YAML & Soft Limits -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="text-xs font-semibold text-amber-300">硬件参数与软限位同步</div>
          <div class="grid grid-cols-2 gap-2 text-xs">
            <label class="space-y-1">
              <span class="text-[11px] text-slate-400">从臂串口</span>
              <input v-model="hwFollowerPort" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-1">
              <span class="text-[11px] text-slate-400">主臂串口</span>
              <input v-model="hwLeaderPort" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-1">
              <span class="text-[11px] text-slate-400">全局摄像头</span>
              <input v-model="hwFrontCam" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-1">
              <span class="text-[11px] text-slate-400">夹爪摄像头</span>
              <input v-model="hwWristCam" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-1">
              <span class="text-[11px] text-amber-300">ID2 上限 (4095=不限)</span>
              <input v-model.number="hwId2Limit" type="number" class="w-full bg-slate-900 border border-amber-700/60 rounded px-2 py-1 font-mono text-amber-200" />
            </label>
            <label class="space-y-1">
              <span class="text-[11px] text-slate-400">夹爪张开值</span>
              <input v-model.number="hwOpenGripper" type="number" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
          </div>
          <button
            class="btn-industrial w-full bg-sky-600 hover:bg-sky-500 text-white font-semibold"
            :disabled="busy"
            @click="emit('save-hardware', {
              follower_port: hwFollowerPort,
              leader_port: hwLeaderPort,
              front_cam: hwFrontCam,
              wrist_cam: hwWristCam,
              fps: hwFps,
              id2_max_limit: hwId2Limit,
              open_gripper: hwOpenGripper,
            })"
          >
            <Save class="w-3.5 h-3.5" /> 保存配置并同步全部 YAML
          </button>
        </section>

        <!-- Lightbox Geometry & Calibration (Preview / Clearance Only) -->
        <section class="rounded-md bg-[#0e1624] border border-studio-border/80 p-2.5 space-y-2">
          <div class="flex items-center justify-between">
            <div class="text-xs font-semibold text-cyan-300">灯箱边界与偏移标定 (3D)</div>
            <span
              class="text-[10px] px-1.5 py-0.5 rounded border font-mono"
              :class="lbDraft.calibrated ? 'border-emerald-500/50 text-emerald-300 bg-emerald-500/10' : 'border-amber-500/50 text-amber-300 bg-amber-500/10'"
            >
              {{ lbDraft.calibrated ? '已标定' : '未标定·示意' }}
            </span>
          </div>
          <label class="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer">
            <input v-model="lbDraft.calibrated" type="checkbox" class="rounded bg-slate-900 border-slate-600" />
            <span>已现场卷尺实测（未勾选时不显示推测毫米）</span>
          </label>
          <div class="grid grid-cols-2 gap-1.5 text-xs">
            <label class="space-y-0.5">
              <span class="text-[10px] text-slate-400">内宽 W (AB, mm)</span>
              <input v-model.number="lbDraft.width_mm" type="number" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-0.5">
              <span class="text-[10px] text-slate-400">内深 L (AD, mm)</span>
              <input v-model.number="lbDraft.depth_mm" type="number" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-0.5">
              <span class="text-[10px] text-slate-400">内高 H (mm)</span>
              <input v-model.number="lbDraft.height_mm" type="number" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-0.5">
              <span class="text-[10px] text-slate-400">底板高度 z₀ (mm)</span>
              <input v-model.number="lbDraft.floor_z_mm" type="number" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-0.5">
              <span class="text-[10px] text-amber-300">轴心→入口 OP (mm)</span>
              <input v-model.number="lbDraft.g_mm" type="number" :disabled="!lbDraft.calibrated" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200 disabled:opacity-50" />
            </label>
            <label class="space-y-0.5">
              <span class="text-[10px] text-violet-300">A→垂足 AP (mm)</span>
              <input v-model.number="lbDraft.ap_mm" type="number" :disabled="!lbDraft.calibrated" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200 disabled:opacity-50" />
            </label>
            <label class="space-y-0.5">
              <span class="text-[10px] text-slate-400">偏航角 yaw (°)</span>
              <input v-model.number="lbDraft.yaw_deg" type="number" step="1" class="w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 font-mono text-slate-200" />
            </label>
            <label class="space-y-0.5">
              <span class="text-[10px] text-slate-400">门槛高 / 上帘降 (mm)</span>
              <div class="grid grid-cols-2 gap-1">
                <input v-model.number="lbDraft.threshold_height_mm" type="number" class="w-full bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-slate-200" />
                <input v-model.number="lbDraft.curtain_drop_mm" type="number" class="w-full bg-slate-900 border border-slate-700 rounded px-1.5 py-1 font-mono text-slate-200" />
              </div>
            </label>
          </div>
          <button
            class="btn-industrial w-full bg-cyan-700/80 hover:bg-cyan-600 text-white font-semibold"
            :disabled="busy"
            @click="emit('save-lightbox', { ...lbDraft })"
          >
            <Save class="w-3.5 h-3.5" /> 应用并保存灯箱边界
          </button>
        </section>
      </template>
    </div>
  </aside>
</template>
