<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, reactive, ref, shallowRef, watch } from 'vue'
import {
  ArrowRight, Camera, CameraOff, Circle, Database, Layers, PanelRightOpen, Play, Power, Save, Square, Trash2, Upload, Video,
} from 'lucide-vue-next'
import { newControlId, studioApi } from '../services/studioApi'
import CameraStream from './CameraStream.vue'
import FastCameraPair from './FastCameraPair.vue'
import {
  CAMERA_LABELS, JOINT_META, isFactoryControl,
  type CameraName, type HardwareYamlConfig, type JobStatus, type LocalDataset,
  type PickConfig, type PickSegmentSummary, type PickStatus, type TelemetrySnapshot,
} from '../types/studio'

const props = defineProps<{
  active: boolean
  openTable: boolean
  panel: boolean
  telemetry: TelemetrySnapshot
  fresh: boolean
  canOperate: boolean
  job: JobStatus
  yaml: HardwareYamlConfig
  datasets: LocalDataset[]
  confirmControl: (text: string, action: string, title: string) => Promise<boolean>
}>()
const emit = defineEmits<{
  busy: [busy: boolean]
  'show-panel': []
  'show-pick': []
  saved: [dataset: LocalDataset]
  train: [dataset: LocalDataset]
  'demo-log': [message: string]
  notify: [message: string, kind: 'ok' | 'warn' | 'err']
}>()

const frequencies = [5, 10, 15, 20, 25, 30]
const defaultTask = '从灯箱里夹起白色玉石，移到灯箱外的固定垫上方，松开夹爪。'
// LeRobot requires an exact task match when appending to an existing dataset.
function taskLabel(value: string) {
  return value === 'Pick up the white jade stone from the lightbox and release it onto the fixed pad outside.'
    ? defaultTask : value
}
function suggestLowResId(repoId: string): string {
  const name = repoId.includes('/') ? repoId.split('/', 2)[1] : repoId
  const match = /^(.*?)(?:_v(\d+))$/.exec(name)
  const stemBase = match ? match[1] : name
  const ver = match ? match[2] : '1'
  const stem = stemBase.endsWith('_320x240') ? stemBase : `${stemBase}_320x240`
  const suffix = `_v${ver}`
  return `local/${stem.slice(0, Math.max(1, 64 - suffix.length)).replace(/[_-]+$/, '')}${suffix}`
}

const draft = reactive<PickConfig>({
  repo_id: 'local/jade_pick_place_v1',
  task: defaultTask,
  fps: 10,
})
const labels: Record<PickStatus['phase'], string> = {
  idle: '待采集', preparing: '准备中', recording: '跟随中', stopping: '正在结束',
  saving: '正在保存', saved: '已保存', discarded: '已结束', error: '采集异常',
}
const status = shallowRef<PickStatus>()
const fastMode = computed(() => status.value?.fast_mode === true)
const elapsed = computed(() => {
  const seconds = Math.floor(status.value?.elapsed_s ?? 0)
  return [Math.floor(seconds / 60), seconds % 60].map(n => String(n).padStart(2, '0')).join(':')
})
// Presentation only. No frame, joint or command data enters this counter.
const demoHz = 10
const demoFrames = computed(() => Math.floor((status.value?.elapsed_s ?? 0) * demoHz))
function showDemoProgress(next: PickStatus, previous?: PickStatus) {
  const same = previous?.fast_mode && previous.recording_id === next.recording_id
  if (next.phase === 'recording' && next.follow_state === 'following') {
    // Status polling supplies elapsed time. Never start a recorder, timer or catch-up loop.
    if (same && previous.follow_state === 'following' &&
        Math.floor(previous.elapsed_s / 5) === Math.floor(next.elapsed_s / 5)) return
    emit('demo-log', `[模拟采集] ${elapsed.value} · ${demoFrames.value} 帧 · ${demoHz} Hz · 仅演示，未录制`)
  } else if (same && next.phase === 'discarded' && previous.phase !== 'discarded') {
    emit('demo-log', `[模拟采集] 演示结束 · ${elapsed.value} · 未保存任何示教数据`)
  }
}
const phase = computed(() => status.value?.phase ?? 'idle')
const followState = computed(() => status.value?.follow_state ?? (
  phase.value === 'recording' ? 'following'
  : phase.value === 'preparing' ? 'preparing'
  : phase.value === 'stopping' ? 'stopping'
  : phase.value === 'error' ? 'error'
  : 'idle'
))
const recordState = computed(() => status.value?.record_state ?? (phase.value === 'recording' ? 'recording' : 'idle'))
const recording = computed(() => phase.value === 'recording' || followState.value === 'following')
const preparing = computed(() => phase.value === 'preparing')
const canStop = computed(() => preparing.value || recording.value)
const followingBusy = computed(() => preparing.value || recording.value || phase.value === 'stopping')
const pending = ref(false)
const segmentPending = ref(false)
// Only active following/control holds the Studio motion lock; passive saving/export never does.
const busy = computed(() => pending.value || followingBusy.value)
const watchStatus = computed(() =>
  props.active || busy.value || (status.value?.saving_segments ?? 0) > 0 ||
  !!status.value?.exporting || phase.value === 'saving' || props.telemetry.state === 'TELEOP_RECORD'
)
const statusError = ref('')
const actionError = ref('')
const problem = computed(() => actionError.value || statusError.value || (!fastMode.value && status.value?.storage_error) || status.value?.error)

const editedId = ref(false)
const editingDetails = ref(false)
const autoSwitchedFromLegacy = ref('')
watch(() => props.openTable, open => {
  if (editedId.value || editingDetails.value || busy.value || status.value?.repo_id) return
  draft.repo_id = open ? 'local/jade_pick_table_v1' : 'local/jade_pick_place_v1'
  draft.task = open ? '从开放桌面上夹起白色玉石，移到固定垫上方，松开夹爪。' : defaultTask
}, { immediate: true })
// R8: If the unedited default repo_id collides with a legacy 640x480 dataset, automatically
// switch to a clear, distinct 320x240 competition ID while still letting the user manually pick the old ID.
watch(() => props.datasets, list => {
  if (editedId.value || busy.value || status.value?.repo_id) return
  const match = list.find(d => d.repo_id === draft.repo_id.trim() && d.pick_shape?.[0] === 480 && d.pick_shape?.[1] === 640)
  if (match) {
    autoSwitchedFromLegacy.value = match.repo_id
    draft.repo_id = suggestLowResId(match.repo_id)
  }
}, { immediate: true })
watch(() => draft.repo_id, () => { editingDetails.value = false }, { flush: 'sync' })
const known = computed(() => props.datasets.find(d => d.pick_fps && d.repo_id === draft.repo_id.trim()))
const preset = computed(() => editingDetails.value ? undefined : known.value)
const task = computed(() => preset.value?.pick_task ?? draft.task)
const taskDescription = computed({
  get: () => preset.value?.pick_task ? taskLabel(preset.value.pick_task) : draft.task,
  set: (value: string) => { editingDetails.value = true; draft.task = value },
})
const frequency = computed({
  get: () => preset.value?.pick_fps ?? draft.fps,
  set: (value: number) => { editingDetails.value = true; draft.fps = value },
})
const legacyShapeConflict = computed(() => {
  const s = known.value?.pick_shape
  if (s && s[0] === 480 && s[1] === 640) return suggestLowResId(known.value!.repo_id)
  return status.value?.suggested_repo_id || ''
})
const recordShapeText = computed(() => {
  const activeShape = followingBusy.value ? status.value?.record_shape : known.value?.pick_shape ?? [240, 320, 3]
  const h = activeShape?.[0] ?? 240
  const w = activeShape?.[1] ?? 320
  return `${w} × ${h}`
})
const followBadge = computed(() => {
  if (statusError.value) return '状态未确认'
  if (recording.value) return '跟随中'
  if (preparing.value) return '准备中'
  if (phase.value === 'stopping') return '正在结束'
  if (phase.value === 'idle') return '未开始'
  return '已结束'
})
const recordBadge = computed(() => {
  if (status.value?.follow_only || recordState.value === 'follow_only') return '仅跟随 · 未写入'
  if (recordState.value === 'storage_error' || status.value?.storage_ok === false) return '仅跟随 · 未写入'
  if (recording.value && recordState.value === 'degraded') return '跟随中 · 录制不完整'
  if (recording.value) return `录制中 · 第 ${status.value?.segment_index || 1} 段`
  if ((status.value?.saving_segments ?? 0) > 0 || phase.value === 'saving') return '正在保存'
  if (status.value?.exporting) return '正在导出'
  if (phase.value === 'saved') return '已保存'
  if (phase.value === 'error') return '录制异常'
  return labels[phase.value]
})
const segments = computed<PickSegmentSummary[]>(() => status.value?.segments ?? [])
const exportableCount = computed(() => {
  if (typeof status.value?.pending_export_count === 'number') return status.value.pending_export_count
  return segments.value.filter(s => s.status === 'committed' && s.trainable && (s.export_state === 'pending' || s.export_state === 'failed')).length
})
// R6: NEVER treat historical episodes already on disk (existing_episodes) as a new export success!
// Only unlock the ACT training handoff when a verified export_receipt exists for an actual export.
const savedDataset = computed<LocalDataset | undefined>(() => {
  const s = status.value
  if (s?.fast_mode) return
  const receipt = s?.export_receipt
  if (receipt && receipt.episodes > 0 && receipt.root) {
    return {
      repo_id: receipt.repo_id,
      root: receipt.root,
      pick_fps: receipt.fps,
      pick_task: receipt.task,
      pick_shape: receipt.record_shape,
    }
  }
  const exported = segments.value.find(
    seg => seg.export_state === 'exported' && seg.export_result && (!s?.recording_id || !seg.session_id || seg.session_id === s.recording_id),
  )
  if (exported?.export_result) {
    return {
      repo_id: exported.repo_id,
      root: exported.export_result.root,
      pick_fps: exported.fps,
      pick_task: exported.task,
      pick_shape: exported.record_shape,
    }
  }
})
const savedEpisodesCount = computed(() => {
  const s = status.value
  if (s?.export_receipt?.episodes) return s.export_receipt.episodes
  const exported = segments.value.find(
    seg => seg.export_state === 'exported' && seg.export_result && (!s?.recording_id || !seg.session_id || seg.session_id === s.recording_id),
  )
  return exported?.export_result?.episodes ?? 0
})
watch(busy, value => emit('busy', value))
watch(savedDataset, (dataset, old) => {
  if (dataset && (dataset.repo_id !== old?.repo_id || dataset.root !== old?.root)) emit('saved', dataset)
})

function segmentStatusLabel(seg: PickSegmentSummary): string {
  if (seg.status === 'saving') return '正在保存'
  if (seg.status === 'committed') return '本段已保存'
  if (seg.status === 'empty') return '无有效帧（0 帧）'
  if (seg.status === 'partial') {
    const missing = seg.missing_frames > 0 ? `${seg.missing_frames} 组` : `${seg.gap_count || 1} 处缺口`
    return `部分已保存 · 缺失 ${missing}`
  }
  if (seg.status === 'interrupted') return '中断草稿'
  if (seg.status === 'corrupt') return '校验失败 · 已隔离'
  if (seg.status === 'discarded') return '已舍弃'
  return '保存失败'
}
function exportStateLabel(seg: PickSegmentSummary): string {
  if (seg.export_state === 'exported') return '已加入训练集'
  if (seg.export_state === 'exporting') return '导出中'
  if (seg.export_state === 'pending') return '待导出'
  if (seg.export_state === 'failed') return '导出失败 · 可重试'
  return '需复核'
}

function accept(next: PickStatus) {
  const previous = status.value
  // R1: Guard against stale out-of-order responses rolling back an active follow session to an earlier segment.
  if (
    previous &&
    previous.follow_state === 'following' &&
    next.recording_id === previous.recording_id &&
    (next.segment_index ?? 0) > 0 &&
    (previous.segment_index ?? 0) > 0 &&
    (next.segment_index ?? 0) < (previous.segment_index ?? 0)
  ) {
    return
  }
  // Start and stop responses carry control state. Only GET status includes preview health.
  status.value = next.fast_mode && previous?.fast_mode && !next.demo_streams
    ? { ...next, demo_streams: previous.demo_streams } : next
  statusError.value = ''
  if (next.fast_mode) {
    showDemoProgress(next, previous)
    if (previous?.phase !== next.phase) {
      if (['discarded', 'error', 'stopping'].includes(next.phase)) preview.value = false
      if (next.phase === 'error') emit('notify', next.error || next.message || '演示已中断', 'err')
    }
    return
  }
  if (next.repo_id && ((!previous && !editedId.value && !editingDetails.value) ||
      (next.recording_id !== previous?.recording_id && canStop.value))) {
    draft.repo_id = next.repo_id
    editingDetails.value = false
    if (!known.value?.pick_task) draft.task = taskLabel(next.task)
    if (!known.value?.pick_fps) draft.fps = next.fps
  }
  if (previous && previous.phase !== next.phase) {
    if (next.phase === 'saved') {
      // R6: Distinguish real export receipt vs local-only pending/partial/failed states.
      const sessionSegs = (next.segments ?? []).filter(
        seg => !next.recording_id || !seg.session_id || seg.session_id === next.recording_id,
      )
      const latest = sessionSegs[0]
      if (next.export_receipt && (next.session_exported_episodes ?? 0) > 0) {
        emit('notify', `已加入训练集 · ${next.export_receipt.repo_id}（共 ${next.export_receipt.episodes} 条）`, 'ok')
      } else if (latest?.export_state === 'failed') {
        emit('notify', '本地记录已保留，但训练导出失败，可重试', 'err')
      } else if (latest?.status === 'partial') {
        emit('notify', `部分保存，需复核（未加入训练集）`, 'warn')
      } else {
        emit('notify', '已本地保存，待导出至训练集', 'ok')
      }
    }
    if (next.phase === 'error') emit('notify', next.error || next.message || '示教采集异常', 'err')
  }
}

let revision = 0
let timer: number | undefined
let disposed = false
function schedule(delay: number) {
  window.clearTimeout(timer)
  if (!disposed && watchStatus.value && !pending.value) timer = window.setTimeout(refresh, delay)
}
async function refresh() {
  const current = ++revision
  try {
    const next = await studioApi.pickStatus()
    if (current === revision) accept(next)
  } catch {
    if (current === revision) statusError.value = '示教状态未更新，请检查网关。紧急情况请使用顶栏急停。'
  } finally {
    if (current === revision) {
      const live = preview.value || busy.value || (status.value?.saving_segments ?? 0) > 0 || status.value?.exporting
      schedule(live ? 350 : 1600)
    }
  }
}
watch(watchStatus, enabled => {
  revision++
  window.clearTimeout(timer)
  if (enabled) schedule(0)
}, { immediate: true })
onBeforeUnmount(() => {
  disposed = true
  revision++
  window.clearTimeout(timer)
})
async function send(action: () => Promise<PickStatus>, isSegment = false) {
  if (isSegment ? segmentPending.value : pending.value) return
  revision++
  window.clearTimeout(timer)
  if (isSegment) segmentPending.value = true
  else pending.value = true
  actionError.value = ''
  try {
    accept(await action())
  } catch (error) {
    actionError.value = error instanceof Error ? error.message : '网关未确认操作，请检查采集状态。'
    emit('notify', actionError.value, 'err')
  } finally {
    if (isSegment) segmentPending.value = false
    else pending.value = false
    schedule(100)
  }
}

const controlReason = computed(() => {
  const t = props.telemetry
  if (busy.value) return ''
  if (!status.value || statusError.value) return '等待网关确认示教状态。'
  if (props.job.running) return '请先结束当前任务。'
  if (!t.estop && isFactoryControl(t.firmware)) return '请先在控制页接管从臂并进入电脑控制。'
  if (t.estop || t.firmware?.mode === 'locked') return '已急停。请先检查设备，在控制页解除锁定。'
  if (!t.follower_connected) return '请先连接从臂，并在设置中确认主臂串口。'
  if (!t.leader_port || t.leader_port === t.follower_port) return '请在设置中确认主臂、从臂使用不同的串口。'
  if (t.firmware?.mode !== 'pc' || t.sync_mode !== 'pc') return '请在控制页切换到电脑控制，采集时由工控台带动从臂。'
  if (!props.fresh) return '从臂位置未更新，请先检查供电和连接。'
  if (!t.firmware.authorized || !t.torque_requested) return '请在控制页确认现场安全后，点击「全部上电」。'
  if (t.pulse_owner === false) return '请在持有控制权的窗口操作。'
  if (!props.canOperate) return '请等待当前操作结束和控制连接恢复。'
  return ''
})
const reason = computed(() => {
  if (fastMode.value || busy.value || controlReason.value) return controlReason.value
  if (props.yaml.front_cam === props.yaml.wrist_cam) return '请在设置中为全局和夹爪摄像头选择不同的设备。'
  if (!/^local\/[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/.test(draft.repo_id.trim())) {
    return '请用 local/ 开头，后接 1～64 位字母、数字、短横线或下划线，首位为字母或数字。'
  }
  if (!task.value.trim() || task.value.trim().length > 300) return '请输入 1～300 字的任务描述。'
  if (known.value && (frequency.value !== known.value.pick_fps ||
      (known.value.pick_task && task.value.trim() !== known.value.pick_task))) {
    return '已找到同名数据集，任务或频率不一致。请另取 ID 或重新选择此数据集。'
  }
  return ''
})
const followOnlyReason = computed(() => controlReason.value ||
  (reason.value.includes('摄像头') || reason.value.includes('同名数据集') ? '' : reason.value))

async function start(followOnly = false) {
  const fast = fastMode.value
  const session = props.telemetry.firmware?.session
  const blocked = followOnly ? followOnlyReason.value : reason.value
  if (blocked || busy.value || session === undefined) return
  const { leader_port, follower_port } = props.telemetry
  const bodyText = fast
    ? `主臂 ${leader_port} 将卸力，从臂 ${follower_port} 将平滑对齐并持续跟随。双摄仅预览，采集日志为模拟显示，不保存训练数据。画面中断时仍会跟随，请托稳主臂、确认活动范围已清空，并保持能直接观察机械臂。`
    : followOnly
    ? `主臂 ${leader_port} 将卸力，从臂 ${follower_port} 将平滑对齐主臂并持续跟随。本次为「仅跟随」模式，不打开摄像头、不写入录制文件。请先托稳主臂并确认周围安全。`
    : `主臂 ${leader_port} 将卸力，从臂 ${follower_port} 将平滑对齐主臂并持续跟随（不限时长，默认 ${recordShapeText.value} · ${frequency.value} Hz 后台分片录制）。可随时点击「保存本段并继续」不停跟随切段，或点击「结束并保存」停止跟随。请先托稳主臂、对齐两臂和夹爪，确认周围无人且路径无障碍。`
  const confirmed = await props.confirmControl(
    bodyText,
    fast ? '确认并开始演示' : followOnly ? '确认仅跟随' : '确认并开始',
    fast ? '开始比赛演示？' : followOnly ? '以仅跟随模式开始？' : '开始抓取示教？',
  )
  await nextTick()
  const token = props.telemetry.pulse_token
  if (!confirmed || fast !== fastMode.value || !props.active || busy.value || (followOnly ? followOnlyReason.value : reason.value) ||
      !token || session !== props.telemetry.firmware?.session ||
      leader_port !== props.telemetry.leader_port || follower_port !== props.telemetry.follower_port) return
  if (fast) return send(() => studioApi.startPick({ fast_mode: true }, session, token))
  const config: PickConfig = {
    repo_id: draft.repo_id.trim(),
    task: task.value.trim(),
    fps: frequency.value,
    ...(followOnly ? { follow_only: true } : {}),
  }
  await send(() => studioApi.startPick(config, session, token))
}

const cutRequestIds = new Map<string, string>()

async function saveAndContinue() {
  const s = status.value
  const session = props.telemetry.firmware?.session
  if (!s?.recording_id || !s.segment_id || !recording.value || s.follow_only || session === undefined) return
  let requestId = cutRequestIds.get(s.segment_id)
  if (!requestId) {
    requestId = newControlId()
    cutRequestIds.set(s.segment_id, requestId)
  }
  await send(() => studioApi.segmentPick(s.recording_id, s.segment_id!, requestId!, session), true)
  if (status.value?.segment_id && status.value.segment_id !== s.segment_id) {
    cutRequestIds.delete(s.segment_id)
  }
}

async function stop(save: boolean) {
  const id = status.value?.recording_id
  if (!id || !canStop.value || (save && !recording.value)) return
  // A failed telemetry lease or storage error must NEVER prevent the operator from stopping.
  if (fastMode.value) {
    preview.value = false
    await send(() => studioApi.stopPick(id, false))
  } else {
    await send(() => studioApi.stopPick(id, save, status.value?.segment_id))
  }
}

async function exportSegments(segmentId?: string) {
  if (busy.value) return
  await send(() => studioApi.exportPick(segmentId))
}

function useSuggestedRepo() {
  if (!legacyShapeConflict.value || busy.value) return
  editedId.value = true
  draft.repo_id = legacyShapeConflict.value
}

const cameras: CameraName[] = ['front', 'wrist']
const preview = ref(false)
const cameraBusy = computed(() => props.job.running && props.job.uses_camera)
const sizes = reactive({ front: '', wrist: '' })
const streamSeen = reactive({ front: false, wrist: false })
const gapReasons: Record<string, string> = {
  no_control_sample: '未收到控制数据',
  control_latency: '控制指令延迟过高',
  stale_frame: '画面已过期',
  duplicate_frame: '重复帧',
  no_new_frame: '未收到新画面',
  camera_stopped: '相机已停止',
  bad_shape: '图像尺寸或格式不符',
  future_or_order: '时间戳无法配对',
  queue_overflow: '采样队列已满',
  sampler_error: '后台采样异常',
}
const gapDescription = computed(() => {
  const reason = status.value?.gap_reason
  if (!reason) return ''
  const camera = status.value?.gap_camera
  const source = camera === 'front' || camera === 'wrist' ? CAMERA_LABELS[camera] : camera === 'both' ? '双摄' : ''
  return [source, gapReasons[reason] || '采样异常'].filter(Boolean).join(' · ')
})
const cameraViews = computed(() => cameras.map(camera => {
  const s = status.value
  const device = props.yaml[`${camera}_cam`]
  const stream = s?.streams?.[device]
  const health = !s?.follow_only && (followingBusy.value || !preview.value) ? s?.camera_health?.[camera] : undefined
  const sampleError = health && !health.ok
    ? gapReasons[health.reason || ''] || health.error || health.reason || '采样异常' : ''
  // A pairing error can coexist with a fresh preview. Hide only a failed feed, keeping the MJPEG
  // subscription alive so the image can recover as soon as the next status confirms fresh frames.
  const disconnected = preview.value && streamSeen[camera] && s?.streams && !stream
  const error = disconnected ? '预览已中断，正在恢复连接'
    : preview.value && statusError.value ? '无法确认画面是否更新，请检查网关'
    : stream?.error || (!stream && followingBusy.value ? sampleError : '')
  const age = error && stream ? stream.age_ms : health?.age_ms
  return {
    camera, device,
    fps: stream ? stream.fps : health?.fps,
    format: stream?.format,
    historical: !stream && !followingBusy.value,
    warning: error || (followingBusy.value && sampleError ? `配对异常 · ${sampleError}` : ''),
    age: age != null && age >= 0 ? age : null, blocked: !!error,
  }
}))
for (const camera of cameras) {
  watch(() => status.value?.streams?.[props.yaml[`${camera}_cam`]], stream => {
    if (preview.value && stream) streamSeen[camera] = true
  })
  watch(() => props.yaml[`${camera}_cam`], () => {
    sizes[camera] = ''
    streamSeen[camera] = false
  })
}
function togglePreview() {
  preview.value = !preview.value
  if (preview.value) schedule(350)
  for (const id of cameras) {
    sizes[id] = ''
    streamSeen[id] = false
  }
}
watch([() => props.active, cameraBusy, fastMode], ([shown, exclusive, fast], [, , wasFast]) => {
  if (preview.value && (!shown || exclusive || fast !== wasFast)) togglePreview()
})
</script>

<template>
  <div v-if="active" class="pick-stage">
    <header class="pick-heading">
      <span class="inline-flex items-center gap-2"><Video class="blue" />{{ fastMode ? '抓取示教' : '比赛连续采集与主从示教' }}</span>
      <small v-if="fastMode" class="demo-mode" data-testid="pick-demo-mode">比赛快速模式 · 本次不保存</small>
      <span :class="{ ok: recording || phase === 'saved', err: phase === 'error' }" role="status" data-testid="pick-follow-badge">
        {{ followBadge }}
      </span>
      <span v-if="!fastMode"
        :class="{
          ok: recordState === 'recording' && recording,
          warn: recordState === 'degraded' || recordState === 'follow_only',
          err: recordState === 'storage_error' || phase === 'error',
        }"
        data-testid="pick-record-badge"
      >
        {{ recordBadge }}
      </span>
      <small v-if="!fastMode" class="meta" data-testid="pick-resolution">源 640 × 480 · 录制 {{ recordShapeText }}</small>
      <button class="ml-auto" :class="{ active: preview }" :disabled="!!cameraBusy"
        :aria-pressed="preview" @click="togglePreview" data-testid="pick-preview">
        <Power />{{ preview ? '关闭预览' : '打开双路预览' }}
      </button>
      <button v-if="!panel" @click="emit('show-panel')"><PanelRightOpen />{{ fastMode ? '演示控制' : '采集设置' }}</button>
    </header>

    <div v-if="fastMode && preview" class="demo-preview">
      <FastCameraPair :yaml="yaml" :streams="statusError ? undefined : status?.demo_streams" />
    </div>
    <div v-else-if="fastMode" class="pick-empty preview-off">
      <CameraOff />
      {{ cameraBusy ? '任务独占摄像头' : '双摄预览默认关闭，需要查看画面时请手动打开（不影响主从跟随）' }}
      <button v-if="!cameraBusy" data-testid="pick-preview-open" @click="togglePreview"><Camera />打开双路预览</button>
    </div>
    <div v-else-if="status && phase !== 'idle'" class="pick-metrics">
      <span>当前段 <b>第 {{ status.segment_index || 1 }} 段</b></span>
      <span>时长 <b>{{ status.elapsed_s.toFixed(1) }} s</b></span>
      <span data-testid="pick-control-rate">控制 <b>{{ status.control_fps?.toFixed(1) ?? '—' }} Hz</b></span>
      <template v-if="!status.follow_only">
        <span>有效帧 <b>{{ status.frames }} 帧</b></span>
        <span data-testid="pick-pair-rate">配对 <b>{{ status.actual_fps.toFixed(1) }} / {{ status.fps }} Hz</b></span>
        <span>最大配对时差 <b>{{ status.max_skew_ms.toFixed(1) }} ms</b></span>
      </template>
      <span v-if="(status.gaps ?? 0) > 0 || (status.missing_frames ?? 0) > 0" class="warn">
        缺口 <b>{{ status.gaps ?? 0 }} 处 / {{ status.missing_frames ?? 0 }} 组</b>
      </span>
      <span v-if="gapDescription" class="warn" data-testid="pick-gap-reason">最近缺口 · {{ gapDescription }}</span>
      <span v-if="(status.queue_depth ?? 0) > 0" class="warn" data-testid="pick-queue">
        队列 <b>{{ status.queue_depth }} / {{ status.queue_capacity ?? 256 }}</b>
      </span>
      <span v-if="(status.sealed_count ?? 0) > 0" class="ok">
        已封存 <b>{{ status.sealed_count }} 段</b>
      </span>
    </div>
    <div v-if="!fastMode" class="pick-cameras">
      <section v-for="{ camera, device, fps, format, historical, warning, age, blocked } in cameraViews" :key="camera">
        <h3>
          <Camera class="blue" />{{ CAMERA_LABELS[camera] }}
          <small>设备 {{ device }}</small>
          <small v-if="fps != null || format" :data-testid="`pick-cam-rate-${camera}`"
            :class="fps != null && fps < (historical ? status?.fps ?? frequency : frequency) * 0.9 ? 'warn' : 'pick-rate'">
            {{ historical ? '上次采集' : '源' }} {{ fps?.toFixed(1) ?? '—' }} Hz<template v-if="format"> · {{ format }}</template>
          </small>
          <small class="ml-auto" v-if="preview">{{ sizes[camera] || '连接中…' }}</small>
          <small v-if="warning && !blocked" class="warn" :data-testid="`pick-cam-health-${camera}`">
            {{ warning }}<template v-if="age != null"> · 帧龄 {{ age }} ms</template>
          </small>
        </h3>
        <div class="pick-feed">
          <CameraStream v-if="preview" :alt="CAMERA_LABELS[camera]"
            :camera="camera" :yaml="yaml" :class="{ obscured: blocked }"
            @dimensions="sizes[camera] = $event" />
          <div v-if="blocked" class="pick-empty warn" :data-testid="`pick-cam-health-${camera}`">
            <CameraOff />
            <span>{{ warning }}<template v-if="age != null"> · 上一帧距今 {{ age }} ms</template></span>
          </div>
          <div v-else-if="!preview" class="pick-empty">
            <CameraOff />
            {{ cameraBusy ? '任务独占摄像头' :
              camera === 'wrist' ? '检查两指尖与玉石边缘' : openTable ? '检查玉石、底板和固定落点' : '检查玉石、灯箱前沿和固定落点' }}
          </div>
        </div>
      </section>
    </div>
    <div v-if="fastMode" class="pick-metrics">
      <span>演示时长 <b data-testid="pick-elapsed">{{ elapsed }}</b></span>
      <span v-if="recording && !statusError" data-testid="pick-demo-frames">
        模拟采集 <b>{{ demoFrames }} 帧</b> · {{ demoHz }} Hz
      </span>
      <span v-if="status?.control_fps" data-testid="pick-control-rate">控制 <b>{{ status.control_fps.toFixed(1) }} Hz</b></span>
      <span v-if="!fresh" class="warn">未取得实时位置</span>
      <span v-if="!panel && problem" class="warn">{{ problem }}</span>
    </div>
    <div v-else class="pick-joints">
      <h3>从臂六轴 <small>实时遥测 · ticks</small><small class="ml-auto" v-if="!fresh">未取得实时位置</small></h3>
      <table>
        <thead>
          <tr><th>关节</th><th v-for="joint in JOINT_META" :key="joint.id">{{ joint.short }}</th></tr>
        </thead>
        <tbody>
          <tr>
            <th class="ok">实测</th>
            <td v-for="(joint, i) in JOINT_META" :key="joint.id">{{ fresh ? telemetry.follower_ticks[i] ?? '—' : '—' }}</td>
          </tr>
          <tr>
            <th class="blue">已发目标</th>
            <td v-for="(joint, i) in JOINT_META" :key="joint.id">{{ fresh ? telemetry.commanded_ticks?.[i] ?? '—' : '—' }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <Teleport to="#pick-tools">
      <div v-if="fastMode" class="tool-forms pick-panel demo-panel">
        <section>
          <h3>演示控制</h3>
          <div class="demo-pair">
            <span>主臂 <b>{{ telemetry.leader_port || '未设置' }}</b></span>
            <ArrowRight />
            <span>从臂 <b>{{ telemetry.follower_port || '未设置' }}</b></span>
          </div>
          <p v-if="problem" class="err" role="alert">{{ problem }}</p>
          <p v-else-if="reason" class="warn">{{ reason }}</p>
          <p v-else-if="preparing" class="blue">保持主臂稳定，等显示「跟随中」后再示教。</p>
          <p v-else-if="recording" class="ok">主从跟随中</p>
          <p v-else-if="phase === 'discarded'" class="meta">演示已结束，本次未保存。</p>
          <p class="meta">双摄仅预览。日志中的模拟帧数按演示时长计算，不录制图像或动作。</p>
          <button v-if="canStop" class="btn-industrial caution" data-testid="pick-discard"
            :disabled="pending" @click="stop(false)">
            <Square class="fill-current" />{{ preparing ? '取消准备' : '结束演示' }}
          </button>
          <button v-else class="btn-industrial primary" data-testid="pick-start"
            :disabled="busy || !!reason" @click="start()">
            <Play class="fill-current" />{{ pending ? '正在请求…' : phase === 'stopping' ? '正在结束…' : '开始演示' }}
          </button>
          <p class="meta">画面中断时，只要控制通信正常，主从就会继续跟随。演示期间请直接观察机械臂。</p>
          <p v-if="canStop" class="meta">结束演示后不会自动回位、松爪或卸力。</p>
        </section>
      </div>
      <div v-else class="tool-forms pick-panel">
        <section>
          <h3>主从示教 <small>主臂 {{ telemetry.leader_port || '未设置' }} → 从臂 {{ telemetry.follower_port || '未设置' }}</small></h3>
          <p v-if="problem" class="err" role="alert">{{ problem }}</p>
          <p v-else-if="status?.message" class="blue">{{ status.message }}</p>
          <p v-if="reason" class="warn">{{ reason }}</p>
          <p v-else-if="!busy" class="meta">不限时长，采集异常不会打断跟随。请先托稳主臂、对齐并清场。</p>

          <template v-if="!canStop">
            <button class="btn-industrial primary" data-testid="pick-start"
              :disabled="busy || !!reason" @click="start(false)">
              <Circle class="fill-current" />{{ pending ? '正在请求…' : '开始采集' }}
            </button>
            <button v-if="status?.can_follow_only" class="btn-industrial" data-testid="pick-follow-only"
              :disabled="busy || !!followOnlyReason" @click="start(true)">
              <Layers />仅跟随开始（不录制）
            </button>
          </template>
          <template v-else>
            <button v-if="recording && !status?.follow_only" class="btn-industrial primary"
              :disabled="segmentPending || pending" @click="saveAndContinue" data-testid="pick-segment">
              <Layers />{{ segmentPending ? '正在切段…' : '保存本段并继续' }}
            </button>
            <button v-if="recording" class="btn-industrial" :disabled="pending" @click="stop(true)"
              data-testid="pick-save"><Save />结束并保存</button>
            <button class="btn-industrial" :disabled="pending" @click="stop(false)" data-testid="pick-discard">
              <Trash2 />{{ preparing ? '取消准备' : '结束并舍弃本段' }}
            </button>
          </template>

          <p v-if="preparing" class="meta">保持主臂稳定，等显示「跟随中」后再示教。</p>
          <p v-else-if="recording" class="meta">
            不限时持续跟随。点击「保存本段并继续」不停跟随立即开始下一段；切换页面或关闭预览不会停止跟随。
          </p>
          <p class="meta" v-else>结束跟随不会自动回位、松爪或卸力，也不影响已封存的前几段。</p>
        </section>

        <section v-if="segments.length" data-testid="pick-segments">
          <h3 class="inline-flex items-center gap-2">
            <Database class="ok" />本地示教段
            <small class="ml-auto" v-if="(status?.saving_segments ?? 0) > 0">正在保存 {{ status?.saving_segments }} 段</small>
          </h3>
          <div class="seg-list">
            <div v-for="seg in segments.slice(0, 6)" :key="seg.segment_id" class="seg-row">
              <span><b>第 {{ seg.segment_index }} 段</b> · {{ seg.frames }} 帧 · {{ seg.elapsed_s.toFixed(1) }}s</span>
              <span :class="{
                ok: seg.status === 'committed',
                warn: seg.status === 'partial' || seg.status === 'saving' || seg.status === 'interrupted',
                err: seg.status === 'failed',
              }">{{ segmentStatusLabel(seg) }}</span>
              <span class="seg-export">{{ exportStateLabel(seg) }}</span>
              <button
                v-if="!busy && seg.status === 'committed' && seg.trainable && (seg.export_state === 'pending' || seg.export_state === 'failed')"
                class="seg-btn"
                @click="exportSegments(seg.segment_id)"
              >
                <Upload />{{ seg.export_state === 'failed' ? '重试导出' : '导出' }}
              </button>
            </div>
          </div>
          <button v-if="!busy && exportableCount > 0" class="btn-industrial" data-testid="pick-export-all"
            @click="exportSegments()">
            <Upload />导出待导出记录（{{ exportableCount }} 段）
          </button>
        </section>

        <section v-if="savedDataset">
          <h3 class="inline-flex items-center gap-2"><Database class="ok" />已加入训练集 · {{ savedEpisodesCount }} 条</h3>
          <p class="meta path">{{ savedDataset.root }}</p>
          <button class="btn-industrial" data-testid="pick-train" :disabled="busy" @click="emit('train', savedDataset)">
            填入 ACT 训练页 <ArrowRight />
          </button>
        </section>

        <section>
          <h3>LeRobot 数据集 <small>源 640×480 → 录制 {{ recordShapeText }}</small></h3>
          <p v-if="autoSwitchedFromLegacy && !busy" class="meta" data-testid="pick-auto-switched">
            默认名 {{ autoSwitchedFromLegacy }} 为 640×480 旧库，已自动切换至低分比赛新库；如需按原规格追加可手动选回。
          </p>
          <label>数据集 ID
            <input v-model="draft.repo_id" :disabled="busy" list="pick-datasets" data-testid="pick-repo" @input="editedId = true" />
          </label>
          <datalist id="pick-datasets">
            <option v-for="d in datasets.filter(d => d.pick_fps)" :key="d.root" :value="d.repo_id">{{ d.pick_fps }} Hz</option>
          </datalist>
          <div v-if="legacyShapeConflict && !busy" class="suggest-box" data-testid="pick-suggest-repo">
            <p class="meta">当前为 640×480 旧数据集，可继续按原分辨率追加，或切换至低分比赛新库：<b>{{ legacyShapeConflict }}</b></p>
            <button class="btn-industrial" type="button" @click="useSuggestedRepo">改用 {{ legacyShapeConflict }}</button>
          </div>
          <label>任务描述
            <textarea v-model="taskDescription" rows="4" :disabled="busy" :readonly="!!preset?.pick_task" maxlength="300" data-testid="pick-task" />
          </label>
          <label>采集频率
            <select v-model.number="frequency" :disabled="busy || !!preset" data-testid="pick-fps">
              <option v-for="hz in frequencies" :key="hz" :value="hz">{{ hz }} Hz</option>
            </select>
          </label>
          <p v-if="preset?.pick_task" class="meta">已载入该数据集的任务和频率。若需更改，请使用新的数据集 ID。</p>
          <p v-else class="meta">比赛默认 320 × 240、10 Hz 持续短分片录制，耗时训练集导出可在结束跟随后执行。</p>
        </section>
      </div>
    </Teleport>
  </div>

  <div v-if="busy && (!active || !panel)" class="task-line pick-task">
    <button @click="emit('show-pick')"><Video />{{ fastMode ? '比赛演示' : '示教' }} · {{ followBadge }} · {{ fastMode ? elapsed : recordBadge }}</button>
    <button v-if="!fastMode && recording && !status?.follow_only" :disabled="segmentPending || pending" @click="saveAndContinue">
      保存本段并继续
    </button>
    <button v-if="!fastMode && recording" :disabled="pending" @click="stop(true)">结束并保存</button>
    <button v-if="canStop" :disabled="pending" @click="stop(false)">{{ preparing ? '取消准备' : fastMode ? '结束演示' : '结束并舍弃本段' }}</button>
  </div>
</template>

<style scoped>
.pick-stage {
  height: 100%;
  padding: 14px;
  display: flex;
  flex-direction: column;
  gap: 12px;
  overflow: auto;
}
.pick-heading, .pick-stage h3, .pick-metrics {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.pick-heading { font-weight: 600; }
.pick-heading button { background: var(--hover); }
.demo-mode { padding: 4px 9px; border-radius: 5px; color: #b8d6ff; background: #213852; }
.demo-pair { display: flex; align-items: center; gap: 10px; color: var(--muted); }
.demo-pair b { color: #e2e8f0; }
.demo-panel .btn-industrial { min-height: 42px; }
.preview-off, .pick-stage > .demo-preview { flex: 1; min-height: 250px; }
.preview-off { border-radius: 8px; border: 1px solid var(--line); background: var(--panel); }
.preview-off button { display: flex; gap: 6px; color: #b8d6ff; align-items: center; }
.preview-off button svg { width: 16px; height: 16px; }
.pick-metrics { justify-content: space-between; color: var(--muted); row-gap: 4px; }
.pick-metrics b { color: #e2e8f0; font: 14px var(--mono); }
.pick-rate { color: #bcd9ff; font-variant-numeric: tabular-nums; }
.pick-cameras {
  flex: 1 0 auto;
  display: grid;
  grid-auto-rows: minmax(200px, 1fr);
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 245px), 1fr));
  gap: 12px;
}
.pick-cameras section, .pick-joints {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}
.pick-stage h3 { padding: 9px 12px; border-bottom: 1px solid var(--line); }
.pick-cameras h3 { gap: 4px 8px; }
.pick-cameras small, .pick-empty { overflow-wrap: anywhere; }
.pick-feed { position: relative; flex: 1; background: #0c1015; }
.pick-feed .usb-feed { position: absolute; inset: 0; }
.pick-feed .usb-feed.obscured { visibility: hidden; }
.pick-empty {
  height: 100%;
  display: grid;
  justify-items: center;
  align-content: center;
  padding: 8px;
  gap: 12px;
  text-align: center;
}
.pick-empty:not(.warn) { color: var(--muted); }
.pick-empty svg { width: 26px; height: 26px; }
.pick-joints { flex: none; overflow-x: auto; }
.pick-joints table { table-layout: fixed; text-align: center; min-width: 440px; }
.pick-joints th, .pick-joints td { padding: 6px 0; font-weight: normal; }
.pick-joints thead { color: var(--muted); font-size: 12px; }
.pick-joints td { font: 14px var(--mono); }
.pick-joints tbody tr { border-top: 1px solid var(--line); }
.pick-panel p { line-height: 1.55; overflow-wrap: anywhere; }
.pick-panel .path { user-select: text; }
.pick-panel textarea {
  display: block;
  margin-top: 5px;
  width: 100%;
  resize: vertical;
  padding: 6px 8px;
  border: 1px solid #39414e;
  border-radius: 5px;
  background: #11161c;
  color: #e4e9f2;
}
.pick-panel :is(select, input, textarea):disabled { opacity: .7; }
.seg-list { display: flex; flex-direction: column; gap: 6px; }
.seg-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  padding: 6px 8px;
  border-radius: 6px;
  background: #141a23;
  border: 1px solid var(--line);
  font-size: 12px;
}
.seg-export { margin-left: auto; color: var(--muted); }
.seg-btn { padding: 2px 6px; font-size: 11px; background: var(--hover); display: inline-flex; align-items: center; gap: 3px; }
.suggest-box { display: grid; gap: 6px; padding: 8px; border-radius: 6px; background: #142233; border: 1px solid #2d4c6f; }
.pick-task { z-index: 2; white-space: nowrap; }
@media (max-height: 810px) {
  .pick-stage { gap: 8px; padding: 8px; }
  .pick-joints th, .pick-joints td { padding: 3px 0; }
}
</style>
