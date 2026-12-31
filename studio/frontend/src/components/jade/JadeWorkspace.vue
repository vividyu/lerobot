<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import { CheckCircle2, RefreshCw, Square, X } from 'lucide-vue-next'
import { studioApi } from '../../services/studioApi'
import { segmentation, modelLabel, type Confirm, type Sample, type SegStatus, type Task, type Version } from '../../services/segmentation'
import { wristScope, type TableConfig } from '../../services/colorSort'
import type { JobStatus, LogEntry } from '../../types/studio'
import SamplePanel from './SamplePanel.vue'
import TrainPanel from './TrainPanel.vue'
import ReviewPanel from './ReviewPanel.vue'
import './jade.css'

const props = defineProps<{
  active: boolean
  contestTable?: TableConfig | null
  autoRequest: number
  blocked: string
  job: JobStatus
  logs: LogEntry[]
  confirmControl: Confirm
}>()
const emit = defineEmits<{
  job: [status: JobStatus]
  busy: [busy: boolean]
  notify: [message: string, kind: 'ok' | 'warn' | 'err']
}>()
const steps = { collect: '采集', annotate: '标注', train: '训练', validate: '验证', deploy: '部署' } as const
const step = ref<keyof typeof steps>('collect')
const samples = shallowRef<Sample[]>([])
const versions = shallowRef<Version[]>([])
const status = shallowRef<SegStatus>()
const model = ref('')
const opened = ref(false)
const dirty = ref(false)
const taskLabel = ref('')
const problem = ref('')
const statusError = ref('')
const pending = computed(() => !!taskLabel.value)
const training = computed(() => props.job.running && props.job.kind === 'yolo_train')
const reviewing = computed(() => step.value === 'validate' || step.value === 'deploy')
const editing = computed(() => step.value === 'collect' || step.value === 'annotate')
const reviewed = computed(() => samples.value.filter(s => s.reviewed).length)
const run = computed(() => status.value?.runs[0])
const activeLabel = computed(() => {
  if (statusError.value) return '状态待确认'
  const wrist = status.value?.wrist_active
  if (!wrist || wrist === 'opencv') return (props.contestTable ? '标准玉石 · ' : '') + modelLabel(status.value?.active)
  const picks = status.value?.models.find(m => m.id === wrist)?.wrist_pick_colors
  return `全局 ${modelLabel(status.value?.active)} · ${wristScope(picks, props.contestTable)} YOLO`
})
const errorText = (err: unknown) => err instanceof Error ? err.message : String(err)

let timer: number | undefined
let statusRequest = 0
let sampleRequest = 0
async function refreshStatus() {
  const request = ++statusRequest
  window.clearTimeout(timer)
  try {
    const result = await segmentation.status()
    if (request !== statusRequest) return
    status.value = result
    if (!result.models.some(m => m.id === model.value)) model.value = result.models[0]?.id ?? ''
    statusError.value = ''
    if (training.value !== (result.runs[0]?.status === 'running')) {
      const job = await segmentation.job()
      if (request === statusRequest) emit('job', job)
    }
  } catch (err) {
    if (request === statusRequest) statusError.value = errorText(err)
  } finally {
    if (props.active && request === statusRequest &&
        (training.value || status.value?.checking || run.value?.status === 'running')) {
      timer = window.setTimeout(refreshStatus, 1800)
    }
  }
}
async function reload() {
  const request = ++sampleRequest
  const result = await segmentation.samples()
  if (request === sampleRequest) {
    samples.value = result.samples
    versions.value = result.versions
  }
  return samples.value
}
function saved(sample: Sample) {
  ++sampleRequest
  samples.value = samples.value.map(s => s.id === sample.id ? sample : s)
}
const task: Task = async (label, operation) => {
  if (pending.value) return
  problem.value = ''
  taskLabel.value = label
  emit('busy', true)
  try {
    const message = await operation()
    if (message) emit('notify', message, 'ok')
  } catch (error) {
    problem.value = errorText(error)
    emit('notify', problem.value, 'err')
  } finally {
    taskLabel.value = ''
    emit('busy', false)
  }
}

function refresh() {
  void refreshStatus()
  void task('正在加载样本', async () => { await reload() })
}
let lastAutoRequest=0
watch([() => props.active, () => props.autoRequest], ([value, request]) => {
  if (value) {
    if(request!==lastAutoRequest){
      step.value='annotate'
      lastAutoRequest=request
    }else if (!opened.value || training.value) step.value = training.value ? 'train' : 'collect'
    opened.value = true
    refresh()
  } else window.clearTimeout(timer)
}, { immediate: true })
watch(training, () => { if (props.active) void refreshStatus() })
watch(step, () => {
  problem.value = ''
  if (!editing.value && props.active) void refreshStatus()
})
onBeforeUnmount(() => { ++statusRequest; window.clearTimeout(timer) })

async function stop() {
  const { running, kind, pid } = props.job
  const jadeJob = kind === 'yolo_train'
  if (!running || !await props.confirmControl(jadeJob ? '停止本次训练，现有分拣模型保持不变。' : '确认停止当前运行的外部任务？',
      jadeJob ? '停止训练' : '停止任务', jadeJob ? '停止玉石识别训练' : '停止外部任务')) return
  await task('正在停止任务', async () => {
    const job = await segmentation.job()
    if (!job.running || job.kind !== kind || job.pid !== pid) throw new Error('当前任务已变化，请刷新查看。')
    emit('job', await studioApi.stopJob())
    await refreshStatus()
    return jadeJob ? '已请求停止玉石识别训练。' : '已请求停止任务。'
  })
}
</script>

<template>
  <div v-if="opened" v-show="active" class="jade-workspace" data-testid="jade-workspace">
    <header class="jade-row jade-header">
      <div class="jade-row jade-flow" role="group" aria-label="玉石识别流程">
        <button v-for="(label,key,i) in steps" :key="key" :aria-pressed="step===key" :data-testid="'jade-'+key" @click="step=key">
          <span>0{{ i+1 }}</span>{{ label }}
        </button>
      </div>
      <div class="jade-row ml-auto">
        <button v-if="training" class="blue" @click="step='train'">训练中 {{ run?.status==='running' ? (run.history.at(-1)?.epoch ?? 0)+' / '+run.epochs : '' }}</button>
        <button v-if="training" class="jade-danger" :disabled="pending" data-testid="jade-stop" @click="stop"><Square/>停止训练</button>
        <template v-else-if="job.running">
          <small class="warn">其他任务运行中</small>
          <button class="jade-danger" :disabled="pending" @click="stop"><Square/>停止任务</button>
        </template>
        <small v-else class="jade-row"><CheckCircle2/>已审核 {{ reviewed }} / {{ samples.length }}</small>
        <button title="刷新样本与任务状态" :disabled="pending" @click="refresh"><RefreshCw :class="{ 'animate-spin': pending }"/></button>
      </div>
    </header>
    <div v-if="problem || statusError" class="jade-row jade-problem" role="alert">
      <span>{{ problem || '模型状态读取失败 · ' + statusError }}</span>
      <button v-if="problem" class="ml-auto" title="收起错误提示" @click="problem=''"><X/></button>
    </div>
    <SamplePanel v-show="editing" :active="active && editing" :annotating="step==='annotate'" :samples="samples" :models="status?.models ?? []"
                 :auto-request="autoRequest" :contest-table="contestTable"
                 :pending="pending" :blocked="blocked" :locked="job.running" :task="task" :reload="reload" :confirm-control="confirmControl"
                 @saved="saved" @step="step=$event" @dirty="dirty=$event"/>
    <TrainPanel v-show="step==='train'" :samples="samples" :versions="versions" :status="status" :logs="logs"
                :pending="pending" :blocked="blocked" :task="task" :reload="reload" :dirty="dirty" :training="training"
                :confirm-control="confirmControl" :refresh-status="refreshStatus" @job="emit('job',$event)"
                @validate="model=$event; step='validate'" @step="step=$event"/>
    <ReviewPanel v-show="reviewing" v-model="model" :active="active&&reviewing" :deploy="step==='deploy'"
                 :samples="samples" :status="status" :contest-table="contestTable" :pending="pending" :blocked="blocked" :task="task"
                 :confirm-control="confirmControl" :refresh-status="refreshStatus" @step="step=$event"/>
    <footer class="jade-row between">
      <span class="jade-row"><i class="led" :class="{on:!!status && !statusError}"/>分拣使用中　<b>{{ activeLabel }}</b></span>
      <span role="status" :class="{warn:dirty&&!pending}">{{ taskLabel || (dirty?'有未保存的标注 · 切页保留，刷新浏览器前请保存':'训练结果保存为候选，需手动启用') }}</span>
      <span>{{ versions.length }} 个数据版本　·　{{ status?.models.length ?? '—' }} 个模型</span>
    </footer>
  </div>
</template>
