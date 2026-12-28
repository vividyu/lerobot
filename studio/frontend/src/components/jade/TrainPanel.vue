<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { ChartNoAxesCombined, ChevronRight, Database, Download, Play, Upload } from 'lucide-vue-next'
import type { JobStatus, LogEntry } from '../../types/studio'
import {
  fileData, localDate, metric, segmentation, shorten, splits, versionLabel,
  type Confirm, type Sample, type SegStatus, type Split, type Task, type Version,
} from '../../services/segmentation'
import { studioApi } from '../../services/studioApi'
import EpochChart from './EpochChart.vue'

const props = defineProps<{
  samples: Sample[]
  versions: Version[]
  status?: SegStatus
  logs: LogEntry[]
  pending: boolean
  blocked: string
  training: boolean
  task: Task
  dirty: boolean
  confirmControl: Confirm
  reload: () => Promise<Sample[]>
  refreshStatus: () => Promise<void>
}>()
const emit = defineEmits<{
  validate: [id: string]
  job: [status: JobStatus]
  step: [step:'collect'|'annotate']
}>()
const single = ref(false)
const version = ref('')
const device = ref('')
const weight = ref('')
const epochs = ref(50)
const batch = ref(4)
const imgsz = ref(640)
const weightInput = ref<HTMLInputElement>()
const historyId = ref('')
const logBox = ref<HTMLDivElement>()
const states = { running: '训练中', completed: '已完成', stopped: '已停止', failed: '训练失败' }
const run = computed(() => props.status?.runs.find(r => r.id===historyId.value) ?? props.status?.runs[0])
const latest = computed(() => run.value?.history.at(-1))
const selected = computed(() => props.versions.find(v => v.id===version.value))
const scratch = computed(() => weight.value.endsWith('.yaml'))
const disabled = computed(() => props.pending || props.training)
const counts = computed(() => (Object.keys(splits) as Split[]).map(key => {
  const samples = props.samples.filter(s => s.split===key && s.reviewed)
  const masks = samples.flatMap(s => s.polygons)
  const obstacles = masks.filter(mask => mask.color === 'obstacle').length
  return {
    key, samples: samples.length, sessions: new Set(samples.map(s=>s.session)).size,
    stones: masks.length - obstacles, obstacles,
  }
}))
const hasObstacles = computed(() => counts.value.some(group => group.obstacles > 0))
watch(hasObstacles, present => { if (present) single.value = false })
const freezeReason = computed(() => {
  if (props.dirty) return '有标注尚未保存。请先保存或恢复已保存的版本。'
  if (!counts.value[0].stones || !counts.value[1].stones) return '训练集和验证集各需一张已审核且含玉石的照片。'
  if (hasObstacles.value && (!counts.value[0].obstacles || !counts.value[1].obstacles))
    return '四类训练需要训练集和验证集各含已审核的障碍物。'
  if (counts.value[2].samples && !counts.value[2].stones) return '留出场次至少需要一张已审核且含玉石的照片。'
  return ''
})
const reason = computed(() => {
  if (props.blocked) return props.blocked
  if (!props.status?.available) return props.status?.reason || '等待本机训练环境检查。'
  if (!selected.value) return '请先冻结数据版本。'
  if (!props.status.weights.includes(weight.value)) return '请选择本地权重或从零训练。'
  if (!props.status.devices.includes(device.value)) return '请选择可用的本机设备。'
  if (!Number.isInteger(epochs.value) || epochs.value < 1 || epochs.value > 500) return '轮数须为 1 至 500 的整数。'
  if (!Number.isInteger(batch.value) || batch.value < 1 || batch.value > 64) return '批大小须为 1 至 64 的整数。'
  if (!Number.isInteger(imgsz.value) || imgsz.value < 64 || imgsz.value > 1280 || imgsz.value % 32 !== 0) return '输入尺寸须在 64 至 1280 之间，且为 32 的倍数。'
  return ''
})
watch(() => props.versions, list => {
  if (!list.some(v => v.id === version.value)) version.value = list[0]?.id ?? ''
}, { immediate: true })
watch(() => props.status, status => {
  if (!status) return
  if (!status.weights.includes(weight.value)) weight.value = status.weights[0] ?? ''
  if (!status.devices.includes(device.value)) device.value = status.devices.find(d=>d!=='cpu') ?? status.devices[0] ?? ''
}, { immediate: true })
watch(() => props.logs.at(-1), async () => {
  await nextTick()
  if (logBox.value) logBox.value.scrollTop = logBox.value.scrollHeight
})
function freeze() {
  if (freezeReason.value) return
  void props.task('正在冻结已审核样本', async () => {
    const next = await segmentation.freeze(single.value && !hasObstacles.value)
    await props.reload()
    version.value = next.id
    return '已冻结数据版本 · ' + versionLabel(next)
  })
}
async function upload(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file || !await props.confirmControl('仅导入可信来源的官方 YOLO26n-seg、YOLO26s-seg 或管理员已批准的 .pt 权重。网关将核对文件摘要。', '导入权重', '确认本地权重来源')) return
  await props.task('正在校验权重', async () => {
    if (file.size > 64*1024**2) throw new Error('权重文件不能超过 64 MiB。')
    await segmentation.importWeight(file.name, await fileData(file))
    weight.value = file.name
    await props.refreshStatus()
    return '已导入本地权重 · ' + file.name
  })
}
function train() {
  if (reason.value || disabled.value) return
  const params = {
    version: version.value, weight: weight.value, device: device.value,
    epochs: epochs.value, batch: batch.value, imgsz: imgsz.value,
  }
  void props.task('正在启动训练', async () => {
    const next = await studioApi.startJob({kind:'yolo_train', params})
    emit('job', next)
    historyId.value = ''
    await props.refreshStatus()
    return '已启动玉石识别训练。'
  })
}
</script>

<template>
  <section class="jade-layout">
    <div class="dashboard">
      <div class="jade-row between">
        <h3>训练监视</h3>
        <select v-if="status?.runs.length" v-model="historyId" aria-label="训练记录" :disabled="training">
          <option value="">最新任务</option>
          <option v-for="item in status.runs" :key="item.id" :value="item.id">{{ localDate(item.created) }} · {{ shorten(item.id) }} · {{ states[item.status] }}</option>
        </select>
        <small v-else>等待首个任务</small>
      </div>
      <div v-if="run" class="jade-row between">
        <div>
          <span :class="{ok:run.status==='completed',warn:run.status==='stopped',err:run.status==='failed',blue:run.status==='running'}">{{ states[run.status] }}</span>
          <small :title="run.version">　数据 {{ shorten(run.version) }}　·　{{ run.weight }}　·　{{ run.device==='cpu'?'CPU':'GPU '+run.device }}</small>
        </div>
        <button v-if="run.model_id" class="jade-action" @click="emit('validate',run.model_id)">验证此模型<ChevronRight/></button>
      </div>
      <div class="metrics">
        <span>轮次<b>{{ run ? (latest?.epoch??0)+' / '+run.epochs : '—' }}</b></span>
        <span>训练 Loss<b class="blue">{{ metric(latest?.loss) }}</b></span>
        <span>掩膜 mAP50<b class="ok">{{ metric(latest?.map50) }}</b></span>
        <span>掩膜 mAP50–95<b class="warn">{{ metric(latest?.map) }}</b></span>
      </div>
      <progress v-if="run" :max="run.epochs" :value="latest?.epoch??0" aria-label="已完成轮次"/>
      <p v-if="run?.message" class="run-message" :class="run.status==='failed' ? 'err':'muted'">{{ run.message }}</p>
      <EpochChart v-if="run?.history.length" :history="run.history"/>
      <div v-else class="jade-empty">
        <ChartNoAxesCombined/>
        <h3>{{ run?.status==='running'?'等待首轮指标':'还没有训练曲线' }}</h3>
        <p>每轮结束后显示损失与验证集掩膜精度。</p>
      </div>
      <div class="jade-row between"><h3>实时日志</h3><small>本页会话 · 全部任务</small></div>
      <div ref="logBox" class="run-log">
        <p v-for="entry in logs.slice(-100)" :key="entry.id" :class="entry.level"><time>{{ entry.ts }}</time> {{ entry.message }}</p>
        <small v-if="!logs.length">暂无日志</small>
      </div>
    </div>
    <aside class="jade-side">
      <section>
        <h3>数据快照 <small>仅收录已审核样本</small></h3>
        <div class="counts">
          <div v-for="group of counts" :key="group.key" :title="group.sessions+' 场 · '+group.stones+' 块玉石 · '+group.obstacles+' 个障碍物'">
            <small>{{ splits[group.key] }}</small><b>{{ group.samples }} 张</b><small v-if="hasObstacles">石 {{ group.stones }} · 障 {{ group.obstacles }}</small>
            <small v-else>{{ group.sessions }} 场 · {{ group.stones }} 块</small>
          </div>
        </div>
        <label class="jade-check"><input type="checkbox" v-model="single" data-testid="jade-single" :disabled="disabled || hasObstacles"/>
          {{ hasObstacles ? '三色玉石 + 障碍物，不能合并为单类' : '合并为玉石单类，颜色另行复核' }}</label>
        <p v-if="freezeReason" class="warn">{{ freezeReason }}</p>
        <p v-else-if="!counts[2].samples" class="muted">无留出场次，可训练，无法启用到分拣。</p>
        <div class="jade-pair">
          <button class="jade-action" :disabled="disabled || !!freezeReason" data-testid="jade-freeze" @click="freeze"><Database/>冻结版本</button>
          <button class="jade-action" @click="emit('step',samples.length?'annotate':'collect')">{{ samples.length?'查看标注':'添加样本' }}<ChevronRight/></button>
        </div>
      </section>
      <section>
        <div class="jade-row between"><h3>训练参数</h3><small :class="status?.available?'ok':'warn'">{{ status?.available?'环境就绪':status?.checking?'检测中':'训练不可用' }}</small></div>
        <div class="jade-row">
          <select v-model="version" :disabled="disabled" data-testid="jade-version" aria-label="数据版本">
            <option value="" disabled>选择数据版本</option>
            <option v-for="item of versions" :key="item.id" :value="item.id">{{ versionLabel(item) }} · {{ item.counts.train }} 张训练图</option>
          </select>
          <a v-if="selected" class="jade-action" :href="segmentation.exportVersion(selected.id)" download data-testid="jade-export"><Download/>导出</a>
        </div>
        <small v-if="selected" :title="selected.id+' · '+localDate(selected.created)">该版本 · 训练 {{ selected.counts.train }} 张 / 验证 {{ selected.counts.val }} 张 / 留出 {{ selected.counts.test }} 张</small>
        <div class="jade-row">
          <select v-model="weight" :disabled="disabled" data-testid="jade-weight" aria-label="本地初始权重">
            <option disabled value="">选择本地权重</option>
            <option v-for="item of status?.weights" :key="item" :value="item">{{ item.endsWith('.yaml')?'从零训练 · '+item:item }}</option>
          </select>
          <button class="jade-action" :disabled="disabled" @click="weightInput?.click()"><Upload/>权重</button>
          <input ref="weightInput" type="file" accept=".pt" hidden data-testid="jade-weight-import" @change="upload"/>
        </div>
        <small v-if="scratch">从零训练可检查流程。建议先导入本地预训练权重。</small>
        <div class="jade-pair">
          <label>训练设备
            <select v-model="device" :disabled="disabled" data-testid="jade-device">
              <option disabled value="">暂无可用设备</option>
              <option v-for="item of status?.devices" :key="item" :value="item">{{ item==='cpu'?'CPU':'GPU '+item }}</option>
            </select>
          </label>
          <label>轮数<input v-model.number="epochs" :disabled="disabled" data-testid="jade-epochs" type="number" min="1" max="500"/></label>
          <label>批大小<input v-model.number="batch" :disabled="disabled" data-testid="jade-batch" type="number" min="1" max="64"/></label>
          <label>输入尺寸 (px)<input v-model.number="imgsz" :disabled="disabled" data-testid="jade-imgsz" type="number" min="64" max="1280" step="32"/></label>
        </div>
        <p v-if="reason && !training" class="warn">{{ reason }}</p>
        <button class="jade-primary" data-testid="jade-start" :disabled="disabled || !!reason" @click="train"><Play/>{{ training?'训练进行中':'开始分割训练' }}</button>
      </section>
    </aside>
  </section>
</template>

<style scoped>
.dashboard { display: flex; flex-direction: column; min-height: 0; min-width: 0; gap: 12px; overflow: auto; padding: 18px 22px; }
.dashboard select { width: auto; max-width: 70%; }
.metrics, .counts { display: grid; grid-template-columns: repeat(4,1fr); border: 1px solid var(--line); border-radius: 7px; background: #191e25; }
.metrics span, .counts div { display: grid; gap: 5px; padding: 12px 16px; color: var(--muted); font-size: 12px; }
.metrics span + span, .counts div + div { border-left: 1px solid var(--line); }
.metrics b { font: 600 20px var(--mono); }
.metrics span:first-child b { color: #edf2fb; }
.counts { grid-template-columns: repeat(3,1fr); background: #13181e; }
.counts div { padding: 8px; gap: 1px; }
.counts b { font-size: 15px; color: #e9eef5; }
progress { accent-color: var(--blue); height: 6px; width: 100%; flex: none; }
.dashboard .jade-empty { min-height: 150px; }
.run-log, .run-message { overflow-wrap: anywhere; user-select: text; }
.run-log { min-height: 85px; height: 18%; flex: none; overflow-y: auto; padding: 8px 12px; background: #0e1217; color: #bdc9d8; font: 12px/1.65 var(--mono); }
.run-log time { color: #8192a6; margin-right: 6px; }
@media (max-height:810px) {
  .dashboard { gap: 8px; padding: 12px 18px; }
  .metrics span { padding: 9px 14px; }
  .counts div { padding: 6px 8px; }
}
</style>
