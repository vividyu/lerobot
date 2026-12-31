<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { ArrowRight, Download, Focus, Package, RotateCcw, ScanSearch, Upload } from 'lucide-vue-next'
import {
  classLabel, fileData, localDate, metric, modelLabel, segmentation, shorten,
  type Confirm, type Sample, type SegStatus, type Suggestion, type Task,
} from '../../services/segmentation'
import MaskCanvas from './MaskCanvas.vue'
import { wristScope, type TableConfig } from '../../services/colorSort'

const props = defineProps<{
  active: boolean
  deploy: boolean
  status?: SegStatus
  contestTable?: TableConfig | null
  samples: Sample[]
  pending: boolean
  blocked: string
  task: Task
  confirmControl: Confirm
  refreshStatus: () => Promise<void>
}>()
const modelId = defineModel<string>({ required: true })
const emit = defineEmits<{ step: [key:'train'|'collect'|'validate'|'deploy'] }>()
const model = computed(() => props.status?.models.find(item => item.id === modelId.value))
const wristOnly = (id?: string, status = props.status) =>
  status?.models.find(m => m.id === id)?.wrist_pick_colors
const wristNotice = computed(() => model.value?.wrist_pick_colors
  ? `仅用于腕摄${wristScope(model.value.wrist_pick_colors, props.contestTable)}。其余颜色和阶段使用 OpenCV。` : '')
const fileInput = ref<HTMLInputElement>()
const sampleId = ref('')
const samples = computed(() => props.samples.filter(s => s.reviewed && s.split === 'test'))
const sample = computed(() => samples.value.find(item => item.id === sampleId.value) ?? samples.value[0])
const layers = { truth: '人工标注', cv: 'OpenCV', yolo: 'YOLO' } as const
const layer = ref<keyof typeof layers>('truth')
const cv = shallowRef<Suggestion>()
const yolo = shallowRef<Suggestion>()
const shown = computed(() => layer.value === 'truth' ? sample.value?.polygons : layer.value === 'cv' ? cv.value?.polygons : yolo.value?.polygons)
const table = computed(() => [
  { label:'检出', get:(value?: Suggestion) => value?.comparison?.found },
  { label:'漏检', get:(value?: Suggestion) => value?.comparison?.missing },
  { label:'多检', get:(value?: Suggestion) => value?.comparison?.extra },
  { label:'类别误判', get:(value?: Suggestion) => value?.comparison?.wrong_color },
  { label:'平均 IoU', get:(value?: Suggestion) => metric(value?.comparison?.mean_iou) },
  { label:'中心误差 (px)', get:(value?: Suggestion) => value?.comparison?.center_error_px?.toFixed(2) },
  { label:'中心误差 (mm)', get:(value?: Suggestion) => value?.comparison?.center_error_mm?.toFixed(2) },
  { label:'推理 (ms)', get:(value?: Suggestion) => value?.elapsed_ms?.toFixed(1) },
])
const reason = computed(() => {
  if (props.blocked) return props.blocked
  if (!model.value) return '尚无候选模型，请先完成训练或导入模型。'
  if (wristNotice.value) return wristNotice.value
  if (props.status?.active === modelId.value) return '此模型已用于分拣。'
  if (!model.value.verified) return 'ONNX 兼容性校验未通过。'
  if (!(model.value.metrics.test_map > 0)) return '缺少有效留出成绩。掩膜 mAP50–95 必须大于 0，当前仅可离线复核。'
  return ''
})
const wristActive = computed(() => props.status?.wrist_active ?? 'opencv')
const wristReason = computed(() => {
  if (props.blocked) return props.blocked
  if (!model.value) return '尚无候选模型，请先完成训练或导入模型。'
  if (wristActive.value === modelId.value) return '此模型已用于夹爪闭环识别。'
  if (!model.value.verified) return 'ONNX 兼容性校验未通过。'
  if (!(model.value.metrics.test_map > 0)) return '缺少有效留出成绩。掩膜 mAP50–95 必须大于 0，当前仅可离线复核。'
  return ''
})
const key = computed(() => [sample.value?.id, sample.value?.revision, modelId.value].join('/'))
watch(key, () => { cv.value = yolo.value = undefined; layer.value = 'truth' })
function compare() {
  if (!sample.value) return
  const id = sample.value.id, model = modelId.value, request = key.value
  void props.task('正在对照同一张原图', async () => {
    const [a, b] = await Promise.allSettled([
      segmentation.suggest(id,'opencv'), model ? segmentation.suggest(id,model) : Promise.resolve(undefined),
    ])
    if (key.value !== request) return
    cv.value = a.status==='fulfilled' ? a.value : undefined
    yolo.value = b.status==='fulfilled' ? b.value : undefined
    layer.value = yolo.value ? 'yolo' : cv.value ? 'cv' : 'truth'
    if (a.status==='rejected') throw a.reason
    if (b.status==='rejected') throw b.reason
  })
}

async function activate(target: string, rollback = false, camera: 'front' | 'wrist' = 'front') {
  const current = camera === 'wrist' ? wristActive.value : props.status?.active
  if (!current || props.blocked || !target || target===current || (camera==='front' && wristOnly(target))) return
  const command = rollback ? '确认回滚' : '确认启用'
  const scope = camera === 'wrist' ? '夹爪闭环识别' : '全景分拣识别'
  if (!await props.confirmControl(scope + '将从 ' + modelLabel(current) + ' 切换至 ' + modelLabel(target) +
    '，下一轮生效。' + (wristOnly(target) ? wristNotice.value : '请先核对版本、留出表现和现场适用性。') +
    '此操作不会启动抓放。', command, '切换' + scope + '模型')) return
  const liveNow = camera === 'wrist' ? wristActive.value : props.status?.active
  if (!props.active || props.blocked || liveNow !== current) return
  await props.task('正在切换' + scope + '模型', async () => {
    const fresh = await segmentation.status()
    const freshActive = camera === 'wrist' ? (fresh.wrist_active ?? 'opencv') : fresh.active
    const freshPrev = camera === 'wrist' ? (fresh.wrist_previous ?? 'opencv') : fresh.previous
    if (props.blocked || freshActive !== current || (rollback && freshPrev !== target) ||
        (camera === 'front' && wristOnly(target, fresh))) {
      await props.refreshStatus()
      throw new Error('当前版本已变化，请重新核对。')
    }
    await segmentation.activate(target, camera)
    await props.refreshStatus()
    const after = camera === 'wrist' ? wristActive.value : props.status?.active
    if (after !== target) throw new Error('尚未确认切换结果，请刷新状态。')
    return scope + '已切换至 ' + modelLabel(target)
  })
}
async function upload(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file || !await props.confirmControl('请核实模型包来源可信。导入后会加入候选列表，当前分拣版本保持不变。', '导入模型包', '核对模型来源')) return
  await props.task('正在检查模型包', async () => {
    if (file.size > 64*1024**2) throw new Error('模型包不能超过 64 MiB。')
    const result = await segmentation.importModel(await fileData(file))
    await props.refreshStatus()
    modelId.value = result.id
    return '已导入模型 · ' + modelLabel(result.id)
  })
}
</script>

<template>
  <section class="jade-layout">
    <div v-if="deploy" class="versions">
      <div class="jade-row between">
        <h3>分拣模型 <small>本机保存 {{ status?.models.length ?? 0 }} 个版本</small></h3>
        <button class="jade-action" :disabled="pending" @click="fileInput?.click()"><Upload/>导入模型包</button>
        <input type="file" hidden accept=".zip" ref="fileInput" data-testid="jade-model-import" @change="upload"/>
      </div>
      <div class="selection jade-row between">
        <div><small>全景当前生效</small><h3 class="jade-row" :title="status?.active"><i class="led" :class="{on:!!status}"/>{{ modelLabel(status?.active) }}</h3></div>
        <div><small>夹爪当前生效</small><h3 class="jade-row" :title="wristActive"><i class="led" :class="{on:!!status}"/>{{ modelLabel(wristActive) }}</h3></div>
        <div><small>全景上个版本</small><h3>{{ status?.active===status?.previous?'—':modelLabel(status?.previous) }}</h3></div>
        <button class="jade-action" data-testid="jade-rollback" :disabled="pending || !!blocked || !status?.previous || status.previous===status.active || !!wristOnly(status.previous)"
                @click="status && activate(status.previous,true,'front')"><RotateCcw/>回滚全景</button>
      </div>
      <div v-if="status?.models.length" class="model-rows">
        <div class="model-row muted"><span>版本</span><span>数据快照</span><span>留出 mAP50–95</span><span>创建时间</span><span>状态</span></div>
        <button v-for="m in status.models" :key="m.id" :title="m.id" class="model-row" :class="{active:m.id===modelId}"
                :disabled="pending" @click="modelId=m.id">
          <span>{{ shorten(m.id) }}</span><span>{{ shorten(m.version) }}</span><span>{{ metric(m.metrics.test_map) }}</span>
          <span>{{ localDate(m.created) }}</span>
          <span :class="{ok:m.id===status.active || m.id===wristActive}">{{ m.id===status.active ? (m.id===wristActive ? '双摄' : '全景') : m.id===wristActive ? '腕摄' : '候选' }}</span>
        </button>
      </div>
      <div v-else class="jade-empty">
        <Package/><h3>尚无候选模型</h3>
        <p>可导入本软件导出的模型包，或从本机训练生成候选版本。</p>
        <button class="jade-action" @click="emit('step','train')">前往训练<ArrowRight/></button>
      </div>
    </div>
    <div v-else class="compare">
      <template v-if="sample">
        <div class="jade-row between compare-heading">
          <h3>留出场次对照</h3>
          <select :value="sample.id" :disabled="pending" data-testid="jade-test-sample" aria-label="留出图片" @change="sampleId=($event.target as HTMLSelectElement).value">
            <option v-for="item of samples" :key="item.id" :value="item.id">{{ item.session }} / {{ item.name }}</option>
          </select>
        </div>
        <MaskCanvas :sample="sample" :masks="shown??[]" test-id="jade-compare-canvas"/>
        <div class="jade-row between layer-tools">
          <button v-for="(name,key) in layers" :key="key" :class="{active:layer===key}" :aria-pressed="layer===key" :data-testid="'jade-layer-'+key"
                  :disabled="key==='cv'?!cv:key==='yolo'?!yolo:false" @click="layer=key">
            {{ name }}　{{ key==='truth'?sample.polygons.length:key==='cv'?cv?.polygons.length??'—':yolo?.polygons.length??'—' }}
          </button>
          <small>切换图层保留缩放位置</small>
        </div>
      </template>
      <div v-else class="jade-empty">
        <Focus/><h3>需要独立留出场次</h3>
        <p>将未参与训练和调参的场次划为留出集，审核后可在此对照。</p>
        <button class="jade-action" @click="emit('step','collect')">查看场次<ArrowRight/></button>
      </div>
    </div>
    <aside class="jade-side">
      <template v-if="deploy">
        <section>
          <h3>版本详情</h3>
          <template v-if="model">
            <p class="model-id">{{ model.id }}</p>
            <p class="muted">{{ classLabel(model) }}{{ model.single_class ? ' · 颜色另行复核' : '' }} · {{ model.verified ? 'ONNX 校验通过':'ONNX 待核验' }}</p>
            <p v-if="!model.classes?.includes('obstacle')" class="muted">该模型只识别玉石。要单独识别障碍物，请使用含障碍物标注的四类模型。</p>
            <div class="comparison">
              <span>掩膜指标</span><span>验证</span><span>留出</span>
              <template v-for="(title,key) of {map50:'mAP50',map:'mAP50–95',precision:'精确率',recall:'召回率'}" :key="key">
                <span>{{ title }}</span><b>{{ metric(model.metrics[key]) }}</b><b>{{ metric(model.metrics['test_'+key]) }}</b>
              </template>
            </div>
            <div class="jade-pair">
              <button class="jade-action" @click="emit('step','validate')"><ScanSearch/>同图验证</button>
              <a class="jade-action" :href="segmentation.exportModel(model.id)" download data-testid="jade-model-export"><Download/>导出模型</a>
            </div>
          </template>
        </section>
        <section>
          <p v-if="reason" class="warn">{{ reason }}</p>
          <p v-else class="muted">请核对漏检、粘连与中心偏差。设备空闲时手动启用，下一轮分拣生效。</p>
          <button class="jade-primary" data-testid="jade-activate" :disabled="pending || !!reason" @click="activate(modelId, false, 'front')">启用为全景模型</button>
          <button v-if="status && status.active!=='opencv'" class="jade-action" :disabled="pending || !!blocked"
                  data-testid="jade-opencv" @click="activate('opencv', false, 'front')">全景切回 OpenCV</button>
          <button class="jade-action" data-testid="jade-activate-wrist" :disabled="pending || !!wristReason" @click="activate(modelId, false, 'wrist')">启用为夹爪模型</button>
          <button v-if="status && wristActive!=='opencv'" class="jade-action" :disabled="pending || !!blocked"
                  data-testid="jade-opencv-wrist" @click="activate('opencv', false, 'wrist')">夹爪切回 OpenCV</button>
        </section>
      </template>
      <template v-else>
        <section>
          <h3>同图对照</h3>
          <select v-model="modelId" :disabled="pending" data-testid="jade-compare-model" aria-label="对照模型">
            <option disabled value="">暂无 YOLO 模型</option>
            <option v-for="item in status?.models" :key="item.id" :value="item.id">{{ modelLabel(item.id) }} · {{ classLabel(item) }} · {{ localDate(item.created) }}</option>
          </select>
          <button class="jade-primary" data-testid="jade-compare" :disabled="pending || !sample" @click="compare"><ScanSearch/>{{ model?'对照 OpenCV 与 YOLO':'对照 OpenCV' }}</button>
          <small>以已审核标注为基准。仅原图具备投影标定时显示毫米误差。</small>
        </section>
        <section>
          <div class="comparison">
            <span>单图指标</span><span>OpenCV</span><span>YOLO</span>
            <template v-for="row in table" :key="row.label"><span>{{ row.label }}</span><b>{{ row.get(cv)??'—' }}</b><b>{{ row.get(yolo)??'—' }}</b></template>
          </div>
          <p class="muted">复核粘连处是否分开、阴影是否误检。中心偏差只作参考，实际抓放仍需现场预检。</p>
          <button class="jade-action" @click="emit('step','deploy')">查看部署版本<ArrowRight/></button>
        </section>
      </template>
    </aside>
  </section>
</template>

<style scoped>
.versions, .compare { display: flex; flex-direction: column; min-height: 0; min-width: 0; }
.versions { padding: 20px; overflow: auto; gap: 16px; }
.selection { background: #19242a; padding: 16px 22px; border-radius: 7px; border: 1px solid #294743; }
.selection h3 { margin-top: 6px; font: 600 16px var(--mono); }
.model-row { display: grid; gap: 10px; width: 100%; grid-template-columns: 1fr 1fr 1fr 1.5fr .6fr; align-items: center;
  text-align: left; padding: 12px 14px; border-bottom: 1px solid var(--line); white-space: normal; }
.model-row span { overflow-wrap: anywhere; }
.model-id { font: 13px var(--mono); user-select: text; }
.compare-heading, .layer-tools { padding: 12px 18px; flex-wrap: wrap; }
.compare-heading select { width: min(55%,355px); }
.layer-tools button { flex: 1; border: 1px solid var(--line); }
.comparison { display: grid; grid-template-columns: 1.5fr 1fr 1fr; }
.comparison > * { border-bottom: 1px solid var(--line); padding: 6px 0; }
.comparison > span { color: #aab9cd; }
.comparison > :not(:nth-child(3n+1)) { text-align: right; }
.comparison > b { color: #e7f1ff; font: 13px/1.5 var(--mono); }
@media (max-height:810px) {
  .comparison > * { padding: 4px 0; }
}
</style>
