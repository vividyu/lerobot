<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import {
  Camera, Check, CheckCircle2, ChevronLeft, ChevronRight, FileArchive, ImagePlus,
  PenTool, Save, ScanLine, Scissors, Trash2, Undo2, WandSparkles, X,
} from 'lucide-vue-next'
import {
  classLabel, fileData, modelLabel, segmentation, shades, splits, type Confirm, type Model, type Sample, type Shade, type Split, type Task,
} from '../../services/segmentation'
import { useAnnotations } from './useAnnotations'
import { autoCaptureEvents, contestColorsFor, type TableConfig } from '../../services/colorSort'
import MaskCanvas from './MaskCanvas.vue'

const props = defineProps<{
  samples: Sample[]
  contestTable?: TableConfig | null
  autoRequest: number
  models: Model[]
  active: boolean
  annotating: boolean
  pending: boolean
  locked: boolean
  blocked: string
  task: Task
  reload: () => Promise<Sample[]>
  confirmControl: Confirm
}>()
const emit = defineEmits<{ saved: [sample: Sample]; step: [step: 'collect' | 'annotate' | 'train']; dirty: [dirty: boolean] }>()
const label = (key: Shade) => props.contestTable && key !== 'obstacle'
  ? contestColorsFor(props.contestTable)[key].name : shades[key].label
const session = ref('')
const split = ref<Split>('train')
const filter = ref('')
const origin = ref<'all'|'auto'|'pending'>('all')
const selected = ref('')
const source = ref('opencv')
const imported = ref('')
const imageInput = ref<HTMLInputElement>()
const archiveInput = ref<HTMLInputElement>()
const sessions = computed(() => {
  const groups = new Map<string, { split: Split; count: number; reviewed: number }>()
  for (const s of props.samples) {
    const group = groups.get(s.session) ?? { split: s.split, count: 0, reviewed: 0 }
    group.count++
    if (s.reviewed) group.reviewed++
    groups.set(s.session, group)
  }
  return groups
})
const existing = computed(() => sessions.value.get(session.value.trim()))
watch(existing, group => { if (group) split.value = group.split })
const invalidSession = computed(() => {
  const name = session.value.trim()
  if (!name) return '请填写场次名称。'
  if (name.length > 64 || /[\\/:*?"<>|]/.test(name)) return '场次名称最多 64 个字符，不能含路径。'
  return ''
})
function automatic(s: Sample){
  return s.meta?.source==='auto_sort' && s.meta.camera==='front'
}
watch(()=>props.autoRequest, request=>{
  if(!request)return
  origin.value='pending'
  filter.value=''
  selected.value=''
},{immediate:true})
// The server orders samples newest first. Keep per-image local drafts when changing filters.
const subset = computed(() => props.samples.filter(s =>
  (!filter.value || s.session === filter.value) &&
  (origin.value==='all'||(automatic(s)&&(origin.value==='auto'||(!s.reviewed&&!s.revision))))))
const current = computed(() => subset.value.find(s => s.id === selected.value) ?? subset.value[0])
const provenance=computed(()=>{
  const s=current.value
  if(!s||!automatic(s))return ''
  const event=autoCaptureEvents[s.meta.event as keyof typeof autoCaptureEvents]||s.meta.event
  return ['分拣自动采集',event,s.meta.step,s.meta.reason].filter(Boolean).join(' · ')
})
const index = computed(() => current.value ? subset.value.indexOf(current.value) : -1)
const {
  draft, color, warning, dirty, changed, conflict, inProgress, toggle, setColor, undo, cancel, close,
  point, edit, removeMask, reset, save, suggest,
} = useAnnotations(current, props.task, sample => {
  // Keep a newly saved draft on screen for review after it leaves the pending list.
  if(origin.value==='pending'&&!sample.reviewed){
    origin.value='auto'
    selected.value=sample.id
  }
  emit('saved',sample)
})
watch(() => props.samples.some(s => dirty(s.id)), hasDraft => emit('dirty', hasDraft))
const hint = computed(() => {
  const d = draft.value
  if (d?.tool === 'draw') return '沿物体边缘逐点点击，点起点或按 Enter 闭合。Esc 取消。'
  if (d?.tool === 'cut') return '沿物体接缝点两处，直线将切开所选轮廓。Esc 取消。'
  return '拖动改点，双击轮廓补点，右键删点。滚轮缩放，按住 Shift 拖动平移。'
})
function jump(offset: number) {
  const next = subset.value[index.value + offset]
  if (next) selected.value = next.id
}
function key(event: KeyboardEvent) {
  if (!props.active || !props.annotating || !draft.value || props.pending || document.querySelector('[role=dialog]')) return
  if ((event.target as HTMLElement)?.closest('input,select,textarea,button')) return
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') { event.preventDefault(); undo() }
  if (event.key === 'Escape') cancel()
  if (event.key === 'Enter' && draft.value.tool === 'draw') close()
}
onMounted(() => window.addEventListener('keydown', key))
onBeforeUnmount(() => window.removeEventListener('keydown', key))

function showSample(id: string) {
  origin.value = 'all'
  filter.value = ''
  selected.value = id
}

function capture(camera: 'front' | 'wrist' = 'front') {
  if (invalidSession.value || props.blocked) return
  const caption = camera === 'wrist' ? '夹爪原图' : '全景原图'
  void props.task('正在采集' + caption, async () => {
    const sample = await segmentation.capture(session.value.trim(), split.value, camera)
    await props.reload()
    showSample(sample.id)
    return '已保存' + caption + ' · ' + sample.name
  })
}

function upload(e: Event, archive: boolean) {
  const input = e.target as HTMLInputElement
  const files = Array.from(input.files ?? [])
  input.value = ''
  if (!files.length || (!archive && invalidSession.value)) return
  const name = archive ? '导入数据集' : session.value.trim(), part = split.value
  const before = new Set(props.samples.map(s => s.id))
  void props.task('正在导入', async () => {
    let count = 0, skipped = 0
    const failures: string[] = []
    for (const [i, file] of files.entries()) {
      imported.value = '正在导入 ' + (i + 1) + ' / ' + files.length
      try {
        const limit = archive ? 64 : 12
        if (file.size > limit * 1024 ** 2) throw new Error('超过 ' + limit + ' MiB。')
        const result = await segmentation.importSamples(file.name, name, part, await fileData(file))
        count += result.imported
        skipped += result.skipped
      } catch (error) {
        failures.push(file.name + ' · ' + (error instanceof Error ? error.message : String(error)))
      }
    }
    imported.value = '已导入 ' + count + ' 张 · 跳过 ' + skipped + ' 张' + (failures.length ? ' · 失败 ' + failures.length + ' 个文件' : '')
    const list = await props.reload()
    const first = list.find(s => !before.has(s.id))
    if (first) showSample(first.id)
    if (failures.length) throw new Error(failures[0])
    return imported.value
  })
}

function assign(group: string, event: Event) {
  const input = event.target as HTMLSelectElement
  const value = input.value as Split
  input.value = sessions.value.get(group)!.split
  void props.task('正在调整场次', async () => {
    await segmentation.split(group, value)
    await props.reload()
    return group + ' 已整场移至' + splits[value]
  })
}

async function discard() {
  const s = current.value
  if (!s || !await props.confirmControl('将放弃此图尚未保存的标注，恢复服务器上最近的版本。', '放弃本地修改', '恢复标注')) return
  await props.task('正在恢复', async () => {
    const found = (await props.reload()).find(item => item.id === s.id)
    if (found) reset(found)
  })
}
</script>

<template>
  <section class="jade-layout sample-layout">
    <div class="shelf">
      <div class="jade-row between">
        <h3>样本库</h3><small>{{ subset.length }} 张</small>
      </div>
      <select v-model="origin" aria-label="筛选样本来源" data-testid="jade-origin" :disabled="pending" @change="selected=''">
        <option value="all">全部来源</option>
        <option value="auto">分拣自动采集</option>
        <option value="pending">自动采集 · 待标注</option>
      </select>
      <select v-model="filter" aria-label="筛选场次" :disabled="pending" @change="selected = ''">
        <option value="">全部场次</option>
        <option v-for="[name, group] in sessions" :key="name" :value="name">{{ name }} · {{ group.count }}</option>
      </select>
      <div class="thumbnails">
        <p v-if="!subset.length" class="muted">{{origin==='pending'?'没有待标注的自动采集图片':'尚无图片'}}</p>
        <button v-for="(s,i) in subset" :key="s.id" :data-testid="'jade-sample-'+i" :disabled="pending"
                :title="s.session+' / '+s.name" :class="{active: current?.id === s.id}" @click="selected = s.id">
          <img :src="segmentation.image(s.id)" loading="lazy" alt=""/>
          <span><b>{{ s.name }}</b><small :class="{ok:s.reviewed&&!dirty(s.id),warn:dirty(s.id)}">
            {{ dirty(s.id)?'未保存':s.reviewed?'已审核':s.revision?'草稿':'待标注' }} · {{ splits[s.split] }}
          </small></span>
        </button>
      </div>
    </div>

    <div class="image-region">
      <div class="jade-row between caption">
        <span class="jade-truncate" :title="current?.name">{{ current ? current.session + '　/　' + current.name : '全景样本' }}</span>
        <small v-if="current">{{ current.width }} × {{ current.height }} px</small>
        <div v-if="current" class="jade-row">
          <button title="上一张" :disabled="pending || index<=0" @click="jump(-1)"><ChevronLeft/></button>
          <span>{{ index+1 }} / {{ subset.length }}</span>
          <button title="下一张" :disabled="pending || index===subset.length-1" @click="jump(1)"><ChevronRight/></button>
        </div>
      </div>
      <div v-if="!current || !draft" class="jade-empty">
        <ScanLine/>
        <h3>{{ origin!=='all'?'暂无符合筛选条件的样本':annotating ? '先添加一张全景图' : '等待全景原图' }}</h3>
        <button v-if="origin!=='all'" class="jade-action" @click="showSample('')">查看全部样本</button>
        <p>按布场或光照条件建立场次，保留取料区原始画面。</p>
        <button v-if="annotating" class="jade-action" @click="emit('step','collect')">前往采集<ChevronRight/></button>
      </div>
      <template v-else-if="annotating">
        <div class="jade-row tools" role="group" aria-label="轮廓工具">
          <button data-testid="jade-draw" :class="{active:draft.tool==='draw'}" :disabled="pending || inProgress || draft.masks.length>=64" @click="toggle('draw')"><PenTool/>新增轮廓</button>
          <button data-testid="jade-cut" :class="{active:draft.tool==='cut'}" :disabled="pending || inProgress || draft.selected<0 || draft.masks.length>=64" @click="toggle('cut')"><Scissors/>拆分粘连</button>
          <button data-testid="jade-undo" :disabled="pending || !(draft.undo.length || inProgress)" @click="undo"><Undo2/>撤销</button>
          <button data-testid="jade-remove" :disabled="pending || draft.tool!=='edit' || draft.selected<0" @click="removeMask"><Trash2/>移除</button>
          <button v-if="draft.tool==='draw'" class="jade-primary" data-testid="jade-close" :disabled="pending || draft.path.length<3" @click="close"><Check/>闭合 {{ draft.path.length }} 点</button>
          <button v-if="draft.tool!=='edit'" :disabled="pending" @click="cancel"><X/>取消</button>
        </div>
        <MaskCanvas :sample="current" :masks="draft.masks" :tool="draft.tool" :selected="draft.selected" :color="color" :path="draft.path" :disabled="pending"
                    @select="draft.selected = $event" @insert="edit(-1,$event)" @move="edit" @remove="edit" @point="point" @close="close"/>
        <p class="under" :class="warning ? 'warn' : 'muted'" role="status">{{ warning || hint }}</p>
      </template>
      <template v-else>
        <MaskCanvas :sample="current" :masks="[]"/>
        <div class="jade-row between under">
          <small>{{ current.meta?.camera === 'front' ? '全局摄像头' : current.meta?.camera === 'wrist' ? '夹爪摄像头' : '离线导入' }} · {{ splits[current.split] }}
            <template v-if="current.meta?.captured"> · {{ current.meta.captured }}</template>
            <template v-if="current.meta?.calibration_id"> · 标定 <span :title="String(current.meta.calibration_id)">{{ String(current.meta.calibration_id).slice(0,10) }}</span></template>
            <template v-if="current.meta?.board_error_mm!=null"> · 误差 {{ Number(current.meta.board_error_mm).toFixed(2) }} mm</template>
          </small>
          <button class="jade-primary" data-testid="jade-to-annotate" @click="emit('step','annotate')">标注此图<ChevronRight/></button>
        </div>
      </template>
    </div>

    <aside class="jade-side">
      <template v-if="!annotating">
        <section>
          <h3>采集场次</h3>
          <label>场次名称<input v-model="session" placeholder="例如 校内布场 A" maxlength="64" list="jade-sessions" data-testid="jade-session" :disabled="pending"/></label>
          <datalist id="jade-sessions"><option v-for="[name] of sessions" :key="name" :value="name"/></datalist>
          <label>数据划分
            <select v-model="split" :disabled="!!existing || pending" data-testid="jade-split">
              <option v-for="(caption,key) in splits" :key="key" :value="key">{{ caption }}</option>
            </select>
          </label>
          <p class="muted">{{ invalidSession || (existing ? '已有场次沿用原划分。可在下方整场调整。' : '同一场次只进入一个集合，避免相似画面泄漏。') }}</p>
          <div class="jade-pair">
            <button class="jade-primary" data-testid="jade-capture" :disabled="pending || !!blocked || !!invalidSession" @click="capture('front')"><Camera/>采集全景原图</button>
            <button class="jade-action" data-testid="jade-capture-wrist" :disabled="pending || !!blocked || !!invalidSession" @click="capture('wrist')"><Camera/>采集夹爪原图</button>
          </div>
          <p v-if="blocked" class="warn">{{ blocked }}</p>
          <p v-else class="muted">仅读取所选摄像头的一帧，机械臂保持不动。夹爪样本可用于无补光环境训练。</p>
          <input ref="imageInput" type="file" accept="image/png,image/jpeg" multiple hidden data-testid="jade-import" @change="upload($event,false)"/>
          <input ref="archiveInput" type="file" accept=".zip" hidden data-testid="jade-zip" @change="upload($event,true)"/>
          <div class="jade-pair">
            <button class="jade-action" :disabled="locked || pending || !!invalidSession" @click="imageInput?.click()"><ImagePlus/>导入图片</button>
            <button class="jade-action" :disabled="locked || pending" @click="archiveInput?.click()"><FileArchive/>导入数据集</button>
          </div>
          <p class="muted">支持多张 JPEG、PNG 或本站导出的 ZIP。数据集沿用原标注和场次。</p>
          <p v-if="imported" class="blue" role="status">{{ imported }}</p>
        </section>
        <section>
          <h3>按场次划分 <small>已审核 / 总数</small></h3>
          <p v-if="!sessions.size" class="muted">准备独立的训练、验证和留出场次。</p>
          <div v-for="[name,group] of sessions" :key="name" class="jade-row assign">
            <button class="jade-truncate" :title="name" @click="session=name; filter=name; origin='all'; selected=''">{{ name }}</button>
            <small>{{ group.reviewed }}/{{ group.count }}</small>
            <select :aria-label="name+' 数据划分'" :value="group.split" :disabled="locked || pending" @change="assign(name,$event)">
              <option v-for="(caption,key) in splits" :key="key" :value="key">{{ caption }}</option>
            </select>
          </div>
        </section>
      </template>
      <template v-else-if="current && draft">
        <section>
          <div class="jade-row between"><h3>轮廓标注</h3><small :class="{warn:changed,ok:!changed&&current.reviewed}">{{ changed?'未保存':current.reviewed?'已审核':current.revision?'已存草稿':'待标注' }}</small></div>
          <div class="jade-row">
            <select v-model="source" :disabled="pending" aria-label="预标注来源">
              <option value="opencv">OpenCV</option>
              <option v-for="model of models" :key="model.id" :value="model.id" :title="model.id">{{ classLabel(model) }} · {{ modelLabel(model.id) }}</option>
            </select>
            <button data-testid="jade-suggest" class="jade-action" :disabled="locked || pending || inProgress" @click="suggest(source)"><WandSparkles/>预标注</button>
          </div>
          <small v-if="provenance" class="blue" data-testid="jade-auto-meta">{{provenance}}</small>
          <small>预标注会替换轮廓，可撤销。只圈玉石和实体障碍物，排除反光与阴影。</small>
          <div class="jade-row between">
            <b>{{ draft.tool==='draw'?'新轮廓类别':draft.selected>=0?'轮廓 '+(draft.selected+1):'选择类别' }}</b>
            <small>共 {{ draft.masks.length }} 个</small>
          </div>
          <div class="shade-buttons">
            <button v-for="(item,key) of shades" :key="key" :data-testid="'jade-color-'+key" :disabled="pending || draft.tool==='cut'"
                    :aria-pressed="color===key" :style="{'--shade':item.ink}" @click="setColor(key)"><i/>{{ label(key) }}</button>
          </div>
          <div v-if="draft.masks.length" class="mask-list">
            <button v-for="(mask,i) of draft.masks" :key="i" :disabled="pending || draft.tool!=='edit'"
                    :class="{active:i===draft.selected}" :style="{'--shade':shades[mask.color].ink}" @click="draft.selected=i">
              <i/>{{ String(i+1).padStart(2,'0') }}　{{ label(mask.color) }}<small class="ml-auto">{{ mask.points.length }} 点</small>
            </button>
          </div>
          <label v-else class="jade-check"><input v-model="draft.empty" type="checkbox" data-testid="jade-empty" :disabled="pending || inProgress"/>确认空板（无玉石或障碍物）</label>
        </section>
        <section class="review">
          <p v-if="locked" class="warn">任务进行中，结束后可保存和审核。</p>
          <p v-else-if="conflict" class="warn">这张图的标注已在别处更新。请核对后恢复最新版本。</p>
          <p v-else-if="inProgress" class="warn">请先完成轮廓或取消本次操作。</p>
          <p v-else class="muted">审核后才能冻结为训练数据。保存草稿会撤销此图的审核标记。</p>
          <div class="jade-pair">
            <button data-testid="jade-save" class="jade-action" :disabled="locked || pending || inProgress || conflict" @click="save(false)"><Save/>存草稿</button>
            <button data-testid="jade-review" class="jade-primary" :disabled="locked || pending || inProgress || conflict || (!draft.masks.length && !draft.empty)" @click="save(true)"><CheckCircle2/>审核通过</button>
          </div>
          <button v-if="changed || conflict" :disabled="pending" @click="discard">恢复已保存标注</button>
          <button v-else-if="current.reviewed" class="blue" @click="emit('step','train')">前往训练<ChevronRight/></button>
        </section>
      </template>
      <section v-else><h3>轮廓标注</h3><p class="muted">从左侧样本库选择全景图片，逐个核对玉石和障碍物的轮廓。</p></section>
    </aside>
  </section>
</template>

<style scoped>
.jade-layout.sample-layout { grid-template-columns: clamp(175px,16vw,245px) minmax(0,1fr) var(--inspector); }
.shelf, .image-region { min-width: 0; min-height: 0; display: flex; flex-direction: column; }
.shelf { border-right: 1px solid var(--line); background: #171b21; padding: 14px 10px 0; gap: 10px; }
.shelf h3 { margin-left: 4px; }
.thumbnails { min-height: 0; overflow-y: auto; }
.thumbnails button { width: 100%; justify-content: flex-start; padding: 8px 5px; text-align: left; border-bottom: 1px solid #2b3139; }
.thumbnails img { width: 52px; height: 42px; object-fit: contain; border-radius: 4px; background: #0d1116; }
.thumbnails span { min-width: 0; }
.thumbnails b { display: block; overflow: hidden; text-overflow: ellipsis; font-weight: 500; margin-bottom: 3px; }
.thumbnails small { font-size: 11px; }
.caption, .under { padding: 9px 14px; min-height: 40px; flex-wrap: wrap; }
.caption { border-bottom: 1px solid var(--line); }
.caption button { padding: 0 5px; min-height: 26px; }
.caption span:first-child { max-width: 55%; }
.under { border-top: 1px solid var(--line); line-height: 1.7; }
.tools { padding: 7px 10px; flex-wrap: wrap; background: #1a2028; }
.tools button { padding: 0 8px; }
.jade-row.assign { display: grid; grid-template-columns: minmax(0,1fr) auto 82px; }
.assign button { padding: 0; text-align: left; display: block; }
.shade-buttons { display: grid; grid-template-columns: repeat(3,1fr) 1.25fr; gap: 4px; }
.shade-buttons button { padding: 0 3px; gap: 4px; font-size: 13px; border: 1px solid #414b5a; }
.shade-buttons button[aria-pressed=true] { background: #263440; border-color: var(--shade); color: #fff; }
.shade-buttons i, .mask-list i { width: 9px; height: 9px; border-radius: 50%; background: var(--shade); }
.mask-list { display: grid; gap: 2px; max-height: clamp(98px,20vh,190px); overflow-y: auto; }
.mask-list button { justify-content: flex-start; }
.review { margin-top: auto; position: sticky; bottom: 0; background: var(--panel); border-top: 1px solid var(--line); }
</style>
