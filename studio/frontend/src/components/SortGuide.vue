<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { ArrowLeft, ArrowRight, Camera, Check, Crosshair, Save, Settings2 } from 'lucide-vue-next'
import { colorSort, colorsFor, contestColorsFor, liveBoardReady, showRawFirst, usesContestStones, type Color, type OpenConfig, type TableCheck } from '../services/colorSort'
import { dimensions, graspProblem, printSpec, layoutProblem, onBoard, onRobot, uSlot as slot } from '../utils/tableLayout'
import { dropProblem, initialColors, initialDrops, setContestStones, withDrops } from '../utils/contestLayout'
import TableBoard from './TableBoard.vue'
import BoardMeasure from './BoardMeasure.vue'
import BoardMarks from './BoardMarks.vue'
import GrayProjection from './GrayProjection.vue'
import CalibrationNotice from './CalibrationNotice.vue'

const props=defineProps<{config:OpenConfig;disabled:boolean;cameras:string}>()
const emit=defineEmits<{checking:[busy:boolean];geometry:[valid:boolean];save:[cfg:OpenConfig];advanced:[]}>()
// Keep the colour mode and assignments local until preview and confirmation.
const table=ref({...props.config.table})
const sheet=computed(()=>printSpec(table.value))
const shape=computed(()=>dimensions(table.value))
const step=ref(0)
const steps=computed(()=>['核对底板和双摄',sheet.value?'分配落点颜色':'设置编号落点','预览并保存'])
const entries=ref(initialDrops(table.value))
const contestStones=computed({
  get:()=>usesContestStones(table.value),
  set:(enabled:boolean)=>{
    if(!sheet.value)return
    table.value.destinations=entries.value
    setContestStones(table.value,enabled)
    palette.value=entries.value.map(d=>d.color)
  },
})
const colors=computed(()=>colorsFor(table.value))
const options=computed(()=>contestStones.value?contestColorsFor(table.value):colors.value)
// Preserve an imported numbering scheme, including sparse and single-item sets.
const numbered=!!table.value.destinations?.length
const palette=ref<Color[]>(numbered?entries.value.map(d=>d.color):[...initialColors])
const ids=numbered?entries.value.map(d=>d.id):initialColors.map((_,i)=>i+1)
const active=ref(ids[0])
const point=computed(()=>entries.value.find(d=>d.id===active.value))
const candidate=computed(()=>withDrops(table.value,entries.value))
const xy=computed(()=>point.value?onBoard(table.value,point.value.xy):[])
const problem=computed(()=>dropProblem(candidate.value,entries.value)||layoutProblem(candidate.value,props.config.pick_z)||graspProblem(props.config))
const checked=ref(false)
const confirmed=ref(false)
const waiting=ref(false)
const disabled=computed(()=>waiting.value||props.disabled)
const failure=ref('')
const pair=shallowRef<{front:string;wrist:string}>()
const report=shallowRef<TableCheck>()
const raw=ref(false)
const worstFit=computed(()=>{
  const errors=Object.entries(report.value?.board?.fit_errors_mm ?? {})
  return errors.sort((a,b)=>b[1]-a[1])[0]
})
const blank=ref(false)
const complete=computed(()=>entries.value.length===palette.value.length&&!problem.value&&!blank.value)
const missing=computed(()=>ids.find(n=>!entries.value.some(d=>d.id===n)))
const previewReady=computed(()=>liveBoardReady(report.value))
const labels=['向右','向下']

function assign(p:number[],advance=true){
  if(sheet.value||disabled.value||step.value!==1)return
  const item=point.value
  if(item)item.xy=p
  else {
    entries.value.push({id:active.value,color:palette.value[ids.indexOf(active.value)],xy:p})
    entries.value.sort((a,b)=>ids.indexOf(a.id)-ids.indexOf(b.id))
  }
  // The operator chooses which point to edit. Never advance on an invalid click.
  if(advance&&!problem.value&&missing.value)active.value=missing.value
}
function changeAxis(i:number,value:number){
  const pair=[...xy.value]
  pair[i]=value
  assign(onRobot(table.value,pair[0],pair[1]),false)
}
function swapColor(i:number,event:Event){
  const next=(event.target as HTMLSelectElement).value as Color
  const old=palette.value.indexOf(next)
  if(old!==-1)palette.value[old]=palette.value[i]
  palette.value[i]=next
  for(const e of entries.value)e.color=palette.value[ids.indexOf(e.id)]
}
function draft():OpenConfig {
  return JSON.parse(JSON.stringify({...props.config,table:{...candidate.value,surveyed:false}}))
}
watch([entries,palette,contestStones,()=>table.value.contest_third],()=>{report.value=undefined;confirmed.value=false;failure.value=''}, {deep:true})
watch(()=>props.cameras,()=>{
  pair.value=report.value=undefined
  checked.value=confirmed.value=false
  step.value=0
})
async function inspect(){
  if(disabled.value)return
  const source=props.cameras
  const stage=step.value
  waiting.value=true
  emit('checking',true)
  failure.value=''
  try {
    if(stage===0){
      checked.value=false
      pair.value=undefined
      const front=await colorSort.snapshot('front')
      if(source!==props.cameras)return
      const wrist=await colorSort.snapshot('wrist')
      if(source===props.cameras) pair.value={front:front.image,wrist:wrist.image}
    }else if(stage===2&&complete.value) {
      confirmed.value=false
      report.value=undefined
      emit('geometry',false)
      const result=await colorSort.board(draft(),false)
      if(source!==props.cameras)return
      if(!result.image||result.simulated!==false)throw new Error('未取得实拍底板，请重新核对双摄。')
      report.value=result
      raw.value=showRawFirst(result)||!result.board
      if(previewReady.value)emit('geometry',true)
      else if(!result.geometry_error&&result.geometry_ok!==false)failure.value='未取得底板定位结果，请重新拍摄。'
    }
  }catch(e){failure.value=(e as Error).message}
  finally { waiting.value=false; emit('checking',false) }
}
function next(){
  if(disabled.value)return
  if(step.value===0&&checked.value&&pair.value) {
    active.value=missing.value??ids[0]
    step.value=1
  }else if(step.value===1&&complete.value){
    step.value=2
    void inspect()
  }else if(step.value===2&&confirmed.value&&complete.value&&previewReady.value){
    const cfg=draft()
    cfg.table.surveyed=true
    emit('save',cfg)
  }
}
</script>

<template>
  <div class="guide" data-testid="sort-guide">
    <ol aria-label="设置步骤">
      <li v-for="(name,i) in steps" :key="name" :aria-current="step===i?'step':undefined" :class="{done:i<step}">
        <b><Check v-if="i<step"/><template v-else>{{ i+1 }}</template></b>{{ name }}
      </li>
    </ol>
    <section class="preview">
      <div class="spread">
        <h3>{{ step===0&&pair?'双摄实拍':step===2?'实拍与编号对照':sheet?sheet.label+' 实体板 · 底板俯视图':'底板俯视图' }}</h3>
        <button v-if="step===2&&report?.raw_image&&previewReady" class="toggle"
                data-testid="calibration-toggle-raw" @click="raw=!raw">{{raw?'查看校正图':'查看原图'}}</button>
        <small v-else>{{ step===1?'从板左上角向右、向下量 · mm':'仅查看 · 机械臂不移动' }}</small>
      </div>
      <div class="scene" v-if="step===0&&pair">
        <figure v-for="(image,key) in pair" :key="key">
          <img :src="image" :alt="key==='front'?'全局摄像头':'夹爪摄像头'"/>
          <figcaption>{{ key==='front'?'全局摄像头':'夹爪摄像头' }}</figcaption>
        </figure>
      </div>
      <div v-else-if="step===2" class="scene">
        <svg v-if="report?.image" viewBox="0 0 640 480" :aria-label="raw?'全景相机原图':'实拍落点预览'">
          <image :href="raw&&report.raw_image||report.image" width="640" height="480"/>
          <GrayProjection v-if="raw" :quality="report.quality"/>
          <BoardMarks v-else-if="report.board" :board="report.board" :slots="report.all_slots" :table="candidate"/>
        </svg>
        <p v-else>{{ waiting?'正在核对全局摄像头、九码和目标位置…':'请检查右侧提示，核对后重试。' }}</p>
      </div>
      <div v-else class="scene">
        <TableBoard :table="step===1?candidate:table" :edit-number="step===1&&!disabled&&!sheet?active:undefined" @drop="assign" />
      </div>
      <p v-if="step===0">全局摄像头看清九张定位码和取料区。夹爪摄像头需看清两指和夹持区，用于抓取对准。</p>
      <p v-if="step===1&&sheet">三个落点已印在 {{sheet.label}} 实体板上，圆心固定。点选编号查看坐标，使用右侧菜单分配颜色。</p>
      <p v-else-if="step===1">红框是取料区，紫框随落点调整。每个虚线圈直径 90 mm，圈内留白，数字印在圈外。</p>
      <p v-if="step===2&&report">
        <template v-if="!previewReady">保留了全景原图，请检查底板位置和定位码后重新拍摄。</template>
        <template v-else-if="raw">原图仅标出部分采样区，绿框有效，红色虚线框未采用。切到校正图核对落点。</template>
        <template v-else>请核对每个编号的圆心。保存仅更新工位，抓取前会重新检查画面。</template>
      </p>
    </section>
    <Teleport defer to="#sorting-tools">
      <div class="guide-panel tool-forms" :class="{reviewing:step===2}">
        <section v-if="step===0">
          <h3>匹配这套工位 <small>毫米</small></h3>
          <div class="kv"><span>底板宽 × 深</span><strong>{{ shape.width }} × {{ shape.depth }}</strong></div>
          <div v-if="sheet" class="kv" data-testid="guide-sheet"><span>{{sheet.label}} 板厚 / 板面高差</span><strong>{{sheet.thickness}} / {{table.corner?.surface_z_mm}}</strong></div>
          <div v-if="sheet" class="kv"><span>U 型卡口 · 左翼 {{slot.left}}</span><strong>{{slot.right-slot.left}} × {{slot.depth}}</strong></div>
          <div v-else-if="table.corner" class="kv"><span>左上角缺口</span><strong>{{table.corner.width_mm}} × {{table.corner.depth_mm}}</strong></div>
          <div v-if="sheet?.layout==='r2'" class="kv"><span>落点设置</span><strong>{{table.colored_trays?'实体盘 · 请复核实测值':'裸板 · 未启用实体盘'}}</strong></div>
          <div class="kv"><span>玉石高度</span><strong>{{table.stone_height_mm}}</strong></div>
          <div class="kv"><span>全局 / 夹爪摄像头</span><strong>{{ cameras }}</strong></div>
          <button class="btn-industrial" data-testid="guide-snapshots" :disabled="disabled" @click="inspect">
            <Camera/>{{waiting?'读取中…':pair?'重新查看双摄':'查看双摄画面'}}
          </button>
          <label class="confirm"><input type="checkbox" v-model="checked" :disabled="disabled||!pair" data-testid="guide-checked">
            双摄画面正确，底座已对齐，板面、玉石尺寸和夹爪设置与现场相符</label>
        </section>
        <section v-if="step===1">
          <h3>{{sheet?sheet.label+' 实体板 · 核对颜色':'选择编号，再点图定位'}}</h3>
          <label v-if="sheet" class="confirm"><input type="checkbox" v-model="contestStones" :disabled="disabled" data-testid="guide-contest-stones">
            使用标准玉石配色</label>
          <label v-if="contestStones" class="entry"><span>第三块玉石</span>
            <select v-model="table.contest_third" :disabled="disabled" data-testid="guide-contest-third">
              <option :value="undefined">乳白</option><option value="taupe">灰棕</option>
            </select>
          </label>
          <p class="meta">{{sheet?'落点按图纸固定。':table.destinations?.length?'已加载上次位置。':'1 号沿用旧 B 点作为参考。'}} 修改颜色时，已有的对应关系将互换。</p>
          <div class="entry" v-for="(color,i) in palette" :key="i">
            <button class="slot" :aria-pressed="active===ids[i]" :data-testid="'slot-'+ids[i]" :disabled="disabled" @click="active=ids[i]">
              <i :style="{background:colors[color].swatch}"></i>{{ids[i]}} 号
              <small>{{sheet?'印刷落点':entries.some(d=>d.id===ids[i])?'已定位':'待点选'}}</small>
            </button>
            <select :value="color" :aria-label="ids[i]+' 号玉石颜色'" :disabled="disabled" @change="swapColor(i,$event)">
              <option v-for="(item,k) in options" :key="k" :value="k">{{item.name}}</option>
            </select>
          </div>
          <div v-if="sheet" class="kv"><span>{{active}} 号向右 / 向下</span><strong :data-testid="sheet.layout+'-slot-position'">{{xy.join(' / ')}} mm</strong></div>
          <div v-else-if="point" class="fields">
            <label v-for="(v,i) in xy" :key="i">{{ active }} 号{{ labels[i] }}
              <BoardMeasure :disabled="disabled" :value="v" @change-value="changeAxis(i,$event)" @incomplete="blank=$event"/>
            </label>
          </div>
          <p class="warn" v-if="problem">{{problem}}</p>
          <p v-else-if="missing" class="prompt"><Crosshair/>在图上点选 {{active}} 号位置。</p>
        </section>
        <section v-if="step===2">
          <h3>颜色与落点 <small>向右 / 向下 · mm</small></h3>
          <div v-for="d in entries" :key="d.id" class="kv"><span><i :style="{background:colors[d.color].swatch}"></i>
            {{colors[d.color].name}} → {{d.id}} 号</span><b>{{onBoard(table,d.xy).join(' / ')}}</b>
          </div>
          <template v-if="report?.board&&previewReady">
            <p class="ok">底板定位通过
              <template v-if="report.board.samples"> · 有效帧 {{ report.board.samples.used }}/{{ report.board.samples.total }}</template>
            </p>
            <div v-if="worstFit" class="kv">定位码最大角点误差（{{ worstFit[0].padStart(2,'0') }} 号）<b>{{ worstFit[1].toFixed(2) }} mm</b></div>
            <div class="kv">独立复核码最大误差<b>{{ report.board.max_error_mm.toFixed(2) }} mm</b></div>
          </template>
          <CalibrationNotice v-if="report" :report="report"/>
          <button class="btn-industrial" :disabled="disabled" @click="inspect"><Camera/>重新拍摄</button>
          <label class="confirm"><input type="checkbox" v-model="confirmed" :disabled="disabled||!previewReady" data-testid="guide-confirm"/>
            落点已对齐，{{sheet?'已实测从臂展开净空，':''}}底板周围已清空，实际障碍物均已登记</label>
        </section>
        <section>
          <p class="warn" v-if="failure" role="alert">{{failure}}</p>
          <button class="btn-industrial primary" :disabled="disabled||(step===0?!checked:step===1?!complete:!confirmed||!previewReady)" data-testid="guide-next" @click="next">
            <Save v-if="step===2"/>{{step===2?'保存工位':step===1?'实拍核对落点':'下一步'}}<ArrowRight v-if="step!==2"/>
          </button>
          <button v-if="step" class="btn-industrial back" :disabled="disabled" @click="step--;failure='';confirmed=false"><ArrowLeft/>上一步</button>
          <button v-if="step===0" class="sub" :disabled="disabled" @click="emit('advanced')"><Settings2/>调整底板、标记与夹爪参数</button>
        </section>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.guide,.preview {display:flex; flex:1; min-height:320px; flex-direction:column; gap:14px; font-size:14px}
.guide {min-height:400px}
ol {display:grid; grid-template-columns:repeat(3,1fr);gap:10px}
li,.prompt,.slot,.kv span {display:flex;align-items:center;gap:8px}
li {color:var(--muted);padding:10px 12px;border-bottom:2px solid var(--line)}
li b {display:grid; place-items:center; border-radius:50%; background:var(--hover); width:24px; height:24px}
li[aria-current] {color:#a5caff; border-color:#468fef}
li[aria-current] b {background:#285995;color:white}
li.done b {color:#61dfb5;background:#193e35}
.preview {border:1px solid var(--line);border-radius:10px;padding:14px;background:var(--panel)}
.spread,.kv {display:flex; align-items:center; justify-content:space-between;gap:6px}
.kv strong,.kv b {font-family:var(--mono);font-size:14px}
.scene {flex:1;min-height:0;display:flex;gap:10px;align-items:center;justify-content:center}
.scene>svg,.scene img,figure {height:100%; min-width:0;object-fit:contain}
figure {flex:1;position:relative;display:grid;place-items:center;background:#0f161e;border-radius:8px}
figure img {width:100%;position:absolute;inset:0}
figcaption {position:absolute;left:8px;top:8px;border-radius:6px;padding:5px 9px;background:#10171ed0}
.preview p,.kv {font-size:13px;color:#b0c1d5}
.guide-panel {font-size:13px;line-height:1.6}
.guide-panel label.confirm:not(.field) {display:flex;gap:8px;align-items:baseline;cursor:pointer}
.reviewing section {padding:10px 0;gap:7px}
.reviewing section:last-child {display:grid;grid-template-columns:1fr 1.6fr}
.reviewing .back {order:-1}
.reviewing .warn {order:-2;grid-column:1/-1}
@media(max-height:820px) {
  .reviewing section {padding:8px 0;gap:5px;line-height:1.45}
}
.entry,.fields {display:grid;gap:8px;grid-template-columns:1fr 1fr}
.entry {grid-template-columns:minmax(116px,1.4fr) 1fr}
i {display:inline-block;width:11px;height:11px;border-radius:50%}
.slot {background:var(--hover);border:1px solid var(--line);justify-content:flex-start;font-size:13px}
.slot[aria-pressed=true] {border-color:#5999ef;background:#1d3556}
.slot small {margin-left:auto}
.toggle {font-size:13px;color:#bcd9ff;background:var(--hover);padding:6px 10px}
.sub,.prompt {color:#a5caff; font-size:13px}
</style>
