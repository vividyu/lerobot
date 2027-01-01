<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { ArrowLeft, Download, Play, RotateCcw, Square } from 'lucide-vue-next'
import {
  colorSort, colorsFor, stressScenes, type Color, type OpenConfig, type StressMode,
  type StressReport, type StressRequest, type StressRow, type StressScene,
} from '../services/colorSort'
import { StudioRequestError } from '../services/studioApi'
import { graspProblem, isPrinted, printSpec, layoutProblem } from '../utils/tableLayout'

const props=defineProps<{draft: OpenConfig; active: boolean; locked: boolean}>()
const emit=defineEmits<{busy:[busy:boolean]}>()
const mode=ref<StressMode>('screen')
const scene=ref<StressScene>('mixed')
const seed=ref(42)
const rounds=ref(20)
const modes={screen:'快速筛查',full:'完整模拟'}
const phases={running:'测试中',completed:'已完成',stopped:'已停止',error:'测试异常'}
const sceneKeys=(Object.keys(stressScenes) as StressScene[]).filter((k):k is StressRow['scenario']=>k!=='mixed')
const report=shallowRef<StressReport>()
const original=shallowRef<StressReport>()
const snapshot=shallowRef<OpenConfig>()
const restoring=ref(true)
const recovered=ref(false)
const pending=ref<'start'|'stop'|''>('')
const error=ref('')
const running=computed(()=>report.value?.phase==='running')
const busy=computed(()=>!!pending.value||running.value)
const full=computed(()=>(report.value?.mode??mode.value)==='full')
const stats=computed(()=>report.value?.stats)
const groups=computed(()=>{
  const selected=report.value?.scenario??scene.value
  return sceneKeys.filter(k=>selected==='mixed'||k===selected)
    .map(key=>({key,stats:report.value?.groups[key]}))
})
const problem=computed(()=>{
  if(!isPrinted(props.draft.table))return '压力测试仅支持 R1 和 R2 实体板。'
  if(!Number.isInteger(rounds.value)||rounds.value<1||rounds.value>1000)return '测试轮数须为 1 至 1000 的整数。'
  if(!Number.isInteger(seed.value)||seed.value<0||seed.value>2147483647)return '种子须为 0 至 2147483647 的整数。'
  return layoutProblem(props.draft.table,props.draft.pick_z)||graspProblem(props.draft)
})
const failures=computed(()=>report.value?.results.filter(row=>!row.passed)??[])
const tab=ref<'compare'|'failures'>('compare')
const selectedIndex=ref(0)
const chosen=computed(()=>failures.value[selectedIndex.value])
const plot=computed(()=>{
  const table=snapshot.value?.table
  if(!table||!chosen.value?.stones.length)return
  // pick_bounds limits the centres, not the silhouettes. Allow a full radius on all sides.
  const [x0,y0,x1,y1]=table.pick_bounds
  const radius=table.stone_radius_mm
  const pad=radius+4
  const width=x1-x0, height=y1-y0
  return {x:x0,y:-y1,width,height,radius,viewBox:[x0-pad,-y1-pad,width+2*pad,height+2*pad].join(' ')}
})
const pct=(n?:number,d?:number)=>n==null||!d?'—':(100*n/d).toFixed(1)+'%'
function elapsed(ms:number){
  if(ms<1000)return Math.round(ms)+' ms'
  if(ms<60000)return (ms/1000).toFixed(1)+' s'
  const minutes=Math.floor(ms/60000)
  return minutes<60?minutes+' 分 '+Math.floor(ms/1000)%60+' 秒':
    Math.floor(minutes/60)+' 时 '+minutes%60+' 分'
}
const sheet=computed(()=>printSpec(snapshot.value?.table??props.draft.table))
const colors=computed(()=>colorsFor(snapshot.value?.table??props.draft.table))
const colorName=(color:string)=>colors.value[color as Color]?.name??color
const swatch=(color:string)=>colors.value[color as Color]?.swatch??'#b4becb'
const showOrder=(row:StressRow)=>row.order.join(' → ')||'—'
const rateTitle=computed(()=>full.value?'三石分拣成功率':'三石筛查通过率')
const metrics=computed(()=>{
  const s=stats.value
  const total=s?.rounds
  return [
    [rateTitle.value,pct(s?.passed,total),total?s!.passed+' / '+total+' 轮':'每轮 3 块'],
    [full.value?'首抓成功率':'识别率',full.value?pct(s?.first_ok,s?.attempts):pct(s?.recognized,s?.stones),
      full.value?(s?.attempts?s.first_ok+' / '+s.attempts+' 块':'按尝试目标'):(s?.stones?s.recognized+' / '+s.stones+' 块':'按原石数量')],
    ...(full.value?[
      ['识别率',pct(s?.recognized,s?.stones),s?.stones?s.recognized+' / '+s.stones+' 块':'按原石数量'],
      ['重试次数',total?s!.retries:'—','次'],
    ]:[]),
    ['无可行方案',total?s!.unavailable:'—','轮'],
    ['需人工处理',total?s!.assistance:'—','轮'],
    ['平均耗时',total?elapsed(s!.mean_ms):'—','每轮计算'],
  ]
})
watch(busy,value=>emit('busy',value),{flush:'sync'})

let timer:number|undefined
let revision=0
let failedPolls=0
function schedule(delay:number){
  clearTimeout(timer)
  if(running.value)timer=window.setTimeout(()=>request('poll'),delay)
}
function validReport(job:StressReport|null):job is StressReport{
  return !!job&&job.simulated===true&&typeof job.id==='string'&&!!job.id&&
    Object.hasOwn(phases,job.phase)&&Object.hasOwn(modes,job.mode)&&Object.hasOwn(stressScenes,job.scenario)&&
    Number.isInteger(job.seed)&&Number.isInteger(job.total)&&job.total>0&&Array.isArray(job.results)&&
    !!job.stats&&!!job.groups
}
// Only the gateway can tell us what is still running. Keep the original
// request private to this report so replay never borrows the current survey.
async function reconnect(){
  const version=revision
  restoring.value=true
  try{
    const {job,config}=await colorSort.currentStress()
    if(version!==revision||!validReport(job)||job.phase!=='running')return
    mode.value=job.mode
    scene.value=job.scenario
    rounds.value=job.total
    seed.value=job.seed
    snapshot.value=isPrinted(config?.table)?config:undefined
    original.value=undefined
    selectedIndex.value=0
    tab.value='compare'
    report.value=job
    recovered.value=true
    error.value=''
    failedPolls=0
    schedule(700)
  } catch {
    // An unavailable discovery endpoint must never prevent a new request.
  } finally {
    if(version===revision)restoring.value=false
  }
}
onMounted(reconnect)
async function request(action:'start'|'poll'|'stop',input?:StressRequest,replay=false){
  const current=report.value
  if(action==='start'?restoring.value||busy.value||props.locked||!input:!current||!running.value||pending.value)return
  const version=++revision
  clearTimeout(timer)
  pending.value=action==='poll'?'':action
  if(action!=='poll')error.value=''
  try{
    const result=action==='start'?await colorSort.stress(input!):
      action==='stop'?await colorSort.stressStop(current!.id):await colorSort.stressStatus(current!.id)
    if(version!==revision)return
    if(!validReport(result)||(action!=='start'&&result.id!==current?.id))
      throw new Error('未收到对应的离线测试结果，请检查网关版本。')
    failedPolls=0
    if(action==='start'){
      if(replay)original.value=current
      else{
        recovered.value=false
        snapshot.value=input!.config
        original.value=undefined
        selectedIndex.value=0
      }
      tab.value='compare'
    }
    error.value=''
    report.value=result
    schedule(props.active?700:2500)
  } catch(e){
    if(version!==revision)return
    error.value=(e as Error).message
    if(action==='start'){
      // The gateway might have accepted the start before the response was lost.
      await reconnect()
    }else if(current){
      if(e instanceof StudioRequestError&&[404,410,422].includes(e.status)){
        report.value={...current,phase:'error',message:'任务已失效，仅保留最后一次查询结果。'}
      }else if(action==='poll'&&++failedPolls>=3){
        report.value={...current,phase:'error',message:'进度连接中断。重新打开压力测试页可找回仍在运行的任务。'}
      }else{
        error.value=(action==='stop'?'停止尚未确认。':'进度更新失败，正在重试。')+error.value
        schedule(2000)
      }
    }
  }finally{
    if(version===revision)pending.value=''
  }
}
function start(){
  if(problem.value)return
  const config=JSON.parse(JSON.stringify(props.draft)) as OpenConfig
  void request('start',{config,mode:mode.value,scenario:scene.value,seed:seed.value,rounds:rounds.value})
}
function replay(){
  const row=chosen.value
  if(!report.value||original.value||!snapshot.value||!row)return
  void request('start',{config:snapshot.value,mode:report.value.mode,scenario:row.scenario,seed:row.seed,rounds:1},true)
}
function restore(){
  if(!original.value||busy.value)return
  report.value=original.value
  original.value=undefined
  tab.value='failures'
  error.value=''
}
function download(){
  const job=report.value
  if(!job||!snapshot.value||busy.value)return
  const data={generated:new Date().toISOString(),config:snapshot.value,...job}
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}))
  link.download=['nexarm',sheet.value?.layout,job.mode,job.scenario,job.seed,job.done].join('-')+'.json'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}
onBeforeUnmount(()=>{
  ++revision
  clearTimeout(timer)
  // Navigating away or reloading never cancels a gateway-owned test.
  emit('busy',false)
})
</script>

<template>
  <div class="stress" data-testid="stress-workspace">
    <section class="overview">
      <div class="line">
        <h3>{{original?'单例复现':sheet?.label+' 三石分拣'}} · {{modes[report?.mode??mode]}} · {{stressScenes[report?.scenario??scene]}}</h3>
        <span v-if="report">种子 {{report.seed}} · {{elapsed(report.elapsed_ms)}}</span>
        <strong role="status" data-testid="stress-progress" :class="{warn:report?.phase==='error'}">
          {{pending==='start'?'正在启动':pending==='stop'?'正在停止':report?phases[report.phase]:'待开始'}}
          {{report?.done??0}} / {{report?.total??(rounds||0)}} 轮
        </strong>
      </div>
      <progress :max="report?.total||1" :value="report?.done??0" aria-label="压力测试进度"/>
      <div class="metrics" data-testid="stress-stats">
        <div v-for="[label,value,unit] in metrics" :key="label">
          <span>{{label}}</span><b>{{value}}</b><small>{{unit}}</small>
        </div>
      </div>
    </section>
    <div class="line switches">
      <button :aria-pressed="tab==='compare'" @click="tab='compare'">分场景结果</button>
      <button data-testid="stress-failures" :aria-pressed="tab==='failures'" :disabled="!failures.length"
              @click="tab='failures'">未通过样本 · {{failures.length}}</button>
      <button v-if="original" data-testid="stress-return" :disabled="busy" @click="restore"><ArrowLeft/>返回整批结果</button>
      <span v-else class="hint">{{report?.message||'完成一轮后更新统计'}}</span>
    </div>
    <p v-if="error" class="warn" role="alert">{{error}}</p>
    <div v-if="tab==='compare'" class="compare" data-testid="stress-groups">
      <table>
        <thead><tr><th>场景</th><th>通过 / 总轮数</th><th>{{full?'成功率':'通过率'}}</th><th>识别率</th>
          <th v-if="full">首抓成功率</th><th v-if="full">重试</th><th>无可行</th><th>需人工</th><th>平均耗时</th>
        </tr></thead>
        <tbody>
          <tr v-for="{key,stats:s} in groups" :key="key">
            <th>{{stressScenes[key]}}</th><td>{{s?.rounds?s.passed+' / '+s.rounds:'—'}}</td>
            <td><span class="ratio" :class="{warn:s?.rounds&&s.passed<s.rounds}">{{pct(s?.passed,s?.rounds)}}</span></td>
            <td>{{pct(s?.recognized,s?.stones)}}</td>
            <td v-if="full">{{pct(s?.first_ok,s?.attempts)}}</td><td v-if="full">{{s?.rounds?s.retries:'—'}}</td>
            <td>{{s?.rounds?s.unavailable:'—'}}</td><td>{{s?.rounds?s.assistance:'—'}}</td>
            <td>{{s?.rounds?elapsed(s.mean_ms):'—'}}</td>
          </tr>
        </tbody>
      </table>
      <p v-if="original&&report?.results[0]" class="line replay" data-testid="stress-replayed">
        <strong :class="report.results[0].passed?'ok':'warn'">{{report.results[0].passed?'复现通过':'复现未通过'}}</strong>
        {{report.results[0].reason||'顺序 '+showOrder(report.results[0])}}
      </p>
    </div>
    <div v-else-if="chosen" class="cases">
      <div class="rows">
        <button v-for="(row,i) in failures" :key="i" :aria-pressed="selectedIndex===i" @click="selectedIndex=i">
          <b>{{stressScenes[row.scenario]}} · 种子 {{row.seed}}</b><span>{{row.reason||'未完成'}}</span>
        </button>
      </div>
      <section data-testid="stress-sample">
        <div class="line">
          <h3>{{stressScenes[chosen.scenario]}} · 种子 {{chosen.seed}}</h3>
          <button v-if="!original" class="replay-btn" data-testid="stress-replay" :disabled="busy||locked||!snapshot" @click="replay"><RotateCcw/>复现本轮</button>
        </div>
        <div class="sample-body">
          <div>
            <p class="warn">{{chosen.reason||'该轮未通过'}}{{chosen.unavailable?' · 无可行方案':''}}</p>
            <p v-if="chosen.shift_px||chosen.shadow_strength!=null" class="conditions">
              <span v-if="chosen.shift_px">机位偏移 X / Y　{{chosen.shift_px.join(' / ')}} px</span>
              <span v-if="chosen.shadow_strength!=null">阴影暗化　{{(chosen.shadow_strength*100).toFixed(1)}}%</span>
            </p>
            <p>识别 {{chosen.recognized}} / 3 块 <template v-if="full"> · 完成 {{chosen.completed}} 块 · 重试 {{chosen.retries}} 次</template>
              · 顺序 {{showOrder(chosen)}} · {{elapsed(chosen.ms)}}</p>
            <table>
              <thead><tr><th>原石</th><th>桌面 X / Y · mm</th><th>朝向</th></tr></thead>
              <tbody><tr v-for="(stone,i) in chosen.stones" :key="i">
                <th><i :style="{background:swatch(stone.color)}"/>{{colorName(stone.color)}}</th>
                <td>{{stone.xy.map(n=>n.toFixed(1)).join(' / ')}}</td><td>{{stone.angle_deg.toFixed(1)}}°</td>
              </tr></tbody>
            </table>
          </div>
          <figure v-if="plot">
            <figcaption>模拟布局 <span>+Y ↑</span></figcaption>
            <svg :viewBox="plot.viewBox" role="img" data-testid="stress-layout" aria-label="原石模拟布局，桌面正 Y 轴向上">
              <title>虚线框为取料中心范围，短线表示原石长轴。仅供模拟复盘。</title>
              <rect :x="plot.x" :y="plot.y" :width="plot.width" :height="plot.height"
                    fill="#192633" stroke="#758aa0" stroke-dasharray="4 3" />
              <path :d="['M',plot.x,plot.y+plot.height/2,'h',plot.width,'M',plot.x+plot.width/2,plot.y,'v',plot.height].join(' ')"
                    stroke="#324556" />
              <g v-for="(stone,i) in chosen.stones" :key="i"
                 :transform="'translate('+stone.xy[0]+' '+(-stone.xy[1])+') rotate('+(-stone.angle_deg)+')'">
                <title>{{colorName(stone.color)}} · {{stone.angle_deg}}°</title>
                <ellipse :rx="plot.radius" :ry="stone.width_mm==null?plot.radius:stone.width_mm/2"
                         :fill="swatch(stone.color)" stroke="#0a1016" stroke-width="1.4"/>
                <line :x1="-plot.radius*.72" :x2="plot.radius*.72" stroke="#19232b" stroke-width="2.5" stroke-linecap="round"/>
                <circle r="2.8" fill="#19232b"/>
              </g>
            </svg>
          </figure>
        </div>
      </section>
    </div>
    <Teleport v-if="active" defer to="#sorting-tools">
      <div class="tool-forms stress-tools">
        <section>
          <h3>压力测试条件 <small>纯离线</small></h3>
          <p v-if="original&&report" class="meta">{{modes[report.mode]}} · {{stressScenes[report.scenario]}} · 种子 {{report.seed}} · 1 轮</p>
          <template v-else>
          <div class="line">
            <button v-for="(label,key) in modes" :key="key" :data-testid="'stress-'+key"
                    :disabled="busy||!!original" :aria-pressed="mode===key" @click="mode=key">{{label}}</button>
          </div>
          <p class="meta">{{mode==='screen'?'只检查识别和几何可行性，不执行抓放模拟。':'逐轮模拟识别、抓取、复核和放置，耗时更长。'}}</p>
          <label>场景<select v-model="scene" aria-label="压力测试场景" :disabled="busy||!!original">
            <option v-for="(name,key) in stressScenes" :key="key" :value="key">{{name}}</option>
          </select></label>
          <div class="fields">
            <label>测试轮数<input v-model.number="rounds" type="number" min="1" max="1000" :disabled="busy||!!original"></label>
            <label>随机种子<input v-model.number="seed" type="number" min="0" max="2147483647" :disabled="busy||!!original"></label>
          </div>
          </template>
          <p v-if="recovered&&running" class="meta" data-testid="stress-resumed">已恢复进度，沿用开始测试时的草稿。</p>
          <p v-if="problem&&!busy&&!original" class="warn">{{problem}}</p>
          <button v-if="busy" data-testid="stress-stop" class="btn-industrial caution" :disabled="!!pending" @click="request('stop')">
            <Square/>{{pending==='stop'?'正在停止':'停止压力测试'}}
          </button>
          <button v-else-if="original" class="btn-industrial" @click="restore"><ArrowLeft/>返回整批结果</button>
          <button v-else class="btn-industrial primary" data-testid="stress-start" :disabled="restoring||locked||!!problem" @click="start">
            <Play/>开始压力测试
          </button>
          <button data-testid="stress-download" class="btn-industrial" :disabled="busy||!report?.done||!snapshot" @click="download">
            <Download/>导出{{original?'单例':'测试'}}结果 · JSON
          </button>
        </section>
        <section class="meta">
          <p>使用 {{printSpec(draft.table)?.label}} 草稿、合成图像、OpenCV 和模拟标定。不打开相机或串口，不移动实机。</p>
          <p v-if="running">网关运行期间，刷新后重新进入压力测试页可继续查看或停止。</p>
          <p>测试启用多抓点与顺序优化。未设置备用 J5 时使用虚拟档位，不改写工位。结果仅供软件验证。</p>
          <p>三块全部通过才计为通过一轮。未通过的轮次计入需人工处理。复现沿用原场景、种子和参数。</p>
        </section>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.stress {display:flex; flex-direction:column; gap:10px; flex:1; min-height:385px; min-width:0; font-size:13px; font-variant-numeric:tabular-nums;}
.overview,.compare,.cases {background:var(--panel); border:1px solid var(--line); border-radius:8px;}
.overview {padding:12px 16px;}
.line {display:flex; align-items:center; gap:10px; flex-wrap:wrap;}
h3 {font-size:14px; font-weight:600;}
.line>span,.metrics span,.metrics small {color:var(--muted); font-size:13px;}
.overview strong,.replay-btn,.hint {margin-left:auto;}
progress {display:block; width:100%; height:4px; border:none; border-radius:3px; overflow:hidden; margin:10px 0 12px;}
progress::-webkit-progress-bar {background:#313945;}
progress::-webkit-progress-value {background:#438bff;}
.metrics {display:grid; grid-auto-flow:column; grid-auto-columns:1fr;}
.metrics>div {display:grid; gap:2px; padding:0 8px; border-left:1px solid var(--line);}
.metrics>div:first-child {border:none; padding-left:0;}
.metrics b {font:600 clamp(18px,1.25vw,24px) var(--mono);}
.metrics>div:first-child b,.ratio:not(.warn) {color:#50d7a2;}
.stress button,.stress-tools .line button {background:var(--hover); font-size:13px;}
.stress button[aria-pressed=true],.stress-tools button[aria-pressed=true],.stress .replay-btn {color:#b5d6ff; background:#213958;}
.stress-tools .line button {flex:1;}
.switches {gap:6px;}
.hint {max-width:52%; overflow-wrap:anywhere;}
.compare,.cases {flex:1; min-height:185px; overflow:auto;}
table {width:100%; border-collapse:collapse; white-space:nowrap;}
th,td {padding:8px 10px; text-align:right;}
th:first-child {text-align:left;}
th {font-weight:500;}
thead {color:var(--muted); background:#20262d; position:sticky; top:0;}
tbody tr {border-top:1px solid var(--line);}
.replay {padding:10px 12px; border-top:1px solid var(--line);}
.cases {display:grid; grid-template-columns:minmax(184px,33%) minmax(320px,1fr);}
.cases>section,.rows {overflow:auto;}
.rows {border-right:1px solid var(--line);}
.rows button {width:100%; display:grid; justify-content:stretch; gap:4px; text-align:left; padding:10px 12px; border-radius:0; border-bottom:1px solid var(--line); background:transparent;}
.rows span {white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--muted);}
.cases>section {padding:8px 14px;}
.cases p {line-height:1.5; margin:5px 0; overflow-wrap:anywhere;}
.conditions {display:flex; gap:0 18px; flex-wrap:wrap; color:#b5d6ff;}
.cases td,.cases th {padding:5px 8px;}
.sample-body {display:flex; flex-wrap:wrap; gap:12px; align-items:center;}
.sample-body>div {flex:1 1 290px; min-width:0;}
.sample-body i {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px;}
.sample-body figure {width:clamp(122px,10vw,190px); margin:0 auto; align-self:start;}
.sample-body figcaption {display:flex; justify-content:space-between; color:#bbcbdd; margin:3px 0; font-size:12px;}
.sample-body svg {display:block; width:100%; background:#10161d; border-radius:6px;}
.stress-tools {font-size:13px;}
.stress-tools section {gap:9px;}
.fields {display:grid; grid-template-columns:1fr 1.35fr; gap:10px;}
@media(max-height:820px){
  .stress {gap:7px; min-height:360px;}
  .overview {padding:9px 12px;}
  progress {margin:7px 0 9px;}
  th,td {padding:6px 8px;}
  .cases td,.cases th {padding:3px 6px;}
  .cases p {margin:3px 0;}
  .stress-tools section {padding:10px 0; gap:7px;}
}
@media(max-width:1150px){
  .metrics {grid-auto-flow:row; grid-template-columns:repeat(4,1fr); gap:8px;}
  .stress {min-height:480px;}
}
</style>
