<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import { Download, MapPin, Square } from 'lucide-vue-next'
import { colorSort, type Combination, type OpenConfig, type Reach } from '../services/colorSort'
import TableBoard from './TableBoard.vue'

const props=defineProps<{ draft: OpenConfig; saved?:OpenConfig }>()
const savedSource=ref(false)
const config=computed(()=>savedSource.value&&props.saved ? props.saved : props.draft)
const fixed=computed(()=>!!config.value.table.fixed_drop)
const slots=computed(()=>config.value.table.destinations??[])
const gridLabel=computed(()=>slots.value.length
  ? '9 个取料点 × '+slots.value.length+' 个落点 · '+9*slots.value.length+' 组'
  : fixed.value?'九个取料点到 B 点 · 9 组':'九取九放 · 81 组')
function placeLabel(p:number[]){
  const slot=slots.value.find(d=>d.xy[0]===p[0]&&d.xy[1]===p[1])
  return slot ? slot.id+' 号' : fixed.value?'B 点':'落盘'
}
const step=ref(0)
const result=shallowRef<Reach>()
const error=ref('')
const pending=ref(false)
const running=computed(()=>result.value?.phase==='running')
const busy=computed(()=>pending.value||running.value)
const chosen=ref<number[]>()
const target=shallowRef<Combination>()
const pairs=computed(()=>result.value?.results ?? [])
const picks=computed(()=>[...new Map(pairs.value.map(row=>[row.pick.join(','),row.pick])).values()])
const activePick=computed(()=>chosen.value??picks.value[0])
const placements=computed(()=>pairs.value.filter(row=>row.pick.join(',')===activePick.value?.join(',')))
const activePlace=computed(()=>placements.value.find(p=>p.place.join(',')===target.value?.place.join(','))??placements.value[0])
const passing=computed(()=>pairs.value.filter(c=>c.ok).length)
const xy=(p:number[])=>p.map(x=>x.toFixed(1)).join(' / ')
function selectPick(p:number[]) {
  chosen.value=p
  target.value=undefined
}
function download(){
  if(result.value?.phase!=='completed')return
  const report={generated:new Date().toISOString(),simulate:!savedSource.value,config:config.value,step_mm:step.value,...result.value}
  const link=document.createElement('a')
  link.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}))
  link.download='nexarm-table-'+(savedSource.value?'saved':'draft')+'-reach.json'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}

let timer:number|undefined, revision=0, disposed=false
async function query(action:'build'|'refresh'|'cancel'){
  if(action==='build' && busy.value) return
  const id=++revision
  const job=result.value?.id
  if(action!=='build' && !job) return
  clearTimeout(timer)
  pending.value=action!=='refresh'
  error.value=''
  if(action==='build') {
    chosen.value=undefined
    target.value=undefined
    result.value=undefined
  }
  try {
    const report=action==='build'?await colorSort.reach(config.value,step.value,!savedSource.value):
      action==='cancel'?await colorSort.reachCancel(job!):await colorSort.reachStatus(job!)
    if(disposed || id!==revision){
      if(action==='build' && report.phase==='running') void colorSort.reachCancel(report.id).catch(()=>{})
      return
    }
    result.value=report
    if(running.value) timer=window.setTimeout(()=>query('refresh'),700)
  } catch(e) {
    if(id===revision) error.value=(e as Error).message
  } finally {
    if(id===revision) pending.value=false
  }
}
function clearJob(){
  revision++
  clearTimeout(timer)
  if(running.value) void colorSort.reachCancel(result.value!.id).catch(()=>{})
  result.value=undefined
  chosen.value=undefined
  target.value=undefined
  pending.value=false
  error.value=''
}
watch([step,savedSource],clearJob)
watch(()=>JSON.stringify(props.saved),()=>{
  if(savedSource.value){
    clearJob()
    savedSource.value=false
    error.value='保存的标定已更新，请重新选择参数。'
  }
})
onBeforeUnmount(()=>{disposed=true;clearJob()})
</script>

<template>
  <div class="reach" data-testid="table-map">
    <section class="chart">
      <h3>取放组合预检 <small>机械臂坐标 · mm</small></h3>
      <TableBoard :table="config.table" :picks="picks" :selected="activePick" :placements="placements" :current="activePlace"
                  @pick="selectPick" @place="target=$event"/>
      <div class="legend"><i/> 取料点 <i/> 可达 <i/> 拒绝 <span>未出点的区域尚未验证</span></div>
    </section>
    <section class="info">
      <h3>试算结果 <small>{{ result ? pairs.length + ' / ' + result.total : '待生成' }}</small></h3>
      <div v-if="result" class="counts">
        <span>通过 <b class="ok">{{ passing }}</b></span><span>拒绝 <b class="err">{{ pairs.length-passing }}</b></span>
      </div>
      <p v-if="error" class="warn" role="alert">{{ error }}</p>
      <p v-if="result" role="status">{{ result.message }}</p>
      <p v-if="!pairs.length" class="meta">{{ slots.length?'逐个检查取料点到各编号落点的路径。':fixed?'逐个检查取料点到指定 B 点的路径。':'选择取料点后，落盘区会显示对应的可用盘位。' }}单点可达不代表搬运途中无干涉。</p>
      <template v-if="activePick">
        <label>取料 X / Y
          <select :value="activePick.join(',')" @change="selectPick(picks[($event.target as HTMLSelectElement).selectedIndex])">
            <option v-for="p in picks" :key="p.join(',')" :value="p.join(',')">{{ xy(p) }}</option>
          </select>
        </label>
        <p v-if="activePlace" data-testid="table-combination">
          <b>{{ placeLabel(activePlace.place) }} {{ xy(activePlace.place) }}</b><br>
          <span :class="activePlace.ok?'ok':'warn'">{{ activePlace.ok?'路径通过':activePlace.reason || '无法到达' }}</span>
          <span v-if="activePlace.min_mm != null"> · 净距下界 {{ activePlace.min_mm.toFixed(2) }} mm</span>
        </p>
        <div class="list">
          <button v-for="row in placements" :key="row.place.join(',')" :class="{active:row===activePlace}" @click="target=row">
            {{ slots.length?placeLabel(row.place):'' }} {{ xy(row.place) }}<span :class="row.ok?'ok':'err'">{{ row.ok?'通过':'拒绝' }}</span>
          </button>
        </div>
      </template>
    </section>
    <Teleport defer to="#sorting-tools">
      <div class="tool-forms">
        <section>
          <h3>MuJoCo 可达图 <small>离线</small></h3>
          <label>参数来源
            <select v-model="savedSource" :disabled="busy" aria-label="参数来源">
              <option :value="false">当前草稿 · 模拟零位和限位</option>
              <option :value="true" :disabled="!saved">已保存标定 · 实机零位和限位</option>
            </select>
          </label>
          <label>取样间距
            <select v-model.number="step" :disabled="busy">
              <option :value="0">{{ gridLabel }}</option>
              <option v-for="s in [50,40,30,20,10,5]" :key="s" :value="s">{{ s }} mm</option>
            </select>
          </label>
          <button v-if="running" class="btn-industrial" :disabled="pending" data-testid="reach-stop" @click="query('cancel')"><Square/>停止试算</button>
          <button v-else class="btn-industrial primary" :disabled="busy" data-testid="reach-build" @click="query('build')">
            <MapPin/>{{ pending?'准备中…':'生成取放组合' }}
          </button>
          <button v-if="running && error" class="btn-industrial" @click="query('refresh')">重试查询</button>
          <button v-if="result?.phase==='completed'" class="btn-industrial" @click="download"><Download/>导出组合与参数</button>
          <p class="meta">按所选标定的起姿、板面范围试算，纠偏预留 {{ config.table.reserve_mm }} mm。离开页面会取消未完成的计算。</p>
          <p class="warn">仅供试摆参考。实机执行仍需用当次回读和识别结果重新预检。</p>
        </section>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.reach { flex:1; min-height:355px; display:grid; grid-template-columns:minmax(0,1.7fr) minmax(295px,1fr); gap:12px; }
.reach section { background:var(--panel); border-radius:9px; padding:14px; min-height:0; display:flex; flex-direction:column; gap:12px; font-size:13px; overflow:auto; }
.chart svg { flex:1; min-height:226px; }
.info p { line-height:1.6; }
.info label,.reach h3,.list button,.counts { display:flex; align-items:center; justify-content:space-between; gap:7px; }
.info select { padding:6px; }
.reach h3 { font-weight:600; font-size:14px; }
.counts b { font:18px var(--mono); }
.legend { display:flex; align-items:center; flex-wrap:wrap; gap:7px; color:var(--muted); }
.legend span { margin-left:auto; font-size:12px; }
.legend i { width:9px; height:9px; border-radius:50%; background:#71b9fa; }
.legend i:nth-of-type(2) { background:#47d294; }
.legend i:last-of-type { background:#ff7676; }
.list { overflow-y:auto; min-height:86px; }
.list button { width:100%; font-family:var(--mono); }
@media(max-width:1060px){ .reach { display:flex; flex-flow:column; min-height:730px; } }
</style>
