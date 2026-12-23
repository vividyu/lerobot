<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { Camera, Download, Plus, Save, Trash2, Upload } from 'lucide-vue-next'
import { colorSort, contexts, colors, type Color, type Context, type TableCheck, type OpenConfig } from '../services/colorSort'
import TableBoard from './TableBoard.vue'
import BoardMarks from './BoardMarks.vue'
import TableReadings from './TableReadings.vue'

const config=defineModel<OpenConfig>({required:true})
const props=defineProps<{ disabled:boolean }>()
const emit=defineEmits<{save:[cfg:OpenConfig]; reset:[]; checking:[boolean]}>()
const pages=['底板与区域','标记与相机','照明校色','抓取参数','带载放置','完整草稿']
const step=ref(0)
const table=computed(()=>config.value.table)
const context=ref<Context>('front_pick')
const profile=computed(()=>table.value.profiles[context.value])
const camera=computed(()=>context.value.startsWith('front')?'front' as const:'wrist' as const)
const controls=computed(()=>table.value.camera_controls[camera.value])
const hardwareFields={exposure:'曝光',white_balance:'白平衡',gain:'增益',focus:'焦距'}
const optics=computed(()=>step.value===3?config.value.wrist:table.value.release[pose.value])
const pose=ref<'hover'|'lower'>('hover')
const simulation=ref(true)
const raw=ref(false)
const confirmed=ref(false)
const report=shallowRef<TableCheck>()
const pending=ref(false)
const locked=computed(()=>pending.value||props.disabled)
const file=ref<HTMLInputElement>()
const json=ref('')
const problem=ref('')
const message=ref('')
const fields={
  marker_size_mm:'标记黑框边长',board_tol_mm:'复核误差上限',drift_tol_mm:'漂移上限',
  stone_radius_mm:'原石半径',stone_height_mm:'原石高度',tray_radius_mm:'盘外半径',
  inner_radius_mm:'有效内半径',rim_height_mm:'盘沿高度',uncertainty_mm:'剩余误差上界',reserve_mm:'地图纠偏预留',
}
const boardKeys=['board_bounds','pick_bounds','place_bounds'] as const
const cameraKeys=['fx','fy','cx','cy'] as const
const tagKeys=['marker_size_mm','board_tol_mm','drift_tol_mm'] as const
const sizeKeys=['stone_radius_mm','stone_height_mm','tray_radius_mm','inner_radius_mm','rim_height_mm','uncertainty_mm','reserve_mm'] as const
const heights={pick_z:'抓取 Z',hover_mm:'预抓抬高',transit_z:'搬运 Z',place_z:'松爪 Z',roll_tick:'J5 旋转',open_tick:'J6 张开',close_tick:'J6 夹取'}
const correction={yaw_deg:'参考 J1 °',max_step_mm:'单步上限 mm',max_total_mm:'累计上限 mm',max_steps:'最多次数',tolerance_mm:'对准阈值 mm'}
const thresholds={target_gray:'目标灰度',max_clip_pct:'过曝上限 %',min_sharpness:'最低清晰度',max_cast_pct:'偏色上限 %'}
function resetReport(){ report.value=undefined; raw.value=false; confirmed.value=false; problem.value=message.value='' }
watch([step,context,pose,simulation],resetReport)
watch(config,resetReport,{deep:true})
function go(i:number) {
  step.value=i
  if(i===5) json.value=JSON.stringify(config.value,null,2)
}
function updateSetting(key:keyof typeof hardwareFields,event:Event){
  const field=event.target as HTMLInputElement
  if(field.value==='') delete controls.value[key]
  else controls.value[key]=field.valueAsNumber
}
function toggleSample(key:Color){
  const samples=profile.value.color_samples??={}
  if(samples[key]) delete samples[key]
  else samples[key]=[20+Object.keys(colors).indexOf(key)*24,60,12,12]
}
const samples=computed(()=>Object.entries(profile.value.color_samples??{}) as [Color,number[]][])
async function inspect(){
  if(locked.value) return
  resetReport()
  pending.value=true
  emit('checking',true)
  try {
    report.value=step.value===2 ? await colorSort.light(config.value,simulation.value,context.value)
                                : await colorSort.board(config.value,simulation.value)
  } catch(e){ problem.value=(e as Error).message }
  finally { pending.value=false; emit('checking',false) }
}

function download(){
  const item=document.createElement('a')
  item.href=URL.createObjectURL(new Blob([JSON.stringify(config.value,null,2)],{type:'application/json'}))
  item.download='nexarm-open-table-draft.json'
  item.click()
  setTimeout(()=>URL.revokeObjectURL(item.href),1000)
}
function checkShape(next:OpenConfig) {
  const t=next?.table
  const numeric=(row:unknown[],n:number)=>Array.isArray(row)&&row.length===n&&row.every(Number.isFinite)
  const plane=(p:OpenConfig['table']['release']['hover'])=>p && numeric(p.center,2) &&
    Array.isArray(p.matrix)&&p.matrix.length===2&&p.matrix.every(r=>numeric(r,2))
  if(!t || !boardKeys.every(k=>numeric(t[k],4)) || !Array.isArray(t.marker_xy) ||
    t.marker_xy.length!==9 || !t.marker_xy.every(p=>numeric(p,2)) || !numeric(t.start_ticks,6) ||
    !Array.isArray(t.obstacles)||!t.obstacles.every(p=>numeric(p,6))|| !numeric(t.camera?.dist,5) ||
    (t.marker_corners!=null&&(!Array.isArray(t.marker_corners)||t.marker_corners.length!==9||
      !t.marker_corners.every(row=>Array.isArray(row)&&row.length===4&&row.every(p=>numeric(p,3)))))||
    !t.camera_controls?.front || !t.camera_controls?.wrist || !numeric(next.wrist?.hold_box,4) ||
    ![next.wrist,t.release?.hover,t.release?.lower].every(plane) ||
    !Object.keys(contexts).every(k=>{
      const p=t.profiles?.[k as Context]
      return p && numeric(p.gray_roi,4)&&numeric(p.gain_bgr,3)&&
        Object.entries(p.color_samples??{}).every(([name,roi])=>Object.hasOwn(colors,name)&&numeric(roi,4))
    }))
    throw new Error('草稿缺少开放桌面、相机或带载标定参数。')
}
function applyDraft(text:string){
  if(locked.value) return
  try {
    const next=JSON.parse(text) as OpenConfig
    checkShape(next)
    next.table.surveyed=false
    config.value=next
    go(0)
    confirmed.value=false
    setTimeout(()=>message.value='已更新草稿。请核对实测数据，保存后才生效。',0)
  } catch(e){ problem.value=e instanceof SyntaxError?'JSON 格式错误，请检查内容。':(e as Error).message }
}
async function upload(){
  const f=file.value?.files?.[0]
  if(!file.value||!f||locked.value)return
  file.value.value=''
  if(f.size>131072){problem.value='请选择 128 KB 以内的 JSON 文件。';return}
  applyDraft(await f.text())
}
function save(){
  if(!confirmed.value||simulation.value||locked.value||step.value===5)return
  try {
    checkShape(config.value)
    const next=JSON.parse(JSON.stringify(config.value)) as OpenConfig
    next.table.surveyed=true
    emit('save',next)
  } catch(e){ problem.value=(e as Error).message }
}
</script>

<template>
  <div class="desk-cal" data-testid="table-calibration">
    <div class="tabs">
      <button v-for="(title,i) in pages" :key="title" :class="{active:i===step}" :disabled="locked" @click="go(i)">{{ title }}</button>
    </div>
    <p class="warn" v-if="problem" role="alert">{{ problem }}</p>
    <p v-if="message" class="ok">{{ message }}</p>
    <div class="cols">
      <section class="sample">
        <div class="spread"><h3>{{ report ? (simulation?'合成样本':'实拍复核') : '底板俯视图' }}</h3>
          <button v-if="report?.raw_image" @click="raw=!raw">{{ raw?'查看校正图':'查看原图' }}</button>
          <small v-else>{{ table.surveyed?'已测量':'未保存的草稿' }}</small>
        </div>
        <div class="picture">
          <svg v-if="report?.image" viewBox="0 0 640 480" role="img" :aria-label="raw?'原图':'校正图'">
            <image :href="raw && report.raw_image || report.image" width="640" height="480"/>
            <BoardMarks v-if="!raw && report.board" :table="table" :board="report.board"/>
            <g v-if="step===2" fill="none" stroke-width="2">
              <rect :x="profile.gray_roi[0]" :y="profile.gray_roi[1]" :width="profile.gray_roi[2]" :height="profile.gray_roi[3]" stroke="#f3f4f8"/>
              <rect v-for="[name,roi] in samples" :key="name" :x="roi[0]" :y="roi[1]" :width="roi[2]" :height="roi[3]" :stroke="colors[name].swatch"/>
            </g>
          </svg>
          <TableBoard v-else :table="table" />
        </div>
        <p v-if="!report" class="meta">01–06 参与定位，07–09 独立复核。红色框为障碍物投影，坐标原点在底座右缘中点。</p>
        <TableReadings v-if="report" :report="report" />
      </section>
      <fieldset :disabled="locked">
        <template v-if="step===0">
          <h3>底板与中心候选范围 · mm</h3>
          <div class="row head"><span>区域</span><span>X 最小</span><span>Y 最小</span><span>X 最大</span><span>Y 最大</span></div>
          <div v-for="(key,i) in boardKeys" :key="key" class="row">
            <span>{{ ['底板','取料','落盘'][i] }}</span>
            <input v-for="(_,j) in table[key]" :key="j" type="number" step="any" :aria-label="['底板','取料','落盘'][i]+['X 最小','Y 最小','X 最大','Y 最大'][j]" v-model.number="table[key][j]">
          </div>
          <h3>物料与带载余量 · mm</h3>
          <div class="fields"><label v-for="key in sizeKeys" :key="key">{{ fields[key] }}
            <input type="number" step="any" v-model.number="table[key]">
          </label></div>
          <div class="spread"><h3>固定障碍物 · mm</h3>
            <button :disabled="table.obstacles.length>=48" @click="table.obstacles.push([0,0,0,0,0,0])"><Plus/>增加</button>
          </div>
          <p>按 X / Y / Z 顺序填每个支架、灯架的最小和最大坐标。</p>
          <div v-for="(obs,i) in table.obstacles" :key="i" class="row obstacle">
            <input v-for="(_,j) in obs" :key="j" type="number" step="any" :aria-label="'障碍物'+(i+1)+'坐标'+(j+1)" v-model.number="obs[j]">
            <button @click="table.obstacles.splice(i,1)" aria-label="删除障碍物"><Trash2/></button>
          </div>
          <h3>地图起姿 · J1 至 J6（ticks）</h3>
          <div class="fields"><input v-for="(_,j) in table.start_ticks" :key="j" type="number" :aria-label="'起姿 J'+(j+1)" v-model.number="table.start_ticks[j]"></div>
        </template>
        <template v-if="step===1">
          <h3>全景相机内参 · 640 × 480</h3>
          <div class="fields four">
            <label v-for="k in cameraKeys" :key="k">{{ k }} <input type="number" step="any" v-model.number="table.camera[k]"></label>
          </div>
          <div class="fields five">
            <label v-for="(k,i) in ['k1','k2','p1','p2','k3']" :key="k">{{ k }}<input type="number" step="any" v-model.number="table.camera.dist[i]"></label>
          </div>
          <h3>ArUco · DICT_4X4_50 · mm</h3>
          <p>高级标定可在 JSON 填写 table.marker_corners，按左上、右上、右下、左下录入四角 XYZ，Z 为 0。填写后优先使用四角。</p>
          <p v-if="table.marker_corners" class="warn">已启用实测四角。需修改位置时请编辑完整草稿。</p>
          <div class="fields"><label v-for="k in tagKeys" :key="k">{{ fields[k] }}<input v-model.number="table[k]" type="number" step="any"></label></div>
          <div v-for="(m,i) in table.marker_xy" :key="i" class="marker">
            <span>{{ i+1 }} 号 · {{ i<6?'定位':'复核' }}</span>
            <label v-for="(k,j) in ['中心 X','中心 Y']" :key="k">{{ k }}<input type="number" step="any" v-model.number="m[j]" :disabled="!!table.marker_corners"></label>
          </div>
        </template>
        <template v-if="step===2">
          <div class="spread">
            <h3>双摄独立校色</h3>
            <select aria-label="照明工位" v-model="context"><option v-for="(label,key) in contexts" :key="key" :value="key">{{ label }}</option></select>
          </div>
          <p>同一灰卡分别在四个工位取样。灰块范围按 640 × 480 原始画面像素填写。</p>
          <div class="fields four"><label v-for="(k,i) in ['左 U','顶 V','宽度','高度']" :key="k">{{ k }}
            <input v-model.number="profile.gray_roi[i]" type="number">
          </label></div>
          <div class="fields"><label v-for="(k,i) in ['蓝增益','绿增益','红增益']" :key="k">{{ k }}
            <input v-model.number="profile.gain_bgr[i]" type="number" step=".01">
          </label></div>
          <div class="fields four">
            <label v-for="(label,key) in thresholds" :key="key">{{ label }}<input type="number" step="any" v-model.number="profile[key]"></label>
          </div>
          <h3>{{ camera==='front'?'全景':'夹爪' }}摄像头设置</h3>
          <p>留空按软件复核。填入设备支持的值后，实拍时将尝试设置并回读，两个工位共用同一相机设置。</p>
          <div class="fields four">
            <label v-for="(label,key) in hardwareFields" :key="key">{{ label }}
              <input type="number" step="any" :value="controls[key]" placeholder="自动" @input="updateSetting(key,$event)">
            </label>
          </div>
          <h3>色卡采样 · 可选</h3>
          <p>选择色块，填写原图采样框。完成照明检查后移走色卡，灰块保留在画面内。</p>
          <div class="tabs">
            <button v-for="(color,key) in colors" :key="key" :aria-pressed="!!profile.color_samples?.[key]"
                    :class="{active:!!profile.color_samples?.[key]}" @click="toggleSample(key)">{{ color.name }}</button>
          </div>
          <div v-if="samples.length" class="row head"><span>色块</span><span>左 U</span><span>顶 V</span><span>宽度</span><span>高度</span></div>
          <div v-for="[name,roi] in samples" :key="name" class="row">
            <span :style="{color:colors[name].swatch}">{{ colors[name].name }}</span>
            <input v-for="(_,j) in roi" :key="j" type="number" :aria-label="colors[name].name+['左 U','顶 V','宽度','高度'][j]" v-model.number="roi[j]">
          </div>
        </template>
        <template v-if="step===3">
          <h3>抓放高度（mm）与舵机位置（ticks）</h3>
          <div class="fields"><label v-for="(label,key) in heights" :key="key">{{ label }}
            <input type="number" step="any" v-model.number="config[key]">
          </label></div>
          <h3>夹爪持料复核框 · px</h3>
          <div class="fields four"><label v-for="(k,i) in ['左 U','顶 V','宽度','高度']" :key="k">{{ k }}
            <input type="number" v-model.number="config.wrist.hold_box[i]">
          </label></div>
          <h3>预抓平面像素换算</h3>
          <label>参考 J1 ° <input type="number" step="any" v-model.number="config.wrist.yaw_deg"></label>
        </template>
        <template v-if="step===4">
          <h3>带载放置 · 两帧复核</h3>
          <p>夹爪相机须同时看到盘沿和手中原石。分别在搬运高度、松爪高度标定，偏差超过限值则停止。</p>
          <div class="fields"><label v-for="(label,key) in correction" :key="key">{{ label }}
            <input type="number" step="any" v-model.number="table.release[key]">
          </label></div>
          <div class="tabs">
            <button :class="{active:pose==='hover'}" @click="pose='hover'">搬运高度 {{ config.transit_z }} mm</button>
            <button :class="{active:pose==='lower'}" @click="pose='lower'">松爪高度 {{ config.place_z }} mm</button>
          </div>
        </template>
        <template v-if="step===3||step===4">
          <div class="fields two"><label v-for="(k,i) in ['参考中心 U','参考中心 V']" :key="k">{{ k }}
            <input type="number" step="any" v-model.number="optics.center[i]">
          </label></div>
          <p>像素偏移转为机器人坐标偏移 · mm/px</p>
          <div v-for="(row,i) in optics.matrix" :key="i" class="fields two">
            <label v-for="(_,j) in row" :key="j">Δ{{ i?'Y':'X' }} / Δ{{ j?'V':'U' }}
              <input type="number" step="any" v-model.number="row[j]">
            </label>
          </div>
        </template>
        <template v-if="step===4">
          <h3>复核视角</h3>
          <strong :class="{warn:!!table.release.external}">{{ table.release.external?'已指定全景见证标记':'夹爪相机' }}</strong>
          <p>如夹爪视野受阻，可在完整草稿配置 table.release.external，需另测工具和盘的独立标记。运行中不会自动切换。</p>
        </template>
        <template v-if="step===5">
          <div class="spread">
            <h3>编辑完整标定 · JSON</h3>
            <button @click="applyDraft(json)">应用到草稿</button>
          </div>
          <p>应用后回到首项。离开本页会丢弃未应用的文本。</p>
          <textarea v-model="json" aria-label="完整标定 JSON" spellcheck="false"></textarea>
        </template>
      </fieldset>
    </div>
    <Teleport defer to="#sorting-tools">
      <div class="tool-forms setup-tools">
        <section>
          <h3>标定检查</h3>
          <div class="tabs">
            <button :class="{active:simulation}" :disabled="locked" @click="simulation=true">模拟样本</button>
            <button :class="{active:!simulation}" :disabled="locked" @click="simulation=false">实拍核对</button>
          </div>
          <p v-if="simulation" class="meta">仅用合成图像，测试不会打开设备或改写实机标定。</p>
          <p v-else class="warn">实拍会使用所选相机和当前设置。请核对设备、灰卡和标记位置。</p>
          <button v-if="step<=2" class="btn-industrial primary" data-testid="table-check" :disabled="locked" @click="inspect">
            <Camera/>{{ pending?'检查中…':step===2?'检查'+contexts[context]+'照明':'复核全景底板' }}
          </button>
          <p v-else class="meta">底板、相机和照明检查在前三项。可达图和离线演练使用当前草稿。</p>
        </section>
        <section>
          <h3>本次草稿</h3>
          <div class="tabs">
            <input ref="file" type="file" accept=".json,application/json" hidden @change="upload">
            <button @click="file?.click()" :disabled="locked"><Upload/>导入</button>
            <button @click="download" :disabled="locked"><Download/>导出</button>
          </div>
          <button :disabled="locked" @click="emit('reset')">恢复示例参数</button>
        </section>
        <section v-if="!simulation">
          <h3>更新实机标定</h3>
          <label class="check"><input type="checkbox" :disabled="locked||step===5" v-model="confirmed">
            已实测底板、双摄、障碍物、物料尺寸和带载参数，确认覆盖原分拣标定</label>
          <button class="btn-industrial caution" data-testid="table-save" :disabled="locked||!confirmed||step===5" @click="save"><Save/>保存开放桌面标定</button>
        </section>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.desk-cal { display:flex; flex-direction:column; flex:1; min-height:340px; gap:10px; font-size:13px; }
.tabs { display:flex; gap:4px; flex-wrap:wrap; }
.tabs button { flex:1; white-space:nowrap; }
button { font-size:13px; background:var(--hover); }
button.active { color:#abd0ff; background:#1d375b; }
.cols { display:grid; grid-template-columns:minmax(0,1fr) minmax(382px,1.05fr); flex:1; gap:14px; min-height:0; }
.sample, fieldset { border-radius:8px; border:1px solid var(--line); background:var(--panel); min-width:0; overflow:auto; padding:12px; }
.sample { display:flex; flex-direction:column; gap:10px; }
.picture { flex:1; display:grid; place-items:center; position:relative; min-height:170px; }
.picture > * { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }
h3 { font-size:14px; font-weight:600; }
fieldset > h3:not(:first-child), fieldset > .spread:not(:first-child), fieldset > .tabs { margin-top:16px; }
.spread { display:flex; justify-content:space-between; align-items:center; gap:6px; }
.fields, .row, .marker { display:grid; gap:6px; align-items:end; margin-top:8px; grid-template-columns:repeat(3,minmax(0,1fr)); }
.four { grid-template-columns:repeat(4,minmax(0,1fr)); }
.two { grid-template-columns:repeat(2,minmax(0,1fr)); }
.five,.row { grid-template-columns:repeat(5,minmax(0,1fr)); }
.row,.marker { align-items:center; }
.head,.meta,fieldset p,label { color:var(--muted); }
fieldset p { margin-top:6px; }
p { line-height:1.5; }
.obstacle { grid-template-columns: repeat(6,minmax(0,1fr)) 32px; }
.marker label { display:flex; align-items:center; gap:4px; white-space:nowrap; }
.marker input { flex:1; }
input[type=number],textarea { width:100%; min-width:0; display:block; border:1px solid var(--line); background:#10141b; color:#e2efff; font:13px var(--mono); border-radius:5px; margin-top:3px; padding:6px; }
input[type=number] { appearance:textfield; }
input[type=number]::-webkit-inner-spin-button { appearance:none; }
textarea { height:calc(100% - 80px); min-height:160px; resize:vertical; tab-size:2; }
.check { display:flex; align-items:flex-start; gap:6px; cursor:pointer; }
.check input { margin-top:3px; }
.setup-tools section { font-size:13px; gap:9px; }
@media(max-width:1199px) {
  .cols { display:flex; flex-direction:column; }
  .sample,fieldset { flex:none; }
  .picture { min-height:260px; }
}
</style>
