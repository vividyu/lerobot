<script setup lang="ts">
import { computed, nextTick, ref, shallowRef, watch } from 'vue'
import { Camera, Download, Plus, Save, Trash2, Upload } from 'lucide-vue-next'
import { colorSort, contexts, colors, type Color, type Context, type TableCheck, type OpenConfig } from '../services/colorSort'
import TableBoard from './TableBoard.vue'
import BoardMarks from './BoardMarks.vue'
import TableReadings from './TableReadings.vue'
import BoardMeasure from './BoardMeasure.vue'
import GrayProjection from './GrayProjection.vue'
import { dimensions, fixedHeights, layoutProblem, onBoard, onRobot, resizeBoard, restoreSurvey } from '../utils/tableLayout'
import { MOUNT_HALF_X_MM, MOUNT_HALF_Y_MM, MOUNT_THICKNESS_MM } from '../types/studio'

const config=defineModel<OpenConfig>({required:true})
const props=defineProps<{ disabled:boolean; needsReview?:boolean }>()
const emit=defineEmits<{save:[cfg:OpenConfig]; layout:[corner:boolean,reset?:boolean]; task:[fixed:boolean]; checking:[boolean]}>()
const pages=['底板与区域','标记与相机','照明校色','抓取参数','带载放置','完整草稿']
const step=ref(0)
const table=computed(()=>config.value.table)
const drop=computed(()=>table.value.fixed_drop)
const allowUnfold=computed({
  get:()=>!!table.value.unfold,
  set:(enabled:boolean)=>{
    if(enabled && table.value.corner && drop.value){
      // Placeholders must never be persisted as surveyed clearances.
      table.value.unfold={left_mm:Number.NaN,height_mm:Number.NaN}
    }else delete table.value.unfold
  },
})
const unfoldFields=[
  ['left_mm','板左侧净空宽',50,500,'如 300'],
  ['height_mm','固定座顶面以上净空高',200,800,'如 500'],
] as const
function setClearance(key:'left_mm'|'height_mm',event:Event){
  if(table.value.unfold)table.value.unfold[key]=(event.target as HTMLInputElement).valueAsNumber
}
const dropPosition=computed(()=>drop.value?onBoard(table.value,drop.value.xy):[])
const placeName=computed(()=>drop.value?'落点':'盘心')
const fixedSizes=['stone_radius_mm','stone_height_mm','uncertainty_mm','reserve_mm'] as const
const context=ref<Context>('front_pick')
const profile=computed(()=>table.value.profiles[context.value])
const grayLabels=['向右','向下','宽度','深度']
const peer=computed(()=>context.value==='front_pick'?'front_place':'front_pick')
const grayDrafts=new WeakMap<object,number[]>()
const grayMode=computed({
  get:()=>!!profile.value.gray_board_mm,
  set:(enabled:boolean)=>{
    const p=profile.value
    if(!enabled){
      if(p.gray_board_mm)grayDrafts.set(p,p.gray_board_mm)
      delete p.gray_board_mm
    } else p.gray_board_mm=grayDrafts.get(p)??table.value.profiles[peer.value].gray_board_mm?.slice()
      ?? (table.value.corner?[489,282,72,72]:[132,144,20,20])
  },
})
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
const zoneKeys=['pick_bounds','place_bounds'] as const
const plateFields=[
  ['width','底板宽','board-width'],['depth','底板深','board-depth'],
  ['left','中心距左边','base-left'],['top','中心距上边','base-top'],
] as const
const shape=computed(()=>dimensions(table.value))
const incomplete=ref(false)
const geometryError=computed(()=>incomplete.value?'请填写数值，清空后离开此栏会恢复原值。':layoutProblem(table.value,config.value.pick_z))
function updateSurface(event:Event) {
  const surface=(event.target as HTMLInputElement).valueAsNumber
  if(!table.value.corner)return
  table.value.corner.surface_z_mm=surface
  if(drop.value&&Number.isFinite(surface))fixedHeights(config.value)
}
function zoneLimits(bounds:number[]){
  return [...onBoard(table.value,[bounds[0],bounds[3]]),...onBoard(table.value,[bounds[2],bounds[1]])]
}
function editPoint(row:number[],axis:number,value:number,zone=false){
  const k=axis%2
  const index=zone?[0,3,2,1][axis]:k
  row[index]=onRobot(table.value,value,value)[k]
}
const cameraKeys=['fx','fy','cx','cy'] as const
const tagKeys=['marker_size_mm','board_tol_mm','drift_tol_mm'] as const
const sizeKeys=['stone_radius_mm','stone_height_mm','tray_radius_mm','inner_radius_mm','rim_height_mm','uncertainty_mm','reserve_mm'] as const
const heights={pick_z:'抓取 Z',hover_mm:'预抓抬高',transit_z:'搬运 Z',place_z:'松爪 Z',roll_tick:'J5 旋转',open_tick:'J6 张开',close_tick:'J6 夹取'}
const correction={yaw_deg:'参考 J1 °',max_step_mm:'单步上限 mm',max_total_mm:'累计上限 mm',max_steps:'最多次数',tolerance_mm:'对准阈值 mm'}
const thresholds={target_gray:'目标灰度',max_clip_pct:'过曝上限 %',min_sharpness:'最低清晰度',max_cast_pct:'偏色上限 %'}
function resetReport(){ report.value=undefined; raw.value=false; confirmed.value=false; problem.value=message.value='' }
watch([step,context,pose,simulation],resetReport)
watch(config,resetReport,{deep:true})
watch(config,()=>{simulation.value=true;step.value=0;incomplete.value=false})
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

async function restoreMarks(){
  if(locked.value||!drop.value||!table.value.corner||table.value.marker_corners)return
  const current=table.value
  pending.value=true
  emit('checking',true)
  resetReport()
  try{
    const defaults=await colorSort.template(true,true)
    if(current!==table.value)return
    restoreSurvey(current,defaults.table)
    await nextTick()
    message.value='已载入实测九码和全局摄像头内参。请实拍复核后保存。'
  }catch(e){ problem.value=(e as Error).message }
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
    (t.fixed_drop!=null&&(!numeric(t.fixed_drop.xy,2)||next.open_tick!==1195||next.close_tick!==2833))||
    (t.marker_corners!=null&&(!Array.isArray(t.marker_corners)||t.marker_corners.length!==9||
      !t.marker_corners.every(row=>Array.isArray(row)&&row.length===4&&row.every(p=>numeric(p,3)))))||
    !t.camera_controls?.front || !t.camera_controls?.wrist || !numeric(next.wrist?.hold_box,4) ||
    ![next.wrist,t.release?.hover,t.release?.lower].every(plane) ||
    !Object.keys(contexts).every(k=>{
      const p=t.profiles?.[k as Context]
      return p && numeric(p.gray_roi,4)&&numeric(p.gain_bgr,3)&&
        (p.gray_board_mm==null||(k.startsWith('front')&&numeric(p.gray_board_mm,4)))&&
        Object.entries(p.color_samples??{}).every(([name,roi])=>Object.hasOwn(colors,name)&&numeric(roi,4))
    }))
    throw new Error('草稿缺少开放桌面、相机或带载标定参数。')
  if(t.corner!=null) {
    if(!numeric([t.corner.width_mm,t.corner.depth_mm,t.corner.surface_z_mm],3))
      throw new Error('请核对左上角缺口宽度、深度及板面高差。')
  }
  if(t.unfold!==undefined && (!t.unfold || !numeric([t.unfold.left_mm,t.unfold.height_mm],2)))
    throw new Error('请核对折叠展开的实测净空。')
  const invalid=layoutProblem(t,next.pick_z)
  if(invalid)throw new Error(invalid)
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
    <p v-if="geometryError" class="warn" role="alert" data-testid="table-geometry-error">{{ geometryError }}</p>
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
            <GrayProjection v-if="raw||step===2" :quality="report.quality"/>
            <g v-if="step===2" fill="none" stroke-width="2">
              <rect v-if="!grayMode" :x="profile.gray_roi[0]" :y="profile.gray_roi[1]" :width="profile.gray_roi[2]" :height="profile.gray_roi[3]" stroke="#f3f4f8"/>
              <rect v-for="[name,roi] in samples" :key="name" :x="roi[0]" :y="roi[1]" :width="roi[2]" :height="roi[3]" :stroke="colors[name].swatch"/>
            </g>
          </svg>
          <TableBoard v-else :table="table" :gray-context="step===2?context:undefined"
                      :edit-drop="step===0&&!locked" @drop="p=>{ if(drop&&!locked)drop.xy=p }" />
        </div>
        <p v-if="!report&&drop" class="meta">A 由全局摄像头识别。{{ step===0?'点击落点框设置 B，':'' }}青色十字为 B 点，周围虚线圈内留空。01–06 用于定位，07–09 独立复核。</p>
        <p v-else-if="!report&&table.corner" class="meta">红框为玉石中心，紫框为盘心，虚线为完整搜索区。01–06 用于定位，07–09 独立复核。</p>
        <p v-else-if="!report" class="meta">01–06 参与定位，07–09 独立复核。红色框为障碍物投影，坐标原点在底座右缘中点。</p>
        <TableReadings v-if="report" :report="report" :fixed="!!drop" />
      </section>
      <fieldset :disabled="locked">
        <template v-if="step===0">
          <div class="tabs layout" aria-label="抓放方式">
            <button data-testid="mode-fixed" :aria-pressed="!!drop" :class="{active:!!drop}" @click="emit('task',true)">定点抓放 A → B</button>
            <button data-testid="mode-tray" :aria-pressed="!drop" :class="{active:!drop}" @click="emit('task',false)">同色盘分拣</button>
          </div>
          <div v-if="drop" class="destination">
            <h3>B 点 · 从板左上角量 mm</h3>
            <div class="fields two">
              <label v-for="(v,i) in dropPosition" :key="i">{{ i?'向下':'向右' }}
                <BoardMeasure :value="v" :aria-label="i?'B 点向下':'B 点向右'" :data-testid="i?'drop-down':'drop-right'"
                              @incomplete="incomplete=$event" @change-value="editPoint(drop!.xy,i,$event)"/>
              </label>
            </div>
            <p>机械臂 X / Y　{{ drop.xy.join(' / ') }} mm · 免灰卡 · 接触停爪</p>
            <p>只改当前草稿。先用离线演练验证，实机使用前须实测并保存。</p>
          </div>
          <div class="tabs layout" aria-label="底板形状">
            <button data-testid="layout-rect" :aria-pressed="!table.corner" :class="{active:!table.corner}" @click="emit('layout',false)">矩形整板</button>
            <button data-testid="layout-corner" :aria-pressed="!!table.corner" :class="{active:!!table.corner}" @click="emit('layout',true)">左上角 L 形缺口</button>
          </div>
          <template v-if="table.corner">
            <h3>底板与卡口 · mm</h3>
            <p>固定座 {{ 2*MOUNT_HALF_X_MM }} × {{ 2*MOUNT_HALF_Y_MM }} × {{ MOUNT_THICKNESS_MM }} mm，与机械臂底座同心。左边和上边齐平时，中心距左边 {{ MOUNT_HALF_X_MM }} mm、距上边 {{ MOUNT_HALF_Y_MM }} mm。</p>
            <div class="fields four">
              <label v-for="[k,title,id] in plateFields.slice(0,2)" :key="id">{{ title }}
                <BoardMeasure :data-testid="id" :value="shape[k]" @incomplete="incomplete=$event" @change-value="resizeBoard(table,k,$event)"/>
              </label>
              <label>缺口宽<input type="number" min="0" step="any" data-testid="notch-width" v-model.number="table.corner.width_mm"></label>
              <label>缺口深<input type="number" min="0" step="any" data-testid="notch-depth" v-model.number="table.corner.depth_mm"></label>
            </div>
            <div class="fields">
              <label v-for="[k,title,id] in plateFields.slice(2)" :key="id">{{ title }}
                <BoardMeasure :data-testid="id" :value="shape[k]" @incomplete="incomplete=$event" @change-value="resizeBoard(table,k,$event)"/>
              </label>
              <label>板面高差<input type="number" :min="-MOUNT_THICKNESS_MM" max="100" step="any" data-testid="surface-z" :value="table.corner.surface_z_mm" @input="updateSurface"></label>
            </div>
            <p>固定座顶面为 Z = 0。底板和固定座放在同一桌面时，板面高差填底板厚度减 {{ MOUNT_THICKNESS_MM }} mm。调整中心后请核对标记、取放区和障碍物。</p>
            <h3>中心范围 · 从板左上角向右、向下量 mm</h3>
            <div class="row head"><span>区域</span><span>左边</span><span>上边</span><span>右边</span><span>下边</span></div>
            <div v-for="(key,i) in zoneKeys" :key="key" class="row">
              <span>{{ i?placeName:'玉石' }}</span>
              <BoardMeasure v-for="(v,j) in zoneLimits(table[key])" :key="j"
                     :aria-label="(i?placeName:'玉石')+['左边','上边','右边','下边'][j]" :value="v"
                     @incomplete="incomplete=$event" @change-value="editPoint(table[key],j,$event,true)"/>
            </div>
          </template>
          <template v-else>
            <h3>底板与中心候选范围 · mm</h3>
            <div class="row head"><span>区域</span><span>X 最小</span><span>Y 最小</span><span>X 最大</span><span>Y 最大</span></div>
            <div v-for="(key,i) in boardKeys" :key="key" class="row">
              <span>{{ ['底板','取料',drop?'落点':'落盘'][i] }}</span>
              <input v-for="(_,j) in table[key]" :key="j" type="number" step="any" :aria-label="['底板','取料',drop?'落点':'落盘'][i]+['X 最小','Y 最小','X 最大','Y 最大'][j]" v-model.number="table[key][j]">
            </div>
          </template>
          <h3>物料与带载余量 · mm</h3>
          <div class="fields"><label v-for="key in drop?fixedSizes:sizeKeys" :key="key">{{ fields[key] }}
            <input type="number" step="any" v-model.number="table[key]">
          </label></div>
          <div class="spread"><h3>固定障碍物 · mm</h3>
            <button :disabled="table.obstacles.length>=48" @click="table.obstacles.push([0,0,0,0,0,0])"><Plus/>增加</button>
          </div>
          <p>按 X / Y / Z 顺序填夹具、支架等实体的最小和最大坐标。<template v-if="table.corner">此处用底座右缘中点为原点的机械臂坐标，向右、向后、向上为正。</template></p>
          <div v-for="(obs,i) in table.obstacles" :key="i" class="row obstacle">
            <input v-for="(_,j) in obs" :key="j" type="number" step="any" :aria-label="'障碍物'+(i+1)+'坐标'+(j+1)" v-model.number="obs[j]">
            <button @click="table.obstacles.splice(i,1)" aria-label="删除障碍物"><Trash2/></button>
          </div>
          <div v-if="drop&&table.corner" class="unfold">
            <label class="check">
              <input type="checkbox" v-model="allowUnfold" data-testid="allow-unfold">
              允许从折叠位展开
            </label>
            <p>仅在核实板外净空、已将托盒和支架等计入固定障碍物后启用。托盒仍在承重时请勿启用。</p>
            <template v-if="table.unfold">
              <div class="fields two">
                <label v-for="[key,label,min,max,hint] in unfoldFields" :key="key">{{ label }} · mm
                  <input type="number" step="any" :data-testid="'unfold-'+key" :min="min" :max="max"
                         :value="Number.isFinite(table.unfold[key])?table.unfold[key]:''" :placeholder="hint"
                         @input="setClearance(key,$event)">
                </label>
              </div>
              <p class="warn">请填写实测值，不可使用估算值。展开时保持当前夹爪开度，不自动卸力。</p>
            </template>
          </div>
          <h3>地图起姿 · J1 至 J6（ticks）</h3>
          <div class="fields"><input v-for="(_,j) in table.start_ticks" :key="j" type="number" :aria-label="'起姿 J'+(j+1)" v-model.number="table.start_ticks[j]"></div>
        </template>
        <template v-if="step===1">
          <template v-if="table.corner && drop && !table.marker_corners">
            <button data-testid="restore-survey" @click="restoreMarks">恢复实测九码和全局摄像头内参</button>
            <p>只更新草稿中的九码中心、黑框边长、手贴码选项和相机内参。保留 B 点、板型和障碍物。</p>
          </template>
          <h3>全景相机内参 · 640 × 480</h3>
          <div class="fields four">
            <label v-for="k in cameraKeys" :key="k">{{ k }} <input type="number" step="any" v-model.number="table.camera[k]"></label>
          </div>
          <div class="fields five">
            <label v-for="(k,i) in ['k1','k2','p1','p2','k3']" :key="k">{{ k }}<input type="number" step="any" v-model.number="table.camera.dist[i]"></label>
          </div>
          <h3>ArUco · DICT_4X4_50 · mm</h3>
          <label v-if="drop && !table.marker_corners">
            <input type="checkbox" v-model="table.trial_markers" data-testid="trial-markers">
            手贴码试验（允许单张旋转 ≤ 4°）
          </label>
          <p v-if="table.trial_markers" class="meta">按黑框中心和实际方向复核四角。保留中心误差、移位和碰撞检查。换用印刷底板后可关闭。</p>
          <p v-if="table.corner">中心从底板左上角向右、向下量，单位 mm。黑框和留白均须避开缺口与搜索区。</p>
          <p>高级标定可在 JSON 填写 table.marker_corners，按左上、右上、右下、左下录入机械臂坐标 XY，板面局部 Z 为 0。填写后优先使用四角。</p>
          <p v-if="table.marker_corners" class="warn">已启用实测四角。需修改位置时请编辑完整草稿。</p>
          <div class="fields"><label v-for="k in tagKeys" :key="k">{{ fields[k] }}<input v-model.number="table[k]" type="number" step="any"></label></div>
          <div v-for="(m,i) in table.marker_xy" :key="i" class="marker">
            <span>{{ i+1 }} 号 · {{ i<6?'定位':'复核' }}</span>
            <label v-for="(k,j) in table.corner?['向右','向下']:['中心 X','中心 Y']" :key="k">{{ k }}
              <BoardMeasure v-if="table.corner" :value="onBoard(table,m)[j]" :aria-label="(i+1)+' 号'+k" :disabled="!!table.marker_corners"
                            @incomplete="incomplete=$event" @change-value="editPoint(m,j,$event)"/>
              <input v-else type="number" step="any" v-model.number="m[j]" :disabled="!!table.marker_corners">
            </label>
          </div>
        </template>
        <template v-if="step===2">
          <div class="spread">
            <h3>双摄独立校色</h3>
            <select aria-label="照明工位" v-model="context"><option v-for="(label,key) in contexts" :key="key" :value="key">{{ drop&&key==='front_place'?'全景落点':label }}</option></select>
          </div>
          <p v-if="drop">免灰卡模式使用白板上的中性区域。请确认两个取样框都避开标记、玉石和夹爪，且没有反光。</p>
          <label v-else-if="camera==='front'" class="check gray-mode">
            <input type="checkbox" v-model="grayMode" data-testid="gray-mode">随底板定位灰块
          </label>
          <template v-if="profile.gray_board_mm">
            <p>从板左上角量到灰块左上角，填写整块尺寸（mm）。系统每帧重新定位，青框内是实际采样区。</p>
            <div class="fields four"><label v-for="(k,i) in grayLabels" :key="k">{{ k }}
              <input type="number" min="0" step="any" :aria-label="'灰块'+k" v-model.number="profile.gray_board_mm[i]">
            </label></div>
            <p>取料与放盘分别设置。灰块避开标记与取放区，四边须清晰，原图每边外留至少 3 像素背景。</p>
            <button class="copy-gray" :disabled="!!geometryError" @click="table.profiles[peer].gray_board_mm=profile.gray_board_mm.slice()">
              复制灰块位置和尺寸到{{ contexts[peer] }}
            </button>
          </template>
          <template v-else>
            <p>按 640 × 480 原图填写固定采样框（px）。<template v-if="camera==='front'">相机移动后需重新核对。</template></p>
            <div class="fields four"><label v-for="(k,i) in ['左 U','顶 V','宽度','高度']" :key="k">{{ k }}
              <input v-model.number="profile.gray_roi[i]" type="number">
            </label></div>
          </template>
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
          <p>选择色块，填写原图采样框。完成照明检查后移走色卡。{{ grayMode?'灰块保留在画面内。':'' }}</p>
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
          <p v-if="drop">按指垫中心定位，模型修正 12.5 mm。指尖最低点约在抓取 Z 上方 4 mm，请实测复核。J6 夹取值是全闭标定值。实机分步合拢，根据位置反馈判断接触并停止收紧。</p>
          <p v-if="table.corner">当前板面 Z 为 {{ table.corner.surface_z_mm }} mm。抓取、搬运和松爪 Z 均从底座安装面量，预抓抬高为相对距离。</p>
          <div class="fields"><label v-for="(label,key) in heights" :key="key">{{ label }}
            <input type="number" step="any" v-model.number="config[key]" :disabled="!!drop&&(key==='open_tick'||key==='close_tick')">
          </label></div>
          <h3>夹爪持料复核框 · px</h3>
          <div class="fields four"><label v-for="(k,i) in ['左 U','顶 V','宽度','高度']" :key="k">{{ k }}
            <input type="number" v-model.number="config.wrist.hold_box[i]">
          </label></div>
          <h3>预抓平面像素换算</h3>
          <label>参考 J1 ° <input type="number" step="any" v-model.number="config.wrist.yaw_deg"></label>
        </template>
        <template v-if="step===4&&drop">
          <h3>定点放置 · B 点</h3>
          <p>用底板定位码复核落点。请保持 B 点周围空白，松爪后夹爪会撤离，由双摄核对空爪与落点。</p>
          <p>在「底板与区域」调整 B 点，在「抓取参数」复核松爪高度和夹爪持料框。</p>
        </template>
        <template v-if="step===4&&!drop">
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
        <template v-if="step===3||(step===4&&!drop)">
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
        <template v-if="step===4&&!drop">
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
          <p v-if="props.needsReview" class="warn" data-testid="draft-review">
            已用实测九码和内参更新旧示例草稿。请在「标记与相机」核对参数，切换「实拍核对」复核底板，再确认并保存。
          </p>
          <div class="tabs">
            <button :class="{active:simulation}" :disabled="locked" @click="simulation=true">模拟样本</button>
            <button :class="{active:!simulation}" :disabled="locked" @click="simulation=false">实拍核对</button>
          </div>
          <p v-if="simulation" class="meta">仅用合成图像，测试不会打开设备或改写实机标定。</p>
          <p v-else class="warn">实拍会使用所选相机和当前设置。请核对设备、取样框和标记位置。</p>
          <button v-if="step<=2" class="btn-industrial primary" data-testid="table-check" :disabled="locked||!!geometryError" @click="inspect">
            <Camera/>{{ pending?'检查中…':step===2?'检查'+(drop&&context==='front_place'?'全景落点':contexts[context])+'照明':'复核全景底板' }}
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
          <button :disabled="locked" data-testid="reset-table" @click="emit('layout',!!table.corner,true)">{{drop&&table.corner?'重置整份定点草稿':'恢复示例参数'}}</button>
        </section>
        <section v-if="!simulation">
          <h3>更新实机标定</h3>
          <label class="check"><input type="checkbox" :disabled="locked||step===5" v-model="confirmed">
            已实测底板、双摄、障碍物、物料尺寸和{{ drop?'指垫中心、抓放高度及 B 点':'带载参数' }}，确认更新分拣标定</label>
          <button class="btn-industrial caution" data-testid="table-save" :disabled="locked||!confirmed||step===5||!!geometryError" @click="save"><Save/>保存开放桌面标定</button>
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
fieldset > .tabs.layout { margin-top:0; }
.layout button.active { box-shadow:inset 0 0 0 1px #6092cb; }
.destination { border:1px solid #325465; border-radius:6px; padding:10px; margin:10px 0; background:#142632; }
.tabs.layout + .tabs.layout { margin-top:10px; }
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
.gray-mode,.copy-gray { margin-top:10px; color:#a9ceff; }
.check input { margin-top:3px; }
.unfold { margin-top:16px; border-top:1px solid var(--line); padding-top:12px; }
.unfold label.check { color:var(--text); font-weight:600; }
.setup-tools section { font-size:13px; gap:9px; }
@media(max-width:1199px) {
  .cols { display:flex; flex-direction:column; }
  .sample,fieldset { flex:none; }
  .picture { min-height:260px; }
}
</style>
