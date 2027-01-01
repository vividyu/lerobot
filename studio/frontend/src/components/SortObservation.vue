<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Camera, Crosshair } from 'lucide-vue-next'
import { colorsFor, type FixedDestination, type SceneItem, type SortState } from '../services/colorSort'
import TableReadings from './TableReadings.vue'
import BoardMarks from './BoardMarks.vue'
import CameraStream from './CameraStream.vue'
import TableBoard from './TableBoard.vue'
import type { HardwareYamlConfig } from '../types/studio'
import GrayProjection from './GrayProjection.vue'
const props = defineProps<{ state?:SortState; stale?:boolean; activeTask?:boolean; locked?:boolean; openTable?:boolean; compact?:boolean; firstRun?:boolean; yaml?:HardwareYamlConfig }>()
const emit = defineEmits<{ setup:[] }>()
const livePreview=ref(false)
watch(()=>props.activeTask,busy=>{if(busy)livePreview.value=false})
const phase=computed(()=>props.state?.phase)
const sources=computed(()=>({
  取料前:props.state?.initial?.image,
  识别:props.state?.image,
  原图:props.state?.raw_image,
  分割:props.state?.mask_image,
}))
const layer=ref<keyof typeof sources.value>('识别')
const scene=computed(()=>layer.value==='取料前'?props.state?.initial?.scene:props.state?.scene)
const target=computed(()=>scene.value?.stone)
const tray=computed(()=>scene.value?.tray)
const dest=computed(()=>scene.value?.destination)
const fixed=computed(()=>!!props.state?.config?.table?.fixed_drop||!!dest.value)
const fixedPick=computed(()=>props.state?.fixed_pick?.enabled)
const idleHint=computed(()=>{
  const pick=props.state?.fixed_pick
  if(!pick?.enabled)return '已加载工位配置 · 落点随玉石颜色自动匹配。'
  if(pick.source==='preset')return '请将单块绿玉放到取料框右下方的预设点。'
  return pick.taught?'请将单块绿玉放到已保存的示教位置。':pick.reason
})
const points=computed(()=>[target.value??(fixed.value?props.state?.initial?.scene?.stone:null),dest.value??tray.value])
const alignment=computed(()=>props.state?.alignment)
const servo = computed(() => props.state?.wrist_servo)
const movements = computed(() => props.state?.motion_feedback?.filter(row => row.legs?.length) ?? [])
const path = computed(() => movements.value.length ? movements.value : props.state?.path_summary ?? [])
const legNames = { orient: '高位接近与摆正', level: '等高横移', vertical: '垂直升降', jaw: '原地开合', direct: '过渡' }
const pickStages = ['夹爪视觉纠偏', '下降至观察高度', '近距复核', '下降抓取', '合爪前预检']
function validAim(uv?: number[] | null): uv is [number, number] {
  return Array.isArray(uv) && uv.length === 2 && uv.every(Number.isFinite) &&
    uv[0] >= 0 && uv[0] < 640 && uv[1] >= 0 && uv[1] < 480
}
const contactAim = computed(() => {
  const state = props.state
  if (!state || state.simulated) return
  if (!livePreview.value) {
    if (props.stale || !state.wrist_image || !pickStages.includes(state.step)) return
    const sample = state.wrist_servo
    if (sample) {
      // Never position a snapshot using later telemetry or a previous stage's pose.
      if (sample.stage !== state.step || sample.target_z_mm != null || !validAim(sample.aim_uv)) return
      const z = sample.z_mm
      return { uv: sample.aim_uv, dynamic: true, z: z != null && Number.isFinite(z) ? z : undefined }
    }
  }
  // Live preview and legacy snapshots have only the contact-plane landmark.
  const uv = state.wrist_contact_uv ?? state.config?.wrist.contact_center
  if (validAim(uv)) return { uv, dynamic: false }
})
const xyz = (point: number[]) => point.map(v => v.toFixed(1)).join(' / ')
const servoLabels = {
  observing: '观察中', retry: '重新观察', correcting: '纠偏中', aligned: '已对准', blocked: '纠偏受阻',
}
const servoLabel = computed(() => {
  const sample = servo.value
  if (!sample) return ''
  if (sample.stage === '恢复预抓高度') {
    if (sample.state === 'correcting') return '抬升中'
    if (sample.state === 'aligned') return '已恢复'
    if (sample.state === 'blocked') return '抬升受阻'
  }
  return servoLabels[sample.state]
})
const compensation = computed(() => {
  const ticks = servo.value?.compensation_ticks
  if (ticks?.length !== 2 || !ticks.every(Number.isInteger)) return
  return ticks.map(v => v > 0 ? '+' + v : String(v)).join(' / ')
})
const contact=computed(()=>props.state?.contact)
const grasp=computed(()=>props.state?.grasp_plan)
const order = computed(() => props.state?.order_plan)
const currentOrder = computed(() => {
  const batch = props.state?.batch
  return (phase.value === 'planning' || phase.value === 'running')
    && (!batch || batch.current === order.value?.order[0])
})
const ranked = computed(() => currentOrder.value ? order.value?.steps?.[0] : undefined)
const neighborGap=computed(()=>grasp.value?.candidates.find(c=>c.roll_tick===grasp.value?.roll_tick)?.neighbor_mm)
const otherAngles=computed(()=>grasp.value?.candidates.filter(c=>c.roll_tick!==grasp.value?.roll_tick)??[])
const segmentation = computed(() => {
  const quality = props.state?.quality
  return quality && !('context' in quality) ? quality.segmentation : undefined
})
const verification=computed(()=>props.state?.verification)
const wristCheck=computed(()=>verification.value?.source==='wrist')
const interrupted=computed(()=>phase.value==='error'||phase.value==='stopped')
const verifyManually=computed(()=>verification.value &&
  interrupted.value &&
  (!verification.value.jaw_open||!verification.value.cleared||(verification.value.tray_frames??0)<2))
const external=computed(()=>!!props.state?.config?.table?.release.external)

watch([()=>props.state?.scan_id,phase],([id,current],[previous])=>{
  if(id!==previous||current==='planning')layer.value='识别'
})
const result=(n:number|null)=>n==null?'—':n.toFixed(2)+' mm'
const ignored = computed(() => scene.value?.lighting_artifacts ?? [])
const ignoredSummary = computed(() => {
  const glare = ignored.value.filter(item => item.kind === 'glare').length
  const shadow = ignored.value.length - glare
  return [glare && `反光 ${glare} 处`, shadow && `阴影 ${shadow} 处`].filter(Boolean).join(' · ')
})
function matched(item: SceneItem) {
  if (item.unverified) return false
  const match = item.kind === 'stone' ? target.value : tray.value
  return !!match && match.color === item.color && match.uv[0] === item.uv[0] && match.uv[1] === item.uv[1]
}
const colors = computed(() => colorsFor(props.state?.config?.table))
function name(item: SceneItem | FixedDestination) {
  if (item.kind === 'fixed') return '指定位置'
  if (item.color === 'obstacle') return '障碍物'
  if (item.color === 'unknown' || item.unverified) return '未确认物体'
  return colors.value[item.color].name + (item.kind === 'stone' ? '玉石' : '盘')
}
function stroke(item: SceneItem) {
  if (item.color === 'obstacle') return '#c79cff'
  if (item.color === 'unknown' || item.unverified) return '#ffb857'
  return colors.value[item.color].swatch
}
const xy = (value: number[]) => value.map(n => n.toFixed(1)).join(' / ')

</script>

<template>
      <div class="feeds" :class="{compact}">
        <section class="feed">
          <h3>{{ state?.simulated ? '全景模拟' : '全局摄像头' }}
            <button v-if="compact&&!activeTask" :aria-pressed="livePreview" @click="livePreview=!livePreview">{{livePreview?'退出双摄预览':'查看双摄'}}</button>
            <small v-if="!livePreview">{{ stale ? '上次快照' : state?.image ? '识别快照' : '未取景' }}</small>
            <template v-if="state?.image&&!compact">
              <button v-for="(src, key) in sources" v-show="src" :key="key" :class="{active: layer===key}" @click="layer=key">{{ key }}</button>
            </template>
          </h3>
          <div class="canvas">
            <CameraStream v-if="livePreview&&yaml&&!activeTask" camera="front" :yaml="yaml"
              :wide-left="state?.config?.table?.camera.wide_left === true" alt="无法读取全局摄像头"/>
            <svg v-else-if="state?.image" viewBox="0 0 640 480" role="img" aria-label="全局识别框">
              <image :href="sources[layer] || state.image" width="640" height="480" />
              <BoardMarks v-if="(layer==='识别'||layer==='取料前')&&state.board&&state.config?.table" :board="state.board" :slots="state.all_slots" :table="state.config.table"/>
              <GrayProjection v-if="layer==='原图'" :quality="state.quality"/>
              <g v-if="ignored.length && (layer==='识别'||layer==='取料前')" class="ignored">
                <rect v-for="(artifact,i) in ignored" :key="i" :x="artifact.box[0]" :y="artifact.box[1]"
                      :width="artifact.box[2]" :height="artifact.box[3]" data-testid="sort-lighting-artifact">
                  <title>已忽略{{ artifact.kind==='glare'?'反光':'阴影' }}</title>
                </rect>
              </g>
              <g v-for="(item, i) in layer === '原图' ? [] : scene?.items" :key="i" :class="{ chosen: matched(item) }"
                :style="{ '--target': stroke(item) }">
                <polygon v-if="item.outline_uv && item.outline_uv.length>=3" :points="item.outline_uv.join(' ')"
                         :data-testid="'sort-outline-'+item.color" />
                <rect v-else :x="item.box[0]" :y="item.box[1]" :width="item.box[2]" :height="item.box[3]" rx="4" />
                <text :x="Math.min(534, item.box[0]+1)" :y="item.box[1] > 22 ? item.box[1] - 6 : 18">
                  {{ matched(item) ? (fixed?'A · ':item.kind === 'stone' ? '取 · ' : '放 · ') : '' }}{{ name(item) }}
                </text>
                <path v-if="matched(item)" :transform="'translate('+item.uv.join(' ')+')'" d="M-8 0H8M0-8V8" />
              </g>
              <g v-if="dest&&layer!=='原图'&&!compact" data-testid="observed-b" class="reticle" :transform="'translate('+dest.uv.join(' ')+')'">
                <circle r="14" stroke="#68efff" stroke-width="2"/>
                <path d="M-9 0H9M0-9V9"/>
                <text x="18" y="6">B · 落点</text>
              </g>
              <g v-if="!verification&&layer==='识别'&&external&&alignment?.stone_uv&&alignment.tray_uv" class="reticle">
                <circle :cx="alignment.stone_uv[0]" :cy="alignment.stone_uv[1]" r="9" stroke="#ffb857"/>
                <circle :cx="alignment.tray_uv[0]" :cy="alignment.tray_uv[1]" r="18" stroke="#72f2ff"/>
              </g>
            </svg>
            <div v-else-if="compact&&state?.config?.table" class="empty">
              <TableBoard :table="state.config.table"/>
              <p>工位示意 · 选择「查看双摄」核对现场</p>
            </div>
            <div v-else class="empty">
              <Crosshair />
              <strong>{{ state?.simulated ? '演练无可用快照' : activeTask ? state?.message : state?.config ? '请选择颜色并识别目标' : openTable ? '开放桌面分拣' : '灯箱分拣' }}</strong>
              <p>{{ firstRun?'首次使用只需三步，保存后自动加载。':fixedPick?'全局摄像头识别玉石和定位码，夹爪摄像头显示抓取画面。':fixed?'全局摄像头识别玉石和定位码，夹爪摄像头复核落点。':openTable || state?.simulated ? '全局画面需同时看清原石、盘沿与固定标记。' : '全局画面需同时看清灯箱内的原石和桌面盘子。' }}</p>
              <button v-if="!state?.config&&!state?.simulated" :disabled="locked" @click="emit('setup')">
                {{ openTable ? '设置工位' : '标定灯箱' }}
              </button>
            </div>
          </div>
        </section>
        <div class="side">
          <section class="feed">
            <h3>{{ state?.simulated ? '腕部模拟' : '夹爪摄像头' }}
              <small v-if="contactAim?.dynamic">
                <span class="aim-key">＋ 本帧瞄准点</span>
                <template v-if="contactAim.z != null">Z {{ contactAim.z.toFixed(1) }} mm</template>
              </small>
              <small v-else>
                <span v-if="contactAim" class="aim-key">＋ 低位抓取参考</span>
                {{ livePreview?'实时预览':fixedPick?(state?.wrist_image?'最近一次拍摄':'等待画面'):state?.wrist_image ? '最近一次复核' : '等待复核' }}
              </small>
            </h3>
            <div class="canvas">
              <CameraStream v-if="livePreview&&yaml&&!activeTask" camera="wrist" :yaml="yaml" alt="无法读取夹爪摄像头"/>
              <svg v-else-if="state?.wrist_image" viewBox="0 0 640 480" role="img" :aria-label="fixedPick?'夹爪摄像头快照':'夹爪复核快照'">
                <image :key="state.wrist_image" :href="state.wrist_image" width="640" height="480" />
                <g v-if="!verification && alignment?.stone_uv && alignment?.tray_uv && !external" class="reticle">
                  <circle :cx="alignment.stone_uv[0]" :cy="alignment.stone_uv[1]" r="13" stroke="#ffb857" />
                  <circle :cx="alignment.tray_uv[0]" :cy="alignment.tray_uv[1]" r="25" stroke="#72f2ff"/>
                  <line :x1="alignment.stone_uv[0]" :x2="alignment.tray_uv[0]" :y1="alignment.stone_uv[1]" :y2="alignment.tray_uv[1]" stroke="white"/>
                </g>
              </svg>
              <div v-else class="empty"><Camera />接近玉石后更新画面</div>
              <svg v-if="contactAim" class="jaw-aim" viewBox="0 0 640 480"
                   :aria-label="contactAim.dynamic ? '本帧动态瞄准点' : '低位抓取参考点'" data-testid="contact-aim">
                <g :transform="`translate(${contactAim.uv[0]} ${contactAim.uv[1]})`">
                  <path d="M-34 0H-6 M6 0H34 M0 -26V-6 M0 6V26" />
                  <circle r="3" fill="#ff5252" />
                </g>
              </svg>
            </div>
          </section>
          <section class="readings">
            <div v-if="order?.order.length" data-testid="sort-order">
              <span>{{ currentOrder ? '建议顺序' : '上次排序' }}</span><b>{{order.order.join(' → ')}}</b>
              <p v-if="currentOrder" class="meta order-reason">{{order.reason}}</p>
              <p v-else-if="order.feasible_count!=null" class="meta order-reason">当时预计可抓 {{order.feasible_count}} / {{order.order.length}} 块</p>
            </div>
            <div v-if="ranked?.feasible && ranked.stone_xy">
              <span>建议石心 X / Y</span><b>{{xy(ranked.stone_xy)}} mm</b>
            </div>
            <div v-if="ranked?.feasible && ranked.gap_mm!=null">
              <span>预估平面净距</span><b>{{result(ranked.gap_mm)}}</b>
            </div>
            <template v-if="grasp">
              <h3 data-testid="grasp-plan">{{state?.simulated?'模拟选角':'抓取选角'}} · J5
                <small>{{grasp.roll_tick}} ticks</small>
              </h3>
              <div><span>相对原档</span><b>{{grasp.angle_deg>0?'+':''}}{{grasp.angle_deg.toFixed(1)}}°</b></div>
              <div v-if="grasp.point_count!=null"><span>候选抓点</span><b>{{grasp.point_count}} 个</b></div>
              <div v-if="grasp.offset_mm"><span>相对质心 X / Y</span><b>{{xy(grasp.offset_mm)}} mm</b></div>
              <div><span>预计夹取宽度</span><b>{{result(grasp.width_mm)}}</b></div>
              <div><span>预检路径最小净距</span><b>{{result(grasp.clearance_mm)}}</b></div>
              <div v-if="neighborGap!=null"><span>下爪时邻物净距</span><b>{{result(neighborGap)}}</b></div>
              <details v-if="otherAngles.length" class="alternatives" :open="state?.simulated" data-testid="grasp-options">
                <summary>未选档位 · {{otherAngles.length}}</summary>
                <p v-for="c in otherAngles" :key="c.roll_tick">
                  <b>{{c.roll_tick}} ticks</b> · {{c.reason||'未选用'}}
                  <span v-if="c.width_mm!=null"> · 宽 {{result(c.width_mm)}}</span>
                  <span v-if="c.clearance_mm!=null"> · 净距 {{result(c.clearance_mm)}}</span>
                  <span v-if="c.neighbor_mm!=null"> · 邻物 {{result(c.neighbor_mm)}}</span>
                </p>
              </details>
            </template>
            <h3 v-if="compact">{{activeTask?'当前任务':state?.review_reason?'请复核工位':state?.batch?'本轮结果':'标准工位'}}</h3>
            <div v-if="compact && segmentation" :title="segmentation.model_id" data-testid="sort-seg-summary">
              <span>{{ state?.seg_model_id && state.seg_model_id !== segmentation.model_id ? '上次快照 · ' : '' }}YOLO · {{ segmentation.stable_frames }} 帧稳定</span>
              <span v-if="segmentation.obstacles">{{ segmentation.obstacles }} 个障碍物轮廓</span>
              <span :class="{warn:segmentation.unknown>0}">{{ segmentation.unknown ? segmentation.unknown+' 个未确认轮廓' : segmentation.elapsed_ms+' ms' }}</span>
            </div>
            <div v-if="ignoredSummary" data-testid="sort-lighting-summary">
              <span>已忽略</span><span>{{ ignoredSummary }}</span>
            </div>
            <template v-if="compact">
            <div v-if="state?.batch">
              <span>动作完成</span><b>{{state.batch.items.filter(row=>row.state==='completed').length}} / {{state.batch.items.length}}</b>
            </div>
            <div v-if="activeTask&&state?.color"><span>{{colors[state.color].name}}</span><span>{{state.step||'规划中'}}</span></div>
            <div v-if="verification&&wristCheck">
              <span>夹爪摄像头</span><b>落点 {{ verification.tray_frames }}/2 帧</b>
            </div>
            <p v-if="scene?.occlusion_note" class="meta" data-testid="global-occlusion">{{ scene.occlusion_note }}</p>
            <p v-if="state?.review_reason" class="warn">请打开「设置向导」复核并保存工位。</p>
            <p v-else-if="fixedPick&&phase==='completed'" class="warn">请人工核对玉石是否落盘。</p>
            <p v-else-if="state?.batch&&!activeTask" class="meta">各颜色的结果见右侧清单。</p>
            <p v-else-if="!activeTask" class="meta">{{fixedPick?'核对摆石位置并预演轨迹，点击「开始抓放」后确认执行。':'核对勾选项后，点击「开始抓放」自动识别并规划。'}}</p>
            </template>
            <template v-else>
            <p v-if="fixedPick && verification?.delivery_status==='unverified'" class="warn">请人工核对玉石是否落盘。</p>
            <template v-else-if="verification">
              <h3 data-testid="release-check">{{ wristCheck?'夹爪摄像头复核':'松爪后复核' }}
                <small>{{ verification.cleared?'已移出':'尚未移出' }}{{ fixed?'落点':'盘面' }}</small>
              </h3>
              <div><span>张爪回读</span><b>{{ verification.jaw_open?'已张开':'未确认' }}</b></div>
              <p v-if="verification.delivery_status==='unverified'" class="warn">请人工核对玉石是否落盘。</p>
              <div v-else-if="verification.source!=='fast_direct'"><span>{{ fixed?'玉石在 B 点':'玉石在盘内' }}</span><b>{{ verification.tray_frames }} / 2 帧</b></div>
              <div v-if="fixed&&verification.landed_xy&&verification.landed_source!=='planned'"><span>{{ wristCheck?'夹爪估算落点':'实测落点' }} X / Y</span><b>{{ xy(verification.landed_xy) }} mm</b></div>
            </template>
            <template v-if="contact">
              <h3 data-testid="sort-contact">全行程合爪 <small>J6 · ticks</small></h3>
              <div><span>全闭目标</span><b>{{ contact.target }}</b></div>
              <div><span>合爪后实测</span><b>{{ contact.actual }}</b></div>
            </template>
            <div v-if="state?.simulation" data-testid="sim-outcome">
              <span>模拟释放偏差</span>
              <b>{{ result(state.simulation.release_error_mm) }}</b>
            </div>
            <div v-if="state?.simulation?.pick_error_mm!=null">
              <span>模拟抓点偏差</span><b>{{ result(state.simulation.pick_error_mm) }}</b>
            </div>
            <div v-if="state?.config?.adaptive_pick && state.simulation?.pick_eccentricity_mm!=null">
              <span>模拟距石心</span><b>{{ result(state.simulation.pick_eccentricity_mm) }}</b>
            </div>
            <template v-if="alignment&&!fixed">
              <h3>{{ verification?'松爪前对准':'放置对准' }} <small>{{ alignment.stage }}</small></h3>
              <div><span>落点到盘心</span><b>{{ result(alignment.error_mm) }}</b></div>
              <div v-if="alignment.margin_mm != null"><span>盘内余量</span><b>{{ result(alignment.margin_mm) }}</b></div>
              <div v-if="alignment.delta"><span>偏移 X / Y</span><b>{{ xy(alignment.delta) }} mm</b></div>
              <p v-if="!verification" class="meta">{{ external ? '全景标记对准 · ' : '' }}青圈为盘心，橙圈为预计落点</p>
            </template>
            <div v-for="(d,i) in state?.drop_corrections" :key="'d'+i">
              <span>带载第 {{ i+1 }} 次</span><b>{{ xy(d) }} mm</b>
            </div>
            <h3>识别结果 <small>机器人 X / Y · mm</small></h3>
            <div v-for="(p, i) in points" :key="i">
              <span>{{ fixed?(i?'B':'A'):(i ? '放' : '取') }} · {{ p ? name(p) : i ? (fixed?'指定位置':'盘子') : '玉石' }}</span>
              <b>{{ p ? xy(p.xy) : '—' }}</b>
            </div>
            <p v-if="scene?.occlusion_note" class="meta" data-testid="global-occlusion">{{ scene.occlusion_note }}</p>
            <h3>抓取纠偏 <small>ΔX / ΔY · mm</small></h3>
            </template>
            <section v-if="servo" class="wrist-servo" data-testid="sort-wrist-servo" role="status">
              <div>
                <strong>{{ servo.stage }}</strong>
                <span :class="{ ok: servo.state==='aligned', warn: servo.state==='retry', err: servo.state==='blocked' }">
                  {{ servoLabel }}
                </span>
              </div>
              <div v-if="servo.z_mm!=null || servo.target_z_mm!=null || servo.error_mm!=null || servo.attempt">
                <span v-if="servo.z_mm!=null">{{ servo.target_z_mm!=null ? '实测高度' : '高度' }} {{ servo.z_mm.toFixed(1) }} mm</span>
                <span v-if="servo.target_z_mm!=null">目标高度 {{ servo.target_z_mm.toFixed(1) }} mm</span>
                <span v-if="servo.error_mm!=null">偏差 {{ servo.error_mm.toFixed(1) }} mm</span>
                <span v-if="servo.attempt">第 {{ servo.attempt }} 次</span>
              </div>
              <div v-if="compensation">
                <span>J2 / J3 补偿</span><b>{{ compensation }} ticks</b>
              </div>
              <div v-if="servo.delta_mm?.length===2">
                <span>本次 ΔX / ΔY</span><b>{{ xy(servo.delta_mm) }} mm</b>
              </div>
              <p v-if="servo.message" class="muted">{{ servo.message }}</p>
            </section>
            <details v-if="path.length && !stale" class="alternatives sort-path" data-testid="sort-path">
              <summary>{{ movements.length ? '执行记录' : '分段预检' }} · {{ path.length }} 段</summary>
              <p>夹持中心 X / Y / Z · mm</p>
              <section v-for="(row, i) in path" :key="i">
                <strong>{{ i + 1 }} · {{ row.step }}</strong>
                <div v-for="(leg, j) in row.legs" :key="j">
                  <span>{{ legNames[leg.kind] }} · {{ leg.end - leg.start }} 帧</span>
                  <div>{{ xyz(leg.from_xyz) }} → {{ xyz(leg.to_xyz) }}</div>
                  <small v-if="leg.nearest && leg.sample_gap_mm != null">
                    模型采样最近 {{ leg.sample_gap_mm.toFixed(1) }} mm · {{ leg.nearest.join(' 与 ') }}
                  </small>
                </div>
                <div v-if="row.measured_xyz_mm" class="measured">
                  {{ state?.simulated ? '模拟回读' : '实测终点' }} {{ xyz(row.measured_xyz_mm) }}
                </div>
              </section>
            </details>
            <template v-if="!compact">
            <div v-for="(d,i) in state?.corrections" :key="i">
              <span>第 {{ i+1 }} 次</span><b>{{ xy(d) }}</b>
            </div>
            <p v-if="!servo && !state?.corrections?.length" class="meta">暂无纠偏记录</p>
            <TableReadings v-if="state" :report="state" :wrist="state.wrist_quality" :fixed="fixed" compact />
            </template>
          </section>
        </div>
      </div>
      <section class="progress">
        <strong role="status" :class="{ warn: interrupted || (fixedPick && phase === 'completed'), ok: phase === 'completed' && !fixedPick }">
          <template v-if="interrupted && state?.step && !(state.message || '').startsWith(state.step)">{{ state.step }} · </template>
          {{ compact&&phase==='idle'?idleHint:stale ? '当前画面仅供参考，请重新识别。' : state?.message || (state?.config ? '识别后请核对抓取框和落点框。' : '请保持全局摄像头固定，标定后再识别。') }}
        </strong>
        <p v-if="state?.recovery_message || state?.recovery_count" role="status" data-testid="sort-recovery">
          <template v-if="interrupted && !state.recovery_count">空抓恢复已中断，未重抓。</template>
          <template v-else>
            重抓 {{ state.recovery_count ?? 0 }} / 1 次<template v-if="state.recovery_message"> · {{ state.recovery_message }}</template>
          </template>
        </p>
        <p v-if="verifyManually" role="alert" class="warn" data-testid="release-manual">
          {{ compact?'未能确认落在编号区，请核对夹爪和落点。':fixed?'未能确认落在 B 点，请核对夹爪和落点。':state?.simulated?'模拟已发出松爪指令，未能确认落盘。':'未能确认落盘，请人工核对夹爪和盘内玉石。' }}
        </p>
        <p v-else-if="interrupted && fixed && state?.step && !state.simulated" role="alert" class="warn" data-testid="sort-interrupted">
          已中断，不会自动续跑。请确认夹爪、玉石和落点状态，再开始新任务。
        </p>
        <div v-if="!compact&&state?.steps?.length&&(!fixedPick||state.auto_run)" aria-label="分拣步骤">
          <span v-for="(step, i) in state.steps" :key="i"
            :class="{ current: step === state.step && activeTask, failed: step === state.step && (phase==='error'||phase==='stopped'),
                      done: phase === 'completed' || state.steps.indexOf(state.step) > i }">
            {{ i+1 }} {{ step }}
          </span>
        </div>
      </section>
</template>

<style scoped>
.feed h3, .readings h3, .readings > div:not(.metrics) { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.feed h3 button { min-height:25px; font-size:12px; padding:0 6px; font-weight:normal; }
.reticle { fill:none; stroke-width:4; }
.feeds { display: grid; flex: 1; grid-template-columns: minmax(0,2fr) minmax(270px,1fr); gap: 12px; min-height: 320px; }
.feed, .readings { display: flex; flex-direction: column; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }
.feed h3,.readings h3 { padding: 9px 12px; font-weight: 600; font-size: 14px; }
.feed small, .readings small { margin-left: auto; font-weight: normal; }
.canvas { flex: 1; min-height: 0; position: relative; background: #0d1014; }
.canvas :is(svg:not(.lucide),.usb-feed,.empty) { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
.canvas .empty { display: flex; flex-direction: column; gap: 10px; justify-content: center; align-items: center; padding: 10px; text-align: center; color: var(--muted); font-size: 13px; }
.empty strong { color: #e9f0fb; font-size: 17px; }
.empty > svg { width: 26px; height: 26px; }
.empty button { color: #a0c5ff; background: #1e304c; }
.canvas rect { stroke: white; stroke-width: 1.6; stroke-dasharray: 5 5; fill: transparent; }
.canvas .ignored rect { stroke: #65d9ed; stroke-width: 1.2; stroke-dasharray: 3 4; }
.canvas polygon { fill: none; stroke: var(--target); stroke-width: 2; filter: drop-shadow(0 1px 1px #10151d); }
.canvas .chosen polygon, .canvas .chosen rect { stroke: var(--target); stroke-width: 3; stroke-dasharray: none; filter: drop-shadow(0 1px 2px #000); }
.canvas text { fill: white; paint-order: stroke; stroke: #131b25; stroke-width: 4px; font-size: 15px; }
.canvas path { stroke: white; stroke-width: 2; filter: drop-shadow(0 1px 1px #000); }
.aim-key { color: #ff817b; margin-right: 6px; }
.canvas .jaw-aim { pointer-events: none; }
.canvas .jaw-aim path { stroke: #ff4545; stroke-width: 5; stroke-linecap: round; }
.side { min-height: 0; display: grid; grid-template-rows: minmax(145px,1.4fr) minmax(163px,1fr); gap: 12px; }
.readings { overflow-y: auto; padding: 4px 12px 8px; }
.readings h3 { padding: 5px 0; }
.readings > div { justify-content: space-between; font-size: 13px; padding: 3px 0; }
.readings b { font: 14px var(--mono); color: #9dc8ff; }
.wrist-servo { font-size: 13px; line-height: 1.6; overflow-wrap: anywhere; }
.wrist-servo > div { display: flex; flex-wrap: wrap; gap: 0 8px; align-items: center; justify-content: space-between; }
.compact .wrist-servo { order: -1; padding-bottom: 6px; border-bottom: 1px solid var(--line); }
.order-reason { width:100%; line-height:1.5; overflow-wrap:anywhere; }
.alternatives { color:var(--muted); border-bottom:1px solid var(--line); padding:4px 0 8px; font-size:13px; line-height:1.5; overflow-wrap:anywhere; }
.alternatives summary { cursor:pointer; color:#a9ceff; }
.alternatives p { margin-top:6px; }
.sort-path section { border-top:1px solid var(--line); margin-top:6px; padding-top:6px; font-variant-numeric:tabular-nums; }
.sort-path strong { color:var(--text); }
.sort-path section > div { margin-top:4px; }
.sort-path span { color:#a9ceff; }
.sort-path .measured { color:#83dbca; }
.progress { display: grid; gap: 6px; font-size: 13px; line-height: 1.5; }
.progress > div { display: flex; flex-wrap: wrap; gap: 4px 6px; }
.progress span { font-size: 12px; color: #b4bfcc; padding: 3px 6px; background: var(--panel); border-radius: 4px; }
.progress .current { color: #b2d1ff; background: #23406b; }
.progress .failed { color: #ffca71; background: #4f341e; }
.progress .done { color: #65ddb3; }
@media(max-width: 1024px) {
  .feeds { grid-template-columns: 1fr; min-height: 740px; }
}
.compact .side {grid-template-rows:minmax(160px,1fr) minmax(122px,auto)}
.compact .readings {padding:12px;font-size:13px;line-height:1.6}
.compact .canvas .empty > svg:not(.lucide) {height:calc(100% - 30px)}
.compact .canvas .empty p {margin-top:auto}
</style>
