<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import { Camera, Database, MapPin, FlaskConical, Focus, PanelRightOpen, Play, Route, Square, Settings2, ChevronRight, TriangleAlert, ChartNoAxesColumn } from 'lucide-vue-next'
import { colorSort, colorsFor, usesContestStones, wristScope, scenarios, type Scenario, type OpenConfig, type TableConfig, type Color, type SortItem, type SortConfig, type SortState, type BatchItem, type SortRisk, type GrabConfirmation, type FixedPickPreview, type FixedPickStatus } from '../services/colorSort'
import type { HardwareYamlConfig, TelemetrySnapshot, UrdfCalibration } from '../types/studio'
import { boards, describeDrop, fixedDraft, graspProblem, isPrinted, layoutOf, layoutProblem, onBoard, printSpec, restoreSurvey, type BoardLayout, type PrintedLayout } from '../utils/tableLayout'
import SortGuide from './SortGuide.vue'
import SortRiskPreview from './SortRiskPreview.vue'
import SortPickPreview from './SortPickPreview.vue'
import { LINK_LABELS } from '../utils/lightboxGeometry'
import TableSetup from './TableSetup.vue'
import TableReach from './TableReach.vue'
import SortStress from './SortStress.vue'
import SortAutoCapture from './SortAutoCapture.vue'
import SortObservation from './SortObservation.vue'
import TableBoard from './TableBoard.vue'
import ColorCalibration from './ColorCalibration.vue'

const props = defineProps<{
  active: boolean
  openTable: TableConfig|null
  panel: boolean
  calibration: UrdfCalibration
  telemetry: TelemetrySnapshot
  canOperate: boolean
  disabledReason: string
  locked: boolean
  yaml: HardwareYamlConfig
  confirmControl: (text: string, action: string, title: string) => Promise<boolean>
}>()
const emit = defineEmits<{
  busy: [busy: boolean]
  control: []
  'show-panel': []
  tools: [active:boolean]
  table: [config:TableConfig|null]
  'show-sorting': []
  'train-jade': []
  'annotate-auto': []
  notify: [message: string, kind: 'ok' | 'warn' | 'err']
}>()

const labels = {
  idle: '待识别', scanned: '已识别', planning: '正在规划', ready: '等待确认', running: '正在抓放',
  completed: '已完成', stopped: '已停止', error: '未完成',
}
const state = shallowRef<SortState>()
const activeSheet = computed(() => printSpec(state.value?.config?.table))
const fixedPick = computed(() => state.value?.fixed_pick?.available ? state.value.fixed_pick : undefined)
const fixedPickRun = computed(() => !!state.value?.fixed_pick_run)
const preset = computed(() => fixedPick.value?.source === 'preset')
const manual = computed(() => fixedPick.value?.source === 'taught' || fixedPick.value?.taught)
const boardPlace = computed(() => {
  const table = state.value?.config?.table
  const place = fixedPick.value?.place_xy
  return table && place ? onBoard(table, place) : null
})
const pickPosition = computed(() => {
  const inset = fixedPick.value?.inset_mm
  const bounds = state.value?.config?.table?.pick_bounds
  if (!preset.value || !inset || !bounds) return
  const [left, bottom, right, top] = bounds
  const width = right - left, height = top - bottom
  return { width, height, x: width - inset[0], y: height - inset[1],
    placement: `从取料框右下角向左 ${inset[0]} mm、向上 ${inset[1]} mm` }
})
const initialSheet = computed(() => printSpec(props.openTable) ?? boards.u_r1)
const pickPreview = shallowRef<FixedPickPreview>()
const useTable = computed(() => state.value?.config ? !!state.value.config.table :
  state.value?.scene_type ? state.value.scene_type === 'open_table' : !!props.openTable)
const selected = ref<Color>('green')
const phase = computed(() => state.value?.phase ?? 'idle')
const checkDelivery = computed(() => fixedPickRun.value && phase.value === 'completed')
const scene = computed(() => state.value?.scene)
const color = computed(() => state.value?.color || selected.value)
const contestStones = computed(() => usesContestStones(state.value?.config?.table))
const colors = computed(() => colorsFor(state.value?.config?.table))
const useSegmentation = computed(() => !!state.value?.seg_model_id && state.value.seg_model_id !== 'opencv')
const wristModel = computed(() => state.value?.wrist_seg_model_id)
const engineLabel = computed(() => {
  const id = state.value?.seg_model_id
  if (!id) return '识别引擎待确认'
  if (wristModel.value && wristModel.value !== 'opencv') {
    const scope = wristScope(state.value?.wrist_pick_colors, state.value?.config?.table)
    return `全局 ${id === 'opencv' ? 'OpenCV' : 'YOLO'} · ${scope} YOLO`
  }
  return (contestStones.value ? '标准玉石 · ' : '') + (id === 'opencv' ? 'OpenCV' : 'YOLO ' + id.slice(0, 6))
})
const engineTitle = computed(() => wristModel.value && wristModel.value !== 'opencv'
  ? `全局 ${state.value?.seg_model_id}\n腕摄 ${wristModel.value}` +
    (state.value?.wrist_pick_colors?.length ? '\n腕摄仅在指定颜色预抓时使用 YOLO，其他情况使用 OpenCV。' : '')
  : state.value?.seg_model_id)
const rankBatch = computed(() => activeSheet.value && (state.value?.config?.adaptive_pick||useSegmentation.value))
const collisionOnly = computed(() => state.value?.collision_only_mode ?? state.value?.config?.collision_only_mode ?? true)
const sortWarnings = computed(() => state.value?.warnings ?? [])
const warningsOpen = ref(false)
const batchHint = computed(() => {
  if (collisionOnly.value) {
    return '先到取料区上方，水平对中后垂直抓放。普通偏差自动复测纠偏。碰撞风险、急停、失联或无法确认抓放状态时会暂停。'
  }
  if (!activeSheet.value) return '确认占用的落点会跳过，最后复查一次。全局画面暂时看不清落点时仍会继续。'
  const order = rankBatch.value ? '优先评估整轮抓放顺序。' : '按编号抓放。'
  return order + '落点反光或阴影不影响抓放。发现占用或障碍时先跳过，最后复查一次。'
})
const setup = ref(false)
const pending = ref('')
const uncertain = ref(false)
const problem = ref('')
const statusError = ref('')
const session = computed(() => props.telemetry.firmware?.session)
const motion = computed(() => props.telemetry.state === 'JOG_CONTROL' && props.telemetry.motion_label === '按颜色分拣')
const taskRequests = ['plan','start','auto','stop','plan-pick','cancel-pick','fixed-pick']
const planningToken = computed(() => {
  const token = state.value?.fixed_pick?.planning_token
  return typeof token === 'string' && /^[0-9a-f]{32}$/.test(token) ? token : ''
})
const fixedPlanning = computed(() => pending.value === 'plan-pick' || pending.value === 'cancel-pick' ||
  (!!state.value?.fixed_pick?.planning && !['planning','running'].includes(phase.value) && !motion.value))
const stopping = computed(() => pending.value === 'stop' || pending.value === 'cancel-pick')
const activeTask = computed(() => ['planning','running'].includes(phase.value) || !!state.value?.fixed_pick?.planning || motion.value ||
  uncertain.value || taskRequests.includes(pending.value))
const taskProgress = computed(() => {
  if (pending.value === 'cancel-pick') return '正在取消定点规划…'
  if (pending.value === 'stop') return '正在停止分拣…'
  if (pending.value === 'auto') return '正在启动一键抓放…'
  if (pending.value === 'fixed-pick') return `正在启动测试抓取${colors.value.green.name}…`
  if (pending.value === 'plan') return '正在预检路径…'
  if (pending.value === 'plan-pick' || state.value?.fixed_pick?.planning) return '正在生成抓放和返程轨迹…'
  if (pending.value === 'start') return '正在启动抓放…'
  if (uncertain.value || statusError.value) return '分拣状态待确认'
  const current = state.value?.step || labels[phase.value]
  if (fixedPickRun.value) return `测试抓取${colors.value.green.name} · ` + current
  return state.value?.auto_run ? '一键抓放 · ' + current : current
})
const locked = computed(() => props.locked || !!pending.value || activeTask.value || !state.value || !!statusError.value)
const calibrating = computed(() => setup.value && !activeTask.value)
const cameras = computed(() => [props.yaml.front_cam, props.yaml.wrist_cam].join('/'))
const target = computed(() => scene.value?.stone)
const tray = computed(() => scene.value?.tray)
const fixed = computed(()=>state.value?.config?.table?.fixed_drop)
const needsReview = computed(()=>!!state.value?.needs_review)
const slots=computed(()=>state.value?.config?.table?.destinations??[])
const greenSlot=computed(()=>slots.value.find(d=>d.color==='green'))
const contest=computed(()=>!!fixed.value&&slots.value.length>0)
const showFixedPick=computed(()=>contest.value&&!!activeSheet.value&&!!greenSlot.value)
const checked=ref<Color[]>([])
const chosen=computed(()=>slots.value.filter(d=>checked.value.includes(d.color)))
const resumable = computed(() => {
  if (fixedPickRun.value) return
  const batch = state.value?.batch
  return phase.value === 'completed' && !state.value?.possible_load && batch?.can_resume && batch.id &&
    batch.items.some(item => item.state === 'skipped') ? batch : undefined
})
const editing=ref(false)
const riskPreview=shallowRef<SortRisk>()
const slotResult=(id:number)=>state.value?.batch?.items.find(d=>d.number===id)
const localized=(key:string)=>LINK_LABELS[key]??({table:'桌面',base_link:'机械臂底座'} as Record<string,string>)[key]??key
const resultLabels:Record<BatchItem['state'],string>={
  pending:'等待',running:'进行中',deferred:'待复查',completed:'已放好',skipped:'已跳过',interrupted:'中断',
}
const slotStatus=(id:number)=>{
  const item=slotResult(id)
  if(!item)return activeTask.value?'未选':''
  if(item.state==='completed'){
    if(item.delivery_status==='empty_grip')return '空夹已过'
    if(fixedPickRun.value)return '落盘待核实'
    if(item.delivery_status==='unverified')return '未核实完成'
    return '已放好'
  }
  return (item.rechecks?'复查 · ':'')+resultLabels[item.state]
}
const reviewRisk=computed(()=>state.value?.risk && !state.value.risk.resolved && state.value.config?.table ? state.value.risk : null)
const firstRun=computed(()=>!!state.value&&!state.value.config&&useTable.value)
const simple=computed(()=>contest.value||firstRun.value)
// Preserve user-checked colours across mode toggles (which only update calibration_id);
// reset selection only when the destination slots themselves change.
watch(()=>JSON.stringify(slots.value),()=>{
  checked.value=slots.value.map(d=>d.color)
  selected.value=checked.value[0]??'green'
  riskPreview.value=undefined
  editing.value=false
},{flush:'sync'})
function mappedTable(){
  const t=state.value?.config?.table
  if(!t?.fixed_drop)return undefined
  const xy=slots.value.find(d=>d.color===selected.value)?.xy
  return xy?{...t,fixed_drop:{xy}}:t
}
const sameDestination=computed(()=>{
  const xy=mappedTable()?.fixed_drop?.xy
  const b=scene.value?.destination
  if(!xy)return !!tray.value && tray.value.color===selected.value&&!b
  return !tray.value && b?.kind==='fixed'&&b.xy.length===2&&b.xy.every((v,i)=>Math.abs(v-xy[i])<.001)
})

const plan = ref<{ id: string; session: number; scan: string; until: number }>()
const approved = computed(() => !!plan.value?.id && plan.value.id === state.value?.plan_id &&
  plan.value.scan === state.value?.scan_id && plan.value.session === session.value)
const now = ref(Date.now())
const remaining = computed(() => plan.value ? Math.max(0, Math.ceil((plan.value.until - now.value) / 1000)) : 0)
const selectedHere = computed(() => !!state.value && color.value === selected.value)
const currentScan = ref('')
const hasScan = computed(() => !!state.value?.scan_id && state.value.scan_id === currentScan.value &&
  !!target.value && sameDestination.value && !scene.value?.reason && selectedHere.value &&
  target.value.color === selected.value)
const stale = computed(() => (phase.value === 'ready' && (!approved.value || !remaining.value)) ||
  (phase.value === 'scanned' && !!state.value?.scan_id && !hasScan.value))
const scanReason = computed(() => {
  if (state.value?.review_reason) return state.value.review_reason
  if (props.locked) return '请先结束当前操作或任务。'
  if (state.value?.simulated) return '当前仅有演练数据，请重新读取实机标定。'
  if (needsReview.value) return activeSheet.value
    ? '请复核 '+activeSheet.value.label+' 工位、相机和抓放参数后保存。'
    : '请复核实测九码、全局摄像头内参和抓放参数，保存后才能执行。'
  if (unsavedFixed.value) return '定点抓放草稿尚未保存。请先复核并保存，或恢复已保存设置。'
  if (contest.value&&!slots.value.some(d=>d.color===selected.value))return '所选颜色尚未设置落点。'
  if (props.yaml.front_cam === props.yaml.wrist_cam) return '请在设置中为两个摄像头选择不同设备。'
  if (!state.value?.config) return useTable.value ? '请先完成开放桌面标定。' : '请先完成灯箱双摄标定。'
  if (state.value.config.table && !state.value.config.table.surveyed) return '请核对实测参数并保存开放桌面标定。'
  return ''
})
const validControlVersion = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
const controlReason = computed(() => {
  if (!props.canOperate || !session.value) return props.disabledReason || '请先在控制页切到电脑控制、上电并等待就绪。'
  if (!validControlVersion(state.value?.control_version)) return '无法核对控制状态版本，请检查网关版本并刷新页面。'
  if (state.value?.possible_load && !state.value.load_id) return '无法核对持物记录，请刷新页面后重试。'
  return ''
})
const autoReason = computed(() => {
  return state.value?.review_reason || (contest.value&&!chosen.value.length?'请至少勾选一种颜色。':scanReason.value || (!state.value?.calibration_id
    ? '无法核对已保存的标定，请检查网关版本并刷新页面。'
    : controlReason.value))
})
const fixedPickReason = computed(() => {
  const pick = state.value?.fixed_pick
  if (!showFixedPick.value) return '请先保存 R1 或 R2 三色工位。'
  if (state.value?.possible_load) return '请先人工核实上轮夹持状态。'
  if (scanReason.value) return scanReason.value
  if (!state.value?.calibration_id) return '无法核对已保存的标定，请检查网关版本并刷新页面。'
  if (!pick?.available) return pick?.reason || '当前工位不支持固定路径抓取。'
  if (pick.source === 'taught' && !pick.taught) {
    return pick.reason || '旧示教抓点已失效，请在高级设置恢复模型预设或重新示教。'
  }
  if (pick.planning) return pick.reason || '正在规划抓放及返程。'
  if (!pick.ready && !planningToken.value) return '无法核对规划请求，请检查网关版本并刷新页面。'
  return controlReason.value
})
const fixedPickTitle = computed(() => {
  if (fixedPickReason.value) return fixedPickReason.value
  const pick = fixedPick.value
  const slot = greenSlot.value
  const target = slot ? `${colors.value.green.name} → ${slot.id} 号盘心` : colors.value.green.name
  const placement = pick?.source === 'preset' && pickPosition.value
    ? pickPosition.value.placement + (pick.board_xy ? `（板面 ${pick.board_xy[0]} / ${pick.board_xy[1]} mm）` : '')
    : '已保存的手动示教位置'
  return `固定轨迹抓取${target}，摆位：${placement}，完成后自动回待命位。`
})
const reason = computed(() => {
  if (scanReason.value) return scanReason.value
  if (!selectedHere.value) return '已更换颜色，请重新识别。'
  if (phase.value === 'completed') return '请核对落点。下一次抓取前请重新识别。'
  if (phase.value === 'error' || phase.value === 'stopped') {
    const step = state.value?.step
    const msg = state.value?.message
    if (msg) return step && !msg.startsWith(step) ? `${step} · ${msg}` : msg
  }
  if (stale.value) return '方案已过期或控制会话已变化，请重新识别。'
  if (scene.value?.reason) return scene.value.reason
  if (!hasScan.value) return fixed.value?'请识别 A 点玉石，并确认指定落点空置。':'请重新识别一块目标玉石和一个同色盘。'
  return controlReason.value
})

const name = (item: SortItem) => colors.value[item.color].name + (item.kind === 'stone' ? '玉石' : '盘')
function invalidate() {
  currentScan.value = ''
  plan.value = undefined
}
watch([session, cameras], () => { fixedPickSeq++; invalidate(); setup.value = false })
watch(() => props.active, active => { if (!active) fixedPickSeq++ })
watch(selected, invalidate, { flush: 'sync' })
watch(activeTask, value => emit('busy', value))

type Mode='live'|'map'|'table'|'simulate'|'guide'|'stress'
const mode=ref<Mode>('live')
const draft=ref<OpenConfig>()
const draftColors=computed(()=>colorsFor(draft.value?.table))
const stressAvailable=computed(()=>draft.value?isPrinted(draft.value.table):firstRun.value||!!activeSheet.value)
const stressBusy=ref(false)
// Mode and board changes never write a survey or overwrite another mode's draft.
const drafts=new Map<string,OpenConfig>()
// Track only untouched template optics and marks. Board resize, B and obstacle edits
// should survive a task change without inheriting the simulated camera by accident.
const examples=new WeakMap<TableConfig,string>()
const migrated=new WeakSet<TableConfig>()
const draftNeedsReview=computed(()=>!!draft.value&&migrated.has(draft.value.table))
function surveyKey(table:TableConfig) {
  return JSON.stringify([table.camera,table.marker_size_mm,table.marker_corners,table.trial_markers,
    table.marker_xy.map(point=>onBoard(table,point))])
}
const keyFor=(layout:BoardLayout,fixed:boolean)=>[layout,fixed].join('/')
const draftFixed=computed(()=>!!draft.value?.table.fixed_drop)
// Approvals belong to the measured wrist optics, jaw configuration and tool heights.
watch(()=> {
  const cfg=draft.value
  if(!cfg?.grasp_profiles?.length)return
  const t=cfg.table
  return [cfg,JSON.stringify([cfg.wrist,cfg.roll_tick,cfg.open_tick,cfg.close_tick,cfg.pick_z,cfg.hover_mm,
    cfg.place_z,cfg.transit_z,t.camera_controls.wrist,t.profiles.wrist_pick,t.profiles.wrist_place,
    t.stone_height_mm,t.stone_radius_mm,t.corner?.surface_z_mm])] as const
}, (next,previous)=>{
  if(next&&previous&&next[0]===previous[0]&&next[1]!==previous[1])
    next[0].grasp_profiles?.forEach(p=>{p.verified=false})
})
watch([cameras,()=>JSON.stringify(props.calibration)],()=>{
  for(const cfg of [draft.value,...drafts.values()])cfg?.grasp_profiles?.forEach(p=>{p.verified=false})
})
const saved=computed(()=>!needsReview.value&&state.value?.config?.table?.surveyed ? state.value.config as OpenConfig : undefined)
// A gripper edit can reuse the installed sheet's geometry. Replacing the camera,
// changing the registration or failing an inspection requires a new live image.
function boardKey(t:TableConfig) {
  return JSON.stringify([t.board_model,t.corner,t.board_bounds,t.pick_bounds,t.place_bounds,
    surveyKey(t),t.camera_controls.front.focus,t.board_tol_mm,t.drift_tol_mm,t.fixed_drop,t.colored_trays,
    t.stone_height_mm,t.tray_radius_mm,t.inner_radius_mm,t.bottom_radius_mm,t.rim_height_mm,t.floor_height_mm,
    t.obstacles,t.destinations?.map(({color,...slot})=>slot)])
}
const reviewedBoard=ref<string|null>()
const geometryReady=computed(()=>{
  const t=draft.value?.table
  if(!t||!isPrinted(t))return true
  if(reviewedBoard.value!==undefined)return reviewedBoard.value===boardKey(t)
  return !!saved.value&&!draftNeedsReview.value&&boardKey(saved.value.table)===boardKey(t)
})
function checkGeometry(valid:boolean){
  const t=draft.value?.table
  if(t&&isPrinted(t))reviewedBoard.value=valid?boardKey(t):null
}
const geometrySignature = (cfg: OpenConfig) => {
  const { collision_only_mode: _policy, ...rest } = cfg
  return JSON.stringify({ ...rest, table: { ...rest.table, surveyed: false } })
}
const unsavedFixed=computed(()=>{
  if(!draft.value||!state.value?.config||(!fixed.value&&!draftFixed.value))return false
  if(!saved.value)return true
  return geometrySignature(saved.value)!==geometrySignature(draft.value)
})
const fetching=ref(false)
const inspecting=ref(false)
const scenario=ref<Scenario>('normal')
const simulationError=computed(()=>{
  const cfg=draft.value
  return cfg?layoutProblem(cfg.table,cfg.pick_z)||(scenario.value==='angle'?'':graspProblem(cfg)):''
})
const expectations:Partial<Record<Scenario,string>>={
  loaded:'预抓和提起时，夹爪与玉石暂时挡住原位。移开后应确认原位已空，再继续放置。',
  sticky:'夹爪已张开，盘内没有新增玉石。落盘复核应失败。',
  outside:'玉石落到盘外。松爪后应停止并提示核对落点。',
  rim:'玉石压住盘沿。即使一部分落在盘内，也不能报成功。',
  covered:'松爪后看不清盘面。无法确认落点时应停止，等待人工核对。',
}
const fixedScenarios:Partial<Record<Scenario,string>>={
  ...scenarios, random:'随机放置玉石', outside:'玉石偏离 B 点', covered:'全局画面看不清 B 点', occupied:'B 点被占用',
  miss_once:'首次空抓', empty:'连续空抓', blocked:'合爪过早受阻',
}
delete fixedScenarios.rim
const availableScenarios=computed<Partial<Record<Scenario,string>>>(()=>{
  if(!draftFixed.value)return scenarios
  const options={...fixedScenarios}
  if(draft.value?.table.corner)options.unfold='折叠起姿'
  if(isPrinted(draft.value?.table))options.angle='长条玉石 · J5 自动选角'
  return options
})
const fixedExpectations:Partial<Record<Scenario,string>>={
  loaded:expectations.loaded,
  sticky:'夹爪已张开，落点未找到玉石。落盘复核应失败。',
  occupied:'B 点被占用，应在移动前停止。',
  miss_once:'首次空抓后重新观察，复核通过后重抓一次，再放至 B 点。',
  empty:'重抓一次后仍为空爪，应停止，不向 B 点搬运。',
  blocked:'夹爪刚开始闭合就受阻，应停止，不能视为夹住玉石。',
  unfold:'模拟从折叠待命位展开。夹爪已张开时直接抬肘、抬肩。演练不会让机械臂动作。',
  angle:'用虚拟档位比较长条玉石的夹取宽度和全路径净距，无需录入备用档位。结果仅供演练。',
  outside:'玉石偏离指定位置，应提示核对 B 点。',
  covered:'松爪后全局画面中的 B 点被挡住。夹爪摄像头确认玉石落在 B 点后，抓放应正常完成。',
}
const expectation=computed(()=>(draftFixed.value?fixedExpectations:expectations)[scenario.value])
const simColor=ref<Color>('green')
const simSlots=computed(()=>draft.value?.table.destinations??[])
const simSlot=computed(()=>simSlots.value.find(d=>d.color===simColor.value))
watch(simSlots,slots=>{
  if(slots.length&&!simSlot.value)simColor.value=slots[0].color
},{deep:true})
const simulated=shallowRef<SortState>()
const simBusy=ref(false)
const offlineBusy=computed(()=>fetching.value||inspecting.value||simBusy.value||stressBusy.value)
const toolsLocked=computed(()=>offlineBusy.value||activeTask.value||!!pending.value)
const live=computed(()=>mode.value==='live'&&!calibrating.value)
const captureAvailable=computed(()=>props.active&&live.value&&(firstRun.value||!!activeSheet.value))
const captureOpen=ref(false)
watch(captureAvailable,available=>{if(!available)captureOpen.value=false})
const titles={guide:'工位设置',live:'同色抓放',map:'可达图',simulate:'离线演练',table:'开放桌面标定',stress:'压力测试'}
const title=computed(()=>calibrating.value?'灯箱双摄标定':
  live.value&&simple.value?'智能分拣':live.value&&fixed.value?'定点抓放 A → B':titles[mode.value])
const stage=ref<HTMLElement>()

// A missing survey must not replace the startup preview with a lightbox.
watch(()=>state.value?.config && JSON.stringify(state.value.config.table ?? null),()=>{
  if (state.value?.config) emit('table',state.value.config.table ?? null)
})
watch([live,simple,editing],([isLive,compact,advanced])=>emit('tools',!isLive||(compact&&!advanced)))
watch([title,()=>props.active],async()=>{
  await nextTick()
  if(!stage.value)return
  stage.value.scrollTop=0
  document.getElementById('sorting-tools')?.parentElement?.scrollTo(0,0)
})
watch([scenario,simColor,draft],()=>{
  simulated.value=undefined
  if(!availableScenarios.value[scenario.value])scenario.value='normal'
},{deep:true})
watch(()=>JSON.stringify(state.value?.config),invalidate)
watch(activeTask,running=>{
  if(running) { mode.value='live'; setup.value=false; captureOpen.value=false }
})
watch([activeTask, live, editing, captureOpen, () => props.active, () => state.value?.calibration_id,
  () => fixedPick.value?.plan_id, () => fixedPick.value?.ready, () => JSON.stringify(props.calibration)],
  () => { pickPreview.value = undefined })

// An archived survey can only seed a draft for its own print.
async function printedDraft(layout:PrintedLayout,reset=false){
  const saved=reset?null:await colorSort.printedSavedLayout(layout)
  const cfg=saved?.config??await colorSort.printedTemplate(layout)
  if(!cfg.table||layoutOf(cfg.table)!==layout)throw new Error('网关未返回 '+layout.toUpperCase()+' 实体板，请检查工控台版本。')
  if(!saved?.config){
    delete cfg.table.unfold
    delete cfg.grasp_profiles
    delete cfg.adaptive_pick
  }else{
    // An archived layout is a draft, not a current hardware approval.
    cfg.grasp_profiles?.forEach(p=>{p.verified=false})
  }
  // Approval of continuous operation on a different sheet is not transferable.
  if(layout==='r2')cfg.collision_only_mode=false
  else cfg.collision_only_mode??=true
  return {cfg,review:!!saved?.needs_review}
}

async function openMode(next:Mode,chooseFixed=false) {
  if(toolsLocked.value||(next==='stress'&&!stressAvailable.value))return
  problem.value=''
  invalidate()
  emit('show-panel')
  if(next!=='live'&&!draft.value){
    fetching.value=true
    try {
      const current=state.value?.config
      const restored=!current?.table&&(chooseFixed||useTable.value)?await printedDraft(initialSheet.value.layout):null
      const cfg=current?.table ? structuredClone(current) as OpenConfig
        : restored?.cfg??await colorSort.template(false)
      cfg.table.surveyed=false
      draft.value=cfg
      if(!current?.table&&!isPrinted(cfg.table))examples.set(draft.value.table,surveyKey(draft.value.table))
      if(needsReview.value||restored?.review)migrated.add(draft.value.table)
    } catch(e){ problem.value=(e as Error).message; return }
    finally { fetching.value=false }
  }
  if(!toolsLocked.value&&props.active){
    mode.value=next
    if(chooseFixed&&!draftFixed.value)await changeTask(true)
  }
}

async function openGuide(layout?:PrintedLayout){
  if(toolsLocked.value||locked.value)return
  await openMode('table',true)
  if(layout && props.active && !problem.value)await changeLayout(layout)
  if(props.active&&draftFixed.value&&!problem.value)mode.value='guide'
}
async function openR2(){
  await openMode('table')
  if(props.active&&!problem.value)await changeLayout('r2')
}
function restoreSaved(){
  if(!live.value||toolsLocked.value)return
  invalidate()
  draft.value=undefined
  drafts.clear()
}
async function changeTask(fixed:boolean) {
  const table=draft.value?.table
  if(!table||!!table.fixed_drop===fixed)return
  // Tray work uses a separate, editable survey. Both U-cut prints have three fixed circles.
  await changeLayout(table.corner?'corner':'rect',false,fixed)
}

async function changeLayout(layout:BoardLayout, reset=false, fixed=draftFixed.value) {
  const current=draft.value
  if(!current||toolsLocked.value||mode.value!=='table')return
  const corner=layout!=='rect'
  const printed=layout==='r1'||layout==='r2'
  if(printed)fixed=true
  const old=keyFor(layoutOf(current.table),draftFixed.value)
  const key=keyFor(layout,fixed)
  if(!reset&&old===key)return
  fetching.value=true
  invalidate()
  problem.value=''
  try {
    let next=reset?undefined:drafts.get(key)
    let example=false
    let review=false
    if(printed&&!next){
      const restored=await printedDraft(layout,reset)
      next=restored.cfg
      review=restored.review
    }else if(!reset&&!next&&(fixed||draftFixed.value)){
      const result=await colorSort.savedLayout(corner,fixed)
      if(result.config){
        next=result.config
        review=!!result.needs_review
      }
    }
    if(!next){
      const fromCurrent=fixed&&!reset&&!!current.table.corner===corner&&!draftFixed.value
      if(fromCurrent){
        next=fixedDraft(current)
        if(examples.get(current.table)===surveyKey(current.table)){
          const defaults=await colorSort.template(corner,true)
          if(corner)restoreSurvey(next.table,defaults.table)
          else next.table.marker_size_mm=defaults.table.marker_size_mm
        }
      }else{
        next=await colorSort.template(corner,fixed)
        example=true
      }
    }
    if(!next.table||layoutOf(next.table)!==layout||!!next.table.fixed_drop!==fixed)
      throw new Error('网关未返回所选板型和抓放方式，请检查工控台版本。')
    if(!props.active||mode.value!=='table'||draft.value!==current)return
    if(!reset){
      // Do not carry approval of external clearance between workspaces.
      delete current.table.unfold
      drafts.set(old,current)
    }
    drafts.delete(key)
    next.table.surveyed=false
    draft.value=next
    if(example)examples.set(draft.value.table,surveyKey(draft.value.table))
    if(review)migrated.add(draft.value.table)
  } catch(e){ problem.value=(e as Error).message }
  finally { fetching.value=false }
}

async function simulate(){
  if(!draft.value||mode.value!=='simulate'||toolsLocked.value)return
  if(simulationError.value||!availableScenarios.value[scenario.value])return
  problem.value=''
  simulated.value=undefined
  simBusy.value=true
  try {
    const request={...draft.value}
    if(scenario.value==='angle')delete request.grasp_profiles
    const response=await colorSort.simulate(request,simColor.value,scenario.value)
    if(!response.simulated)throw new Error('网关未返回演练数据，请检查版本。')
    simulated.value=response
  } catch(e){ problem.value=(e as Error).message }
  finally { simBusy.value=false }
}

// Every write supersedes pending reads. A stop can preempt a slow plan or start.
let revision = 0
let fixedPickSeq = 0
let pendingPlanningToken = ''
let stopSeq = 0
let disposed = false
let timer: number | undefined
let clock: number | undefined
function apply(next: SortState) {
  const oldPhase = phase.value
  state.value = next
  statusError.value = ''
  uncertain.value = false
  if(riskPreview.value&&JSON.stringify(next.risk)!==JSON.stringify(riskPreview.value))riskPreview.value=undefined
  if (next.phase === 'planning' || next.phase === 'running') {
    setup.value = false
    if(next.batch&&!next.fixed_pick_run)checked.value=next.batch.items.map(item=>item.color)
    if (next.color&&!next.fixed_pick_run) selected.value = next.color
  }
  if (next.phase === 'ready' && plan.value && !plan.value.id && plan.value.scan === next.scan_id) {
    now.value = Date.now()
    const validMs=next.expires_in_ms ?? (next.config?.table?0:60_000)
    plan.value = { ...plan.value, id: next.plan_id, until: now.value + validMs }
  } else if (next.phase === 'ready' && plan.value?.id === next.plan_id && plan.value && next.expires_in_ms != null) {
    plan.value.until = Math.min(plan.value.until,Date.now()+next.expires_in_ms)
  }
  if (['completed','stopped','error'].includes(next.phase)) {
    invalidate()
    if (oldPhase !== next.phase && ['running','planning'].includes(oldPhase)) {
      emit('notify', next.message || labels[next.phase], next.phase === 'completed' && !next.fixed_pick_run ? 'ok' : 'warn')
    }
  }
}
function schedule(ms: number) {
  clearTimeout(timer)
  if (!disposed && !pending.value && (activeTask.value || props.active)) timer = window.setTimeout(refresh, ms)
}
watch(cameras, () => {
  reviewedBoard.value=null
  if (activeTask.value || pending.value) return
  // Discard the old camera's image, including any status response still in flight.
  revision++
  state.value = undefined
  schedule(0)
})
async function refresh() {
  if (pending.value) return
  const id = ++revision
  try {
    const next = await colorSort.status()
    if (id === revision) apply(next)
  } catch {
    if (id === revision) statusError.value = '分拣状态未更新，请检查网关。如有危险请使用顶栏急停。'
  } finally {
    if (id === revision) schedule(activeTask.value ? 350 : 2500)
  }
}
watch([() => props.active, motion], ([active]) => {
  if (active || motion.value) schedule(0)
  else if (!activeTask.value) clearTimeout(timer)
}, { immediate: true })
watch(approved, enabled => {
  clearInterval(clock)
  if (enabled) clock = window.setInterval(() => { now.value = Date.now() }, 500)
})
onBeforeUnmount(() => {
  disposed = true
  revision++
  fixedPickSeq++
  clearTimeout(timer)
  clearInterval(clock)
})

async function send(action: string, submit: () => Promise<SortState>) {
  const cancelPick = action === 'cancel-pick'
  if (pending.value && action !== 'stop' && !cancelPick) return
  const id = ++revision
  clearTimeout(timer)
  pending.value = action
  problem.value = ''
  try {
    const next = await submit()
    if (id !== revision) return
    // Some command responses are partial snapshots. Only /status may clear a missing policy.
    apply(next.fixed_pick === undefined && state.value?.fixed_pick ? {...next, fixed_pick: state.value.fixed_pick} : next)
    if (action === 'scan' && next.phase === 'scanned') currentScan.value = next.scan_id
    if (action === 'calibrate' && next.phase !== 'error') {
      reviewedBoard.value=undefined
      setup.value = false
      mode.value='live'
      draft.value=undefined
      drafts.clear()
      emit('notify', contest.value?'已保存工位设置，已加载颜色和落点。':'已保存双摄标定。请重新识别。', 'ok')
    }
  } catch (e) {
    if (id !== revision) return
    if (cancelPick) statusError.value = '尚未确认定点规划是否取消，正在核对网关状态。'
    else invalidate()
    uncertain.value = !cancelPick && taskRequests.includes(action)
    problem.value = e instanceof Error ? e.message : '分拣请求未确认，请检查网关。'
    emit('notify', problem.value, 'err')
  } finally {
    if (id === revision) {
      pending.value = ''
      schedule(uncertain.value || statusError.value ? 0 : activeTask.value ? 300 : 2500)
    }
  }
}
function openSetup() {
  if (locked.value) return
  problem.value = ''
  invalidate()
  setup.value = true
  emit('show-panel')
}
async function save(config: SortConfig) {
  if (locked.value) return
  if (config.table ? !['table','guide'].includes(mode.value)||!config.table.surveyed : !calibrating.value)return
  if(config.table){
    if(!geometryReady.value){problem.value='请先实拍复核底板定位。';return}
    const issue=graspProblem(config as OpenConfig)
    if(issue){problem.value=issue;return}
    if(!config.grasp_profiles?.length)delete config.grasp_profiles
  }
  // Retain the active station's live policy on re-save. A newly activated R2
  // always starts with strict review, independently of the previous board.
  const sheet = printSpec(config.table)
  const switchSheet = sheet && sheet.layout !== activeSheet.value?.layout
  const newR2 = switchSheet && sheet.layout === 'r2'
  config = { ...config, collision_only_mode: switchSheet ? !newR2 && (config.collision_only_mode ?? true) : collisionOnly.value }
  const policy = newR2 ? 'R2 首次保存后使用严格复核模式，可在分拣页顶栏切换到连续运行模式。' : ''
  const source = cameras.value
  const text=config.table?.destinations?.length
    ? policy+'保存 '+config.table.destinations.map(d=>colorsFor(config.table)[d.color].name+' → '+d.id+' 号').join('、')+'。保存后旧预检失效，机械臂不会移动。'
    : config.table?.fixed_drop
    ? '启用定点抓放，B 点'+describeDrop(config.table)+'。'+(config.table.corner?'从折叠待命位起步时，请预留张爪、抬肘和抬肩的空间。':'')+'请确认已实测板面、双摄、指垫中心和高度。保存会使原方案失效，不移动机械臂。'
    : '请确认两台摄像头、两个工作面、夹爪映射与高度均已实测。保存会替换分拣标定并使原方案失效，不移动机械臂。'
  const ok = await props.confirmControl(text, '保存标定', '更新双摄标定？')
  await nextTick()
  if (ok && props.active && !locked.value && (config.table ? geometryReady.value&&['table','guide'].includes(mode.value) : calibrating.value) && cameras.value === source) {
    await send('calibrate', () => colorSort.calibrate(config))
  }
}
function scan() {
  if (!live.value || locked.value || scanReason.value) return
  invalidate()
  void send('scan', () => colorSort.scan(selected.value))
}
function preview() {
  if (!live.value || locked.value || reason.value || phase.value !== 'scanned' || !session.value) return
  const scan = currentScan.value
  plan.value = { id: '', session: session.value, scan, until: 0 }
  void send('plan', () => colorSort.plan(scan))
}

const setupBlocked = computed(() => locked.value || !saved.value || !state.value?.calibration_id ||
  !!state.value.review_reason || !!state.value.possible_load || unsavedFixed.value || !!fixedPick.value?.planning)
const canTeach = computed(() => !!session.value && props.telemetry.state === 'IDLE_MONITOR' &&
  props.telemetry.sync_mode === 'pc' && props.telemetry.follower_connected && !props.telemetry.estop &&
  props.telemetry.firmware?.fresh)
const pointLabel = (xy: number[]) => xy.map(n => n.toFixed(1)).join(' / ') + ' mm'

async function runFixedAction(
  action: 'teach-pick' | 'preset-pick' | 'plan-pick',
  calibrationId: string,
) {
  if (pending.value) return null
  // Keep the submitted token through the follow-up /status read. A finished
  // planner already has a new token that may belong to another client.
  const token = action === 'plan-pick' ? planningToken.value : ''
  if (action === 'plan-pick' && !token) {
    problem.value = '无法核对规划请求，请检查网关版本并刷新页面。'
    return null
  }
  pendingPlanningToken = token
  const id = ++revision
  const reqSeq = ++fixedPickSeq
  const stopAt = stopSeq
  clearTimeout(timer)
  pending.value = action
  problem.value = ''
  try {
    const result = await (action === 'teach-pick' ? colorSort.teachPick(calibrationId)
      : action === 'preset-pick' ? colorSort.presetPick(calibrationId)
      : colorSort.planPick(calibrationId, token))
    if (disposed || id !== revision || reqSeq !== fixedPickSeq || stopSeq !== stopAt) return null
    const next = await colorSort.status()
    if (disposed || id !== revision || reqSeq !== fixedPickSeq || stopSeq !== stopAt) return null
    apply(next)
    return { result, status: next }
  } catch (e) {
    if (disposed || id !== revision) return null
    if (stopSeq === stopAt) {
      problem.value = e instanceof Error ? e.message : '定点轨迹请求未确认，请检查网关。'
      emit('notify', problem.value, 'err')
    }
    return null
  } finally {
    if (id === revision) {
      pendingPlanningToken = ''
      pending.value = ''
      schedule(activeTask.value ? 300 : 2500)
    }
  }
}

async function preparePick(action: 'teach-pick' | 'preset-pick' | 'plan-pick' | 'preview-pick') {
  const pick = fixedPick.value
  const snapshot = state.value
  if (!pick || !snapshot || setupBlocked.value || !props.active || !live.value) return
  if (action === 'teach-pick' && (!editing.value || !canTeach.value)) return
  if (action === 'preset-pick' && !manual.value) return
  if (action === 'plan-pick' && !pick.taught && !preset.value) return
  if (action === 'preview-pick' && (!pick.ready || !pick.plan_id)) return
  pickPreview.value = undefined
  if (action === 'preview-pick') {
    await send(action, async () => {
      const preview = await colorSort.previewPick()
      if (preview.plan_id !== pick.plan_id || !Array.isArray(preview.frames) || preview.frames.length < 2 ||
          preview.frames.some(frame => !Array.isArray(frame) || frame.length !== 6 || !frame.every(Number.isInteger)) ||
          !Number.isFinite(preview.fps) || preview.fps <= 0) {
        throw new Error('轨迹已变化或预演数据不完整，请重新载入。')
      }
      if (props.active && live.value && !activeTask.value) {
        captureOpen.value = false
        riskPreview.value = undefined
        await nextTick()
        pickPreview.value = preview
      }
      return snapshot
    })
    return
  }
  const outcome = await runFixedAction(action, snapshot.calibration_id)
  if (!outcome) return
  const result = outcome.result
  if (action === 'teach-pick' && result.taught) emit('notify', '已读取抓取位，请重新生成轨迹。', 'ok')
  if (action === 'preset-pick' && result.source === 'preset') emit('notify', '已恢复模型预设抓点。', 'ok')
  if (action === 'plan-pick' && result.ready) emit('notify', '抓放和返程轨迹已生成。', 'ok')
}
const fixedReview = '确认空抓后最多重抓一次。实测夹爪张开后空爪垂直撤离，请核对玉石落点。'
async function acknowledgeEmpty() {
  const id = state.value?.load_id
  if (!id || !state.value?.possible_load || !props.active || !live.value || locked.value) return
  const confirmed = await props.confirmControl(
    '请确认机械臂已停止、玉石已人工取下、夹爪确实空置。此操作只解除本次持物提示，不发运动指令。',
    '确认夹爪已空', '核实中断后的夹爪状态')
  await nextTick()
  if (!confirmed || !props.active || !live.value || locked.value || state.value?.load_id !== id) return
  invalidate()
  await send('confirm-empty', () => colorSort.confirmEmpty(id))
  if (!state.value?.possible_load && !problem.value) emit('notify', '已人工确认空爪，未启动运动。', 'ok')
}
// This permission applies only to the operation confirmed here. It is never saved in the survey.
const foldedNotice=computed(()=>
  saved.value?.table.corner && saved.value.table.fixed_drop
  ? '请确认夹爪空置、托盒不承重、展开路径无障碍。' + (isPrinted(saved.value.table)
    ? '折叠起姿会先单独抬肘，再到高位待命。张爪后将重新识别玉石，按实测姿态规划抓取。'
    : '折叠待命位会先自动张开夹爪，再抬肘、抬肩展开。')
  : '')
async function confirmGrab(
  text:string, label:string, title:string, noticeOverride?:string,
):Promise<GrabConfirmation|null> {
  const previousRound=state.value?.batch?.id
  const loadId=state.value?.load_id
  const controlVersion=state.value?.control_version
  if(!validControlVersion(controlVersion))return null
  const load=!!state.value?.possible_load
  const requiresEmpty=()=>!!state.value?.possible_load && (!collisionOnly.value || !!state.value?.load_jammed)
  const mustConfirmEmpty=requiresEmpty()
  const notice=noticeOverride ?? foldedNotice.value
  const current=()=>props.active&&live.value&&!locked.value&&
    (noticeOverride !== undefined || notice===foldedNotice.value)&&previousRound===state.value?.batch?.id&&
    load===!!state.value?.possible_load&&loadId===state.value?.load_id&&
    controlVersion===state.value?.control_version&&mustConfirmEmpty===requiresEmpty()
  if(mustConfirmEmpty) {
    const resolved=await props.confirmControl(
      '上轮中断时夹爪可能仍夹有玉石。请确认已人工处理，夹爪确实空置，人员已离开运动范围。未确认请取消。',
      '已处理，夹爪空置','请先核对上轮中断')
    await nextTick()
    if(!resolved||!current())return null
  }
  const ok=await props.confirmControl(notice+text,label,title)
  await nextTick()
  if(!ok)return null
  if(!current()){
    problem.value='工位、任务或夹爪状态已变化，请核对后重新确认。'
    return null
  }
  return {
    confirmed_empty: mustConfirmEmpty ? true : undefined,
    load_id: mustConfirmEmpty && loadId ? loadId : undefined,
    control_version: controlVersion,
    allow_folded_open: notice ? true : undefined,
  }
}
async function autoPick() {
  const config = saved.value
  const calibrationId = state.value?.calibration_id
  if (!props.active || !live.value || locked.value || autoReason.value || !config?.table.fixed_drop || !calibrationId) return
  const source = session.value
  const devices = cameras.value
  const chosen = selected.value
  const text = '将重新识别一块' + colors.value[chosen].name + '玉石，预检到 B 点（' + describeDrop(config.table) +
    '）的路径。检查通过后从臂会直接运动，视觉纠偏后抓放。' + fixedReview +
    '请确认夹爪和 B 点空置、路径无障碍、人员已离开运动范围，并准备随时急停。'
  const check = await confirmGrab(text, '确认并开始', '开始一键抓放？')
  if (!check) return
  if (!props.active || !live.value || locked.value || autoReason.value || source !== session.value ||
      devices !== cameras.value || chosen !== selected.value || !saved.value?.table.fixed_drop ||
      calibrationId !== state.value?.calibration_id) {
    problem.value = '标定、目标或控制状态已变化，请核对后重新确认。'
    return
  }
  invalidate()
  await send('auto', () => colorSort.auto(chosen, calibrationId, check))
}
async function runBatch(resume = false){
  const id=state.value?.calibration_id
  const model=state.value?.seg_model_id
  const wrist=wristModel.value
  const previous = resume ? resumable.value : undefined
  const blocked = () => resume ? scanReason.value || controlReason.value || !resumable.value : autoReason.value
  if(!id||!contest.value||!props.active||!live.value||locked.value||blocked()||!saved.value)return
  const source=session.value
  const devices=cameras.value
  const selection = previous ? previous.items.map(item => item.color) : chosen.value.map(d=>d.color)
  const skipped = previous?.items.filter(item => item.state === 'skipped')
    .map(item => colors.value[item.color].name + ' → ' + item.number + ' 号').join('、')
  const summary = previous
    ? '继续上轮，重新识别跳过项（' + skipped + '），保留已完成项。请确认玉石已人工分开、夹爪空置、从臂待命、待处理落点空置'
    : chosen.value.map(d=>colors.value[d.color].name+' → '+d.id+' 号').join('、')
  const order = rankBatch.value ? '在每次抓取前按可抓数量和夹爪净距重新排序' : '按编号连续运动'
  const instructions = '从臂将'+order+'，每色最多一块，跳过的目标最后复查一次。'+
    '夹爪张开后垂直撤离，请现场核对落盘。请确认' + (previous ? '' : '夹爪和所选落点空置、') +
    '底板与底座未移动、人员已离开运动范围，并准备随时急停。'
  const check=await confirmGrab(summary+'。'+instructions,
    previous ? '已核对，继续本轮' : '确认并开始', previous ? '继续本轮抓放？' : '开始本轮抓放？')
  if(!check)return
  if(!props.active||!live.value||locked.value||blocked()||source!==session.value||
     devices!==cameras.value||id!==state.value?.calibration_id||
      model!==state.value?.seg_model_id || wrist!==wristModel.value ||
     (previous ? previous.id!==resumable.value?.id || JSON.stringify(previous.items)!==JSON.stringify(resumable.value?.items)
       : selection.join()!==chosen.value.map(d=>d.color).join())){
    problem.value='勾选项、工位或控制状态已变化，请重新确认。'
    return
  }
  invalidate()
  await send('auto',()=>colorSort.batch(selection,id,previous ? {...check,confirmed_empty:true} : check,previous?.id,model,wrist))
}
async function runFixedPick() {
  const snapshot = state.value
  const calibrationId = snapshot?.calibration_id
  const slot = greenSlot.value
  if (!props.active || !live.value || locked.value || fixedPickReason.value || !saved.value || !calibrationId || !slot) return
  const stopAt = stopSeq
  const source = session.value
  const devices = cameras.value
  const model = snapshot.seg_model_id
  const wrist = wristModel.value
  let current = snapshot
  let pick = current.fixed_pick
  const planMatches = (p?: FixedPickStatus) =>
    !!p?.available && !!p.ready && !!p.plan_id && (p.number == null || p.number === slot.id)
  if (!planMatches(pick)) {
    const planned = await runFixedAction('plan-pick', calibrationId)
    if (!planned || disposed || stopSeq !== stopAt) return
    current = planned.status
    pick = current.fixed_pick
    const plannedId = planned.result.ready ? planned.result.plan_id : ''
    if (!props.active || !live.value || locked.value || fixedPickReason.value ||
        source !== session.value || devices !== cameras.value ||
        calibrationId !== current.calibration_id || snapshot.control_version !== current.control_version || model !== current.seg_model_id ||
        wrist !== current.wrist_seg_model_id || !plannedId ||
        !planMatches(pick) || pick?.plan_id !== plannedId) {
      problem.value = '工位、轨迹或控制状态已变化，请核对后重试。'
      return
    }
  }
  const readyPick = pick!
  const planId = readyPick.plan_id
  const controlVersion = current.control_version
  if (!validControlVersion(controlVersion)) {
    problem.value = '无法核对控制状态版本，请刷新页面后重试。'
    return
  }
  const confirmSeq = ++fixedPickSeq
  const targetNumber = readyPick.number ?? slot.id
  const table = current.config?.table
  const placeBoard = table && readyPick.place_xy ? onBoard(table, readyPick.place_xy) : null
  const placementDesc = readyPick.source === 'preset' && readyPick.inset_mm
    ? `取料框右下角向左 ${readyPick.inset_mm[0]} mm、向上 ${readyPick.inset_mm[1]} mm` +
      (readyPick.board_xy ? `（板面 ${readyPick.board_xy[0]} / ${readyPick.board_xy[1]} mm）` : '')
    : '已保存的手动示教位置和朝向'
  const placeDesc = `${colors.value.green.name} → ${targetNumber} 号盘心` +
    (placeBoard ? `（板面 ${placeBoard[0]} / ${placeBoard[1]} mm）` : '')
  const metrics = readyPick.duration_s != null
    ? `轨迹预计用时 ${readyPick.duration_s.toFixed(1)} s` +
      (readyPick.min_clearance_mm != null ? `，最小净距 ${readyPick.min_clearance_mm.toFixed(2)} mm` : '') + '。'
    : ''
  const text = `${placeDesc}。${metrics}请确认底板和底座未移位，只放一块${colors.value.green.name}玉石，玉石中心对准${placementDesc}，目标盘留空。` +
    '启动前会读取双摄画面。断流或偏色异常时会停止。底板定位成功后会核对目标盘，发现目标盘占用/缺失/移位/遮挡或障碍物时会停止。' +
    '缺少定位码时无法核对目标盘，仍会告警并按固定坐标执行。未识别到绿玉时也仅告警。' +
    '画面不参与纠偏，放完后自动回待命位。动作完成不代表已确认落盘，请全程目视并人工核对现场与落盘。确认人员已离开运动范围，并准备随时急停。'
  const check = await confirmGrab(
    text,
    '确认并开始',
    `确认测试抓取${colors.value.green.name}？`,
    '请确认从臂在待命位，夹爪空置，托盒不承重，展开和返程通道无障碍。',
  )
  if (!check || disposed || stopSeq !== stopAt || confirmSeq !== fixedPickSeq) return
  if (!props.active || !live.value || locked.value || fixedPickReason.value ||
      source !== session.value || devices !== cameras.value ||
      calibrationId !== state.value?.calibration_id ||
      controlVersion !== state.value?.control_version ||
      model !== state.value?.seg_model_id || wrist !== wristModel.value ||
      planId !== state.value?.fixed_pick?.plan_id || !state.value?.fixed_pick?.ready) {
    problem.value = '工位、轨迹或控制状态已变化，请核对后重新确认。'
    return
  }
  invalidate()
  await send('fixed-pick', () => colorSort.startFixedPick(
    calibrationId, planId, controlVersion, { confirmed_empty: true, allow_folded_open: true }, model, wrist,
  ))
}
async function start() {
  if (!live.value || locked.value || reason.value || !approved.value || phase.value !== 'ready') return
  const expected = plan.value!
  const review = fixed.value ? fixedReview : state.value?.config?.table
    ? '夹爪张开后先垂直抬起，再沿来路方向水平移开，复核落点。'
    : ''
  const action=fixed.value
    ? '从臂将全开夹爪，纠偏后合爪夹取 A 点'+name(target.value!)+'，放至 B 点（'+describeDrop(mappedTable()!)+'）。'
    : '从臂将张开夹爪，移动至' + name(target.value!) + '，进行视觉纠偏、夹取并放入' + name(tray.value!) + '。'
  const text = action + review + '请确认目标框和位置正确，' + (fixed.value?'夹爪和落点空置':'夹爪空置') +
    '、路径无障碍、人员已离开运动范围，并准备随时急停。'
  const check = await confirmGrab(text, '确认抓放', '开始实机分拣？')
  if (!check) return
  if (!props.active || !live.value || locked.value || reason.value || phase.value !== 'ready' || !approved.value ||
      expected.id !== plan.value?.id || Date.now() >= expected.until) {
    problem.value = '方案或控制状态已改变，请重新识别。'
    return
  }
  invalidate()
  await send('start', () => colorSort.start(expected.id, check))
}
function stop() {
  if (!activeTask.value || stopping.value) return
  stopSeq++
  fixedPickSeq++
  if (fixedPlanning.value) {
    const token = pending.value === 'plan-pick' ? pendingPlanningToken : planningToken.value
    pendingPlanningToken = ''
    if (!token) {
      problem.value = '无法核对规划请求，请刷新页面后重试。'
      schedule(0)
      return
    }
    void send('cancel-pick', () => colorSort.cancelPick(token))
    return
  }
  invalidate()
  void send('stop', colorSort.stop)
}
async function toggleCollisionOnly() {
  if (locked.value || !live.value) return
  const next = !collisionOnly.value
  await send('mode', () => colorSort.setMode(next))
  if (!problem.value && collisionOnly.value === next) {
    emit('notify', next ? '已切换为连续运行模式。' : '已切换为严格复核模式。', 'ok')
  }
}
</script>

<template>
  <div v-if="active||mode==='stress'" v-show="active" ref="stage" class="sort" data-testid="color-sort">
    <header>
      <h2>{{ title }}</h2>
      <span v-if="live" role="status" :class="{ok:phase==='completed'&&!checkDelivery,warn:phase==='error'||statusError||checkDelivery}">
        {{ statusError || uncertain ? '状态待确认' : stale ? '待重新识别' : checkDelivery ? '动作完成 · 落盘待核实' : labels[phase] }}
      </span>
      <button v-if="live && state?.config" data-testid="sort-mode-toggle"
              :class="collisionOnly ? 'mode-pill relaxed' : 'mode-pill strict'"
              :disabled="locked"
              :title="collisionOnly ? '当前为连续运行模式；点击切回严格复核' : '当前为严格复核模式；点击切换连续运行模式'"
              @click="toggleCollisionOnly">
        {{ collisionOnly ? '连续运行模式' : '严格复核模式' }}
      </button>
      <span v-else-if="mode==='map'||mode==='simulate'||mode==='stress'" class="ok">仅模拟 · 不连接设备</span>
      <button v-if="captureAvailable" data-testid="sort-auto-capture" :aria-expanded="captureOpen"
              :class="{active:captureOpen}" @click="captureOpen=!captureOpen">
        <Database/>{{captureOpen?'返回画面':'自动采集'}}
        <span v-if="!captureOpen && state?.auto_capture && state.auto_capture!=='off'"
              :class="state.auto_capture==='on'?'ok':'warn'" data-testid="capture-indicator">
          {{state.auto_capture==='on'?'已开':state.auto_capture==='paused'?'暂停':'异常'}}
        </span>
      </button>
      <button v-if="activeTask" class="stop-sort ml-auto" data-testid="sort-stop" :disabled="stopping" @click="stop">
        <Square />{{ fixedPlanning ? (stopping ? '取消中…' : '取消规划') : (stopping ? '停止中…' : '停止分拣') }}
      </button>
      <template v-else-if="!calibrating">
        <button v-if="mode!=='guide'&&(!firstRun||!live)&&(useTable||draftFixed)" data-testid="sort-guide-open" :disabled="locked||toolsLocked" @click="openGuide()"><MapPin/>{{contest?'设置向导':'设置工位'}}</button>
        <button v-if="live&&simple" :aria-expanded="editing" :class="{active:editing}" class="ml-auto" data-testid="sort-advanced" @click="editing=!editing"><Settings2/>高级设置</button>
        <template v-if="mode!=='guide'&&(!live||!simple||editing)">
        <button data-testid="table-setup" class="ml-auto" :class="{active:mode==='table'}" :disabled="toolsLocked" @click="openMode('table')"><Focus/>开放标定</button>
        <button data-testid="table-reach" :class="{active:mode==='map'}" :disabled="toolsLocked" @click="openMode('map')"><MapPin/>可达图</button>
        <button data-testid="table-sim" :class="{active:mode==='simulate'}" :disabled="toolsLocked" @click="openMode('simulate')"><FlaskConical/>离线演练</button>
        <button v-if="stressAvailable" data-testid="table-stress" :class="{active:mode==='stress'}" :disabled="toolsLocked" @click="openMode('stress')"><ChartNoAxesColumn/>压力测试</button>
        <button v-if="live" data-testid="sort-setup" :disabled="locked||toolsLocked" @click="openSetup">灯箱标定</button>
        </template>
        <button v-if="!live" data-testid="table-back" :disabled="toolsLocked" @click="openMode('live')">返回分拣</button>
      </template>
      <button v-if="!panel" :class="{ 'ml-auto': calibrating }" @click="emit('show-panel')"><PanelRightOpen />展开面板</button>
    </header>
    <p v-if="statusError||problem" role="alert" class="warn">{{ problem||statusError }}</p>
    <ColorCalibration v-if="calibrating" :config="state?.config?.table ? null : state?.config ?? null" :pending="!!pending" :disabled="locked"
      @save="save" @close="setup = false; problem = ''" />
    <SortGuide v-else-if="mode==='guide'&&draft" :config="draft" :disabled="locked||fetching" :cameras="cameras"
               @checking="inspecting=$event" @geometry="checkGeometry" @save="save" @advanced="openMode('table')"/>
    <TableSetup v-else-if="mode==='table'&&draft" v-model="draft" :disabled="locked||fetching" :needs-review="draftNeedsReview"
                :cameras="cameras" :geometry-ready="geometryReady" @geometry="checkGeometry"
                @checking="inspecting=$event" @save="save" @layout="changeLayout" @task="changeTask"/>
    <TableReach v-else-if="mode==='map'&&draft" :draft="draft" :saved="saved"/>
    <SortStress v-else-if="mode==='stress'&&draft" :draft="draft" :active="active" :locked="locked" @busy="stressBusy=$event"/>
    <template v-else-if="mode==='simulate'&&draft">
      <SortObservation v-if="simulated" :state="simulated" locked />
      <div v-else class="sim">
        <TableBoard :table="draft.table"/>
        <section>
          <h2>{{ simBusy?'正在模拟抓放…':availableScenarios[scenario] }}</h2>
          <p v-if="simSlot">{{draftColors[simSlot.color].name}} → {{simSlot.id}} 号落点 · 从板左上角向右 / 向下 {{onBoard(draft.table,simSlot.xy).join(' / ')}} mm</p>
          <p v-else-if="draftFixed">定点抓放 · B 点{{ describeDrop(draft.table) }}。按指垫中心定位，接触后停爪保持。</p>
          <p v-if="simulationError" class="warn">{{ simulationError }}</p>
          <p>用合成的底板和双摄图像验证识别、抓取与带载放置。查看每步是否通过，异常时检查停止原因。</p>
          <p>模拟使用本次草稿。实机分拣另用已保存的标定和现场预检结果。</p>
        </section>
      </div>
      <Teleport defer to="#sorting-tools">
        <div class="tool-forms sort-controls">
          <section>
            <h3>演练条件</h3>
            <label>合成场景
              <select v-model="scenario" :disabled="simBusy" aria-label="合成场景">
                <option v-for="(name,key) in availableScenarios" :key="key" :value="key">{{ name }}</option>
              </select>
            </label>
            <p v-if="expectation" class="meta" data-testid="sim-expected">预期 · {{ expectation }}</p>
            <div class="palette">
              <button v-for="(option,key) in draftColors" :key="key" :aria-pressed="simColor===key" :disabled="simBusy||(simSlots.length>0&&!simSlots.some(slot=>slot.color===key))"
                      :class="{ chosen:simColor===key }" @click="simColor=key">
                <i :style="{background:option.swatch}"></i>{{ option.name }}
              </button>
            </div>
            <button class="btn-industrial primary" data-testid="sim-run" :disabled="toolsLocked||!!simulationError" @click="simulate">
              <Play/>{{ simBusy?'演练中…':'开始离线演练' }}
            </button>
            <p class="meta">不调用相机、串口或实机执行接口。模拟结果不用于实机授权。</p>
          </section>
          <section v-if="simulated?.simulation">
            <h3>{{ simulated.phase==='completed'?'演练完成':'演练停止' }}</h3>
            <p v-if="simulated.phase!=='completed'&&simulated.step" class="warn">停止步骤 · {{ simulated.step }}</p>
            <p>{{ simulated.message }}</p>
            <p v-if="draftFixed&&simulated.simulation.destination_xy">{{simSlot?simSlot.id+' 号':'B 点'}} X / Y　{{ simulated.simulation.destination_xy.map(n=>n.toFixed(1)).join(' / ') }} mm</p>
            <template v-if="scenario==='random'">
              <p v-if="simulated.simulation.seed!=null">随机种子 {{ simulated.simulation.seed }}</p>
              <p v-if="simulated.simulation.pick_xy">原石 X / Y　{{ simulated.simulation.pick_xy.map(n=>n.toFixed(1)).join(' / ') }} mm</p>
              <p v-if="simulated.simulation.tray_xy">盘心 X / Y　{{ simulated.simulation.tray_xy.map(n=>n.toFixed(1)).join(' / ') }} mm</p>
            </template>
            <p class="meta">模拟指令帧 {{ simulated.simulation.writes }} · 模拟松爪 {{ simulated.simulation.release_count }} 次</p>
          </section>
        </div>
      </Teleport>
    </template>
    <template v-else>
      <section v-if="reviewRisk" class="risk" data-testid="risk" role="alert">
        <TriangleAlert/>
        <div><strong>模型预检 · {{reviewRisk.step}}</strong>
          <p>{{localized(reviewRisk.first)}} 与 {{localized(reviewRisk.second)}} ·
            {{reviewRisk.distance_mm==null?'间距待确认':reviewRisk.distance_mm<0?'模型重叠 '+(-reviewRisk.distance_mm).toFixed(1)+' mm':'预计间距 '+reviewRisk.distance_mm.toFixed(1)+' mm'}}
          </p>
          <p>{{reviewRisk.message}}</p>
        </div>
        <button v-if="reviewRisk.ticks?.length===6&&!riskPreview" class="ml-auto" data-testid="inspect-risk" @click="pickPreview=undefined; riskPreview=reviewRisk">查看位置</button>
      </section>
      <section v-if="sortWarnings.length" class="sort-warnings" data-testid="sort-warnings" role="status">
        <div class="warn-head">
          <TriangleAlert/>
          <strong>运行警报（{{ sortWarnings.length }} 条 · {{ phase === 'stopped' ? '已停止' : phase === 'error' ? '已中止' : activeTask ? '继续执行中' : '已放行记录' }}）</strong>
          <span class="warn-latest">{{ sortWarnings[sortWarnings.length - 1].message }}</span>
          <button class="ml-auto" @click="warningsOpen = !warningsOpen">{{ warningsOpen ? '收起明细' : '展开明细' }}</button>
        </div>
        <ul v-if="warningsOpen" class="warn-list">
          <li v-for="(w, idx) in sortWarnings.slice().reverse()" :key="idx">
            <time>{{ w.time }}</time>
            <b v-if="w.step">{{ w.step }}</b>
            <span>{{ w.message }}</span>
          </li>
        </ul>
      </section>
      <SortPickPreview v-if="pickPreview&&state?.config?.table&&!activeTask" :preview="pickPreview" :table="state.config.table"
                       :calibration="calibration" :telemetry="telemetry" @close="pickPreview=undefined"/>
      <SortRiskPreview v-else-if="riskPreview&&state?.config?.table" :risk="riskPreview" :table="state.config.table" :calibration="calibration" :telemetry="telemetry" @close="riskPreview=undefined"/>
      <SortAutoCapture v-else-if="captureAvailable&&captureOpen" :readonly="locked" :running="activeTask"
                       @annotate="emit('annotate-auto')"/>
      <SortObservation v-else :state="state" :compact="contest&&!editing" :first-run="firstRun" :yaml="yaml" :stale="stale" :active-task="activeTask" :locked="locked"
                       :open-table="useTable" @setup="useTable ? openGuide() : openSetup()"/>
      <Teleport defer to="#sorting-tools">
        <div class="tool-forms sort-controls">
          <p v-if="state?.possible_load&&!activeTask" class="warn" data-testid="possible-load" role="alert">上轮中断，夹爪可能仍夹有玉石。开始前请确认已人工处理。</p>
          <button v-if="state?.possible_load && state.load_id && !activeTask" data-testid="confirm-empty"
                  class="btn-industrial" :disabled="locked || !live" @click="acknowledgeEmpty">
            人工确认空爪 · 不移动
          </button>
          <button v-if="!activeTask&&state?.config?.table&&activeSheet?.layout!=='r2'" data-testid="open-r2"
                  class="btn-industrial" :disabled="toolsLocked" @click="openR2">
            <MapPin/>当前为{{activeSheet?.label??(state.config.table.corner?' L 形板':'矩形板')}} · {{printSpec(draft?.table)?.layout==='r2'?'继续设置':'载入'}} R2 实体板草稿
          </button>
          <section v-if="firstRun">
            <h3>首次使用</h3>
            <p class="meta">默认使用 {{initialSheet.label}} 实体板（{{initialSheet.width}} × {{initialSheet.depth}} × {{initialSheet.thickness}} mm）。核对双摄和三个印刷落点的颜色，确认后保存工位。</p>
            <button class="btn-industrial primary" data-testid="sort-guide-open" :disabled="locked||toolsLocked" @click="openGuide(initialSheet.layout)">开始 {{initialSheet.label}} 三步设置<ChevronRight/></button>
            <button v-if="initialSheet.layout==='r1'" data-testid="open-r2" class="btn-industrial" :disabled="locked||toolsLocked" @click="openGuide('r2')"><MapPin/>改用 R2 实体板</button>
          </section>
          <section v-if="contest" data-testid="contest">
            <h3>{{activeSheet?activeSheet.label+' 实体板 · ':''}}本轮抓放 <small class="engine" :title="engineTitle">{{ activeSheet ? engineLabel : activeTask ? '按编号执行' : '每种颜色只抓一块' }}</small></h3>
            <label class="choice" v-for="d in slots" :key="d.id" :class="{picked:checked.includes(d.color),running:slotResult(d.id)?.state==='running'}">
              <input type="checkbox" v-model="checked" :value="d.color" :disabled="locked" :data-testid="'check-'+d.color"/>
              <i :style="{background:colors[d.color].swatch}"/>
              <b>{{colors[d.color].name}}</b><span>→ {{d.id}} 号</span>
              <small :class="{ok:slotResult(d.id)?.state==='completed'&&!fixedPickRun,
                warn:(fixedPickRun&&slotResult(d.id)?.state==='completed')||['skipped','deferred','interrupted'].includes(slotResult(d.id)?.state??'')}">{{slotStatus(d.id)}}</small>
              <p v-if="slotResult(d.id)?.reason">{{slotResult(d.id)?.reason}}</p>
            </label>
            <template v-if="!activeTask">
              <template v-if="resumable">
                <p class="warn">请在安全状态下分开贴靠的玉石。继续本轮将保留已放好项，只复查本轮跳过的颜色。</p>
                <button class="btn-industrial primary" data-testid="resume-batch" :disabled="locked||!!scanReason||!!controlReason||!saved" @click="runBatch(true)"><Play/>已分开，继续本轮</button>
              </template>
              <button class="btn-industrial" :class="{primary:!resumable}" data-testid="start-batch" :disabled="locked||!!autoReason||!saved" @click="runBatch()"><Play/>{{resumable?'开始新一轮':'开始抓放'}} · {{chosen.length}} 项</button>
              <p class="meta" data-testid="batch-reason">{{autoReason || batchHint}}</p>
              <button v-if="unsavedFixed&&!needsReview" class="btn-industrial" data-testid="restore-saved" :disabled="toolsLocked" @click="restoreSaved">放弃草稿，恢复已保存设置</button>
              <button v-else-if="controlReason&&!scanReason" class="btn-industrial" @click="emit('control')">前往控制页<ChevronRight/></button>
              <div :class="{ 'quick-actions': showFixedPick }">
                <button class="btn-industrial" :disabled="locked||!!scanReason||!chosen.length" data-testid="only-scan" @click="selected=chosen[0].color;scan()"><Camera/>仅识别{{chosen[0]?colors[chosen[0].color].name:''}} · 不移动</button>
                <button v-if="showFixedPick" class="btn-industrial caution" data-testid="fixed-pick-run"
                        :disabled="locked||!!fixedPickReason" :title="fixedPickTitle" @click="runFixedPick">
                  <Play/>测试抓取{{colors.green.name}}
                </button>
              </div>
              <p v-if="showFixedPick && fixedPickReason && fixedPickReason !== autoReason" class="meta" data-testid="fixed-pick-reason">{{fixedPickReason}}</p>
            </template>
            <template v-else>
              <strong role="status" data-testid="sort-progress">{{taskProgress}}</strong>
              <p class="meta">换页后仍在执行。停止后不会自动松爪或回位。</p>
            </template>
          </section>
          <details v-if="contest&&fixedPick&&editing" v-show="!activeTask" class="pick-setup" data-testid="pick-setup">
            <summary>定点兜底 · 轨迹预演与示教（{{preset?'模型预设':'手动示教'}}）</summary>
            <section>
              <div v-if="pickPosition" class="pick-position" data-testid="pick-position">
                <svg :viewBox="`-3 -3 ${pickPosition.width+6} ${pickPosition.height+6}`" role="img" aria-label="取料框内玉石中心位置">
                  <rect :width="pickPosition.width" :height="pickPosition.height" rx="4" fill="#162b2c" stroke="currentColor" stroke-width="2"/>
                  <path :d="`M ${pickPosition.width} ${pickPosition.y} H ${pickPosition.x} V ${pickPosition.height}`" stroke="currentColor" stroke-width="2" stroke-dasharray="4 3" fill="none"/>
                  <circle :cx="pickPosition.x" :cy="pickPosition.y" r="8" fill="currentColor"/>
                </svg>
                <p><b>玉石中心</b><br/>{{pickPosition.placement}}</p>
              </div>
              <p v-else-if="fixedPick.taught" class="meta">请按已保存的示教位置和朝向摆好玉石。</p>
              <p v-else-if="fixedPick.reason" class="warn">{{fixedPick.reason}}</p>
              <div v-if="fixedPick.board_xy" class="pick-board" data-testid="pick-board-xy">
                <p>从底板左上角测量</p>
                <p><b>玉石中心</b> 向右 {{fixedPick.board_xy[0]}} mm、向下 {{fixedPick.board_xy[1]}} mm</p>
                <p v-if="boardPlace && fixedPick.number"><b>{{fixedPick.number}} 号盘心</b> 向右 {{boardPlace[0]}} mm、向下 {{boardPlace[1]}} mm</p>
              </div>
              <button v-if="manual" class="btn-industrial" data-testid="preset-pick" :disabled="setupBlocked" @click="preparePick('preset-pick')">
                <MapPin/>恢复模型预设抓点
              </button>
              <div class="pick-actions">
                <button class="btn-industrial" :class="{primary:!fixedPick.ready}" data-testid="plan-pick" :disabled="setupBlocked||!planningToken||(!fixedPick.taught&&!preset)" @click="preparePick('plan-pick')">
                  <Route/>{{fixedPick.ready?'重新生成':'生成轨迹'}}
                </button>
                <button class="btn-industrial" data-testid="preview-pick" :disabled="setupBlocked||!fixedPick.ready||!fixedPick.plan_id" @click="preparePick('preview-pick')">
                  <Play/>3D 预演
                </button>
              </div>
              <p v-if="fixedPick.ready&&fixedPick.duration_s!=null" class="meta">
                预计用时 {{fixedPick.duration_s.toFixed(1)}} s
                <template v-if="fixedPick.min_clearance_mm!=null"> · 最小净距 {{fixedPick.min_clearance_mm.toFixed(2)}} mm</template>
              </p>
              <p v-else class="meta">规划和预演不会移动从臂，离线可用。</p>
              <h4>手动示教抓点（可选）</h4>
              <p class="meta">将空爪竖直对准{{colors.green.name}}玉石正上方。示教只记录抓点，下降高度取已保存的工位设置。</p>
              <p class="meta" v-if="state?.config">垂直偏差 ≤ 15°，J5 对准 {{state.config.roll_tick}} ± 20 ticks，指尖高度在板面至 {{state.config.transit_z}} mm 之间。</p>
              <p v-if="!canTeach" class="meta">读取抓取位需要从臂空闲、电脑控制且反馈正常。</p>
              <button class="btn-industrial" data-testid="teach-pick" :disabled="setupBlocked||!canTeach" @click="preparePick('teach-pick')">
                <MapPin/>{{pending==='teach-pick'?'正在读取…':fixedPick.taught?'用当前姿态更新抓取位':'读取当前姿态为抓取位'}}
              </button>
              <div v-if="fixedPick.pick_xy" class="pick-coord"><span>抓点 · 机器人 X / Y</span><b>{{pointLabel(fixedPick.pick_xy)}}</b></div>
              <div v-if="fixedPick.place_xy" class="pick-coord"><span>{{fixedPick.number}} 号 · 机器人 X / Y</span><b>{{pointLabel(fixedPick.place_xy)}}</b></div>
            </section>
          </details>
          <section v-if="!simple||(editing&&!activeTask)">
            <button v-if="!activeTask && useTable" class="btn-industrial" data-testid="sort-jade" @click="emit('train-jade')">
              玉石识别 · YOLO 训练与部署<ChevronRight/>
            </button>
            <button v-if="!activeTask&&!contest" class="btn-industrial" data-testid="fixed-setup" :disabled="toolsLocked" @click="openMode('table',true)">
              <MapPin />{{ needsReview?'复核定点标定':fixed?'调整 B 点':draftFixed?'继续设置定点抓放':'定点抓放 A → B' }}
            </button>
            <p v-if="needsReview" class="warn" role="status" data-testid="survey-review">
              {{ activeSheet?'请复核 '+activeSheet.label+' 工位、相机和抓放参数后保存。':'旧示例参数已替换为实测九码和全局摄像头内参草稿，请核对后保存。原标定文件未改动。' }}
            </p>
            <p v-else-if="fixed&&saved&&!contest" class="meta" data-testid="saved-drop">
              已保存 B 点{{ describeDrop(saved.table) }}。<template v-if="!activeTask">开始前请确认落点空置。</template>
            </p>
            <button v-if="unsavedFixed&&!needsReview&&!activeTask&&!contest" :disabled="toolsLocked" data-testid="restore-saved" @click="restoreSaved">放弃草稿，恢复已保存设置</button>
            <h3>{{contest?'单步控制':'目标颜色'}} <small>{{ fixed?'识别 A 点，放到指定 B 点':'只抓一块，放入同色盘' }}</small></h3>
            <div class="palette">
              <button v-for="(option, key) in colors" v-show="!contest||slots.some(s=>s.color===key)" :key="key" :aria-pressed="selected === key" :disabled="locked"
                :class="{ chosen: selected === key }" @click="selected = key">
                <i :style="{ background: option.swatch }"></i>{{ option.name }}
              </button>
            </div>
            <template v-if="!activeTask">
              <template v-if="fixed&&!contest">
                <button class="btn-industrial caution" data-testid="sort-auto"
                        :disabled="locked || !!autoReason || !saved" @click="autoPick">
                  <Play />一键抓放
                </button>
                <p class="meta" data-testid="auto-reason">{{ autoReason || '自动识别、预检和抓放。夹爪张开后垂直撤离，请核对玉石落点。' }}</p>
                <h3>分步操作 <small>先查看目标与路径</small></h3>
              </template>
              <button class="btn-industrial" data-testid="sort-scan" :disabled="locked || !!scanReason" @click="scan">
                <Camera />{{ pending === 'scan' ? '正在识别…' : '识别' + colors[selected].name + (fixed?'玉石并标出落点':'玉石和盘子') }}
              </button>
              <p v-if="reason && (!fixed || reason !== autoReason)" class="meta">{{ reason }}</p>
              <template v-if="phase === 'ready' && approved && remaining">
                <p class="meta">核对目标和路径后再执行。方案剩余 {{ remaining }} 秒。</p>
                <button class="btn-industrial caution" data-testid="sort-start" :disabled="locked || !!reason" @click="start">
                  <Play />执行一次抓放
                </button>
              </template>
              <button v-else class="btn-industrial primary" data-testid="sort-plan"
                  :disabled="locked || !!reason || phase !== 'scanned'" @click="preview">
                <Route />预检抓放路径
              </button>
              <p class="meta">识别和预检不移动从臂。目标、相机或{{ fixed?'落点变化':'盘子移动' }}后请重新识别。</p>
            </template>
            <template v-else>
              <strong role="status" data-testid="sort-progress">{{ taskProgress }}</strong>
              <p class="warn">切换页面不会停止任务。停止后不自动松爪或回位，有危险请用顶栏急停。</p>
            </template>
          </section>
          <section v-if="state?.config&&(!contest||editing)">
            <h3>{{ activeSheet?activeSheet.label+' 实体板 · U 型卡口':state.config.table?.corner?'左上角 L 形缺口':state.config.table?'开放桌面':'灯箱双摄' }} <small>全局 {{ yaml.front_cam }} · 夹爪 {{ yaml.wrist_cam }}</small></h3>
            <p class="meta">抓取 Z {{ state.config.pick_z }} · 松爪 Z {{ state.config.place_z }} · 搬运 Z {{ state.config.transit_z }} mm</p>
          </section>
        </div>
      </Teleport>
    </template>
  </div>
  <div v-else-if="activeTask" class="sort-banner">
    <button @click="emit('show-sorting')">分拣 · {{ taskProgress }}　查看任务</button>
    <button class="stop-sort" data-testid="sort-stop" :disabled="pending === 'stop'" @click="stop"><Square />停止分拣</button>
  </div>
</template>

<style scoped>
.sort {
  height: 100%; overflow: auto; padding: 12px clamp(12px,1.4vw,24px);
  display: flex; flex-direction: column; gap: 10px; color: #d9e1ee;
}
.sort header, .sort-banner {
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
}
.sort header { position: sticky; top: 0; z-index: 1; background: var(--bg); }
.sort h2 { font-size: 18px; font-weight: 600; }
.sort header span { font-size: 13px; }
.sort header button { background: var(--hover); font-size: 13px; }
.sort-banner {
  position: absolute; top: 12px; left: 50%; transform: translateX(-50%); z-index: 20;
  padding: 6px; background: #172a42; border: 1px solid #3e6a9b; border-radius: 7px;
}
.sort header button.stop-sort, .sort-banner .stop-sort { color: #fff; background: #a24a20; }
.sort header button.active { color:#9dc8ff; background:#1e3659; }
.sim { display:grid; flex:1; gap:24px; grid-template-columns: minmax(0,1.7fr) minmax(210px,1fr); align-items:center; min-height:296px; }
.sim > svg { min-height:0; width:100%; height:100%; }
.sim section { display:grid; gap:14px; font-size:14px; line-height:1.75; }
.sim section p { color:var(--muted); }
.sort-controls section { gap: 10px; }
.sort-controls .engine { display: inline-block; }
.sort-controls p { line-height: 1.5; font-size: 13px; }
.pick-position { display:flex; align-items:center; gap:12px }
.pick-position svg { flex:0 0 72px; height:74px; color:#7ad8c1 }
.pick-position b { color:#9de8d2 }
.pick-board { color:var(--muted); font-variant-numeric:tabular-nums }
.pick-board b { display:inline-block; width:68px; color:#d4e6ff; font-weight:500 }
.pick-actions { display:grid; grid-template-columns:1fr 1fr; gap:8px }
.quick-actions { display:grid; grid-template-columns:minmax(0,1.3fr) minmax(0,1fr); gap:8px }
.quick-actions .btn-industrial { padding:0 6px }
.pick-setup summary { cursor:pointer; padding:14px 0; color:#d4e6ff; font-size:14px; font-weight:600 }
.pick-setup section { padding-top:0 }
.pick-setup h4 { margin-top:6px; font-size:13px; font-weight:600; color:#d4e6ff }
.pick-setup section .pick-coord { display:flex; justify-content:space-between; gap:8px; font-size:13px }
.pick-setup section .pick-coord b { font-variant-numeric:tabular-nums }
.palette { display: grid; grid-template-columns: repeat(3,1fr); gap: 6px; }
.palette button { border: 1px solid var(--line); font-size: 13px; }
.palette button.chosen { background: #1c3151; border-color: #5c99f8; color: #ebf2ff; }
.palette i { width: 10px; height: 10px; border-radius: 50%; }
.risk {display:flex;align-items:center;gap:12px;background:#422f1e;border:1px solid #81582e;padding:10px 14px;border-radius:8px;font-size:13px;color:#ffda9a;line-height:1.55}
.risk button {background:#7c4b22;white-space:nowrap}
.mode-pill { border-radius: 999px; padding: 3px 10px; font-size: 12px; font-weight: 600; border: 1px solid var(--line); }
.mode-pill.relaxed { background: #1c362e; border-color: #368067; color: #9ce6c8; }
.mode-pill.strict { background: #262c38; border-color: #4f5c73; color: #c4d0e4; }
.sort-warnings { background: #2b2619; border: 1px solid #6b582c; border-radius: 8px; padding: 8px 12px; font-size: 12.5px; color: #efd69c; display: flex; flex-direction: column; gap: 6px; }
.sort-warnings .warn-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.sort-warnings .warn-latest { color: #d6c294; overflow: hidden; text-overflow: ellipsis; max-width: 55ch; white-space: nowrap; }
.sort-warnings button { background: #4a3d1f; color: #f6e1ad; font-size: 12px; padding: 2px 8px; }
.sort-warnings .warn-list { margin: 0; padding: 4px 0 0 0; list-style: none; display: flex; flex-direction: column; gap: 4px; max-height: 160px; overflow: auto; border-top: 1px solid rgba(255,220,150,0.16); }
.sort-warnings .warn-list li { display: flex; gap: 8px; align-items: baseline; line-height: 1.4; }
.sort-warnings .warn-list time { color: #9f9273; font-family: monospace; font-size: 11.5px; }
.sort-warnings .warn-list b { color: #f6d586; font-weight: 600; white-space: nowrap; }
.sort-controls label.choice:not(.field) {display:grid; grid-template-columns:16px 10px max-content 1fr auto; gap:8px;align-items:center;padding:12px 10px;border:1px solid var(--line);border-radius:8px;cursor:pointer;background:#181e27}
.choice.picked {background:#1a293a;border-color:#385777}
.choice.running {border-color:#67a0f1}
.choice b {font-size:14px;color:#e7eefb}
.choice small {font-size:12px}
.choice p {grid-column:2/-1;color:#efc791}
.choice i {display:block;border-radius:50%;height:10px;width:10px}
.choice input {accent-color:#418aef}
.sort-controls [data-testid="start-batch"] {min-height:43px;font-size:15px;font-weight:600;margin-top:5px}
</style>
