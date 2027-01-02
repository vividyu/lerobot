import { isPrinted, type PrintedLayout } from '../utils/tableLayout'
import type { CameraName } from '../types/studio'
import { requestJson } from './studioApi'

export const colors = {
  green: { name: '绿色', swatch: '#51d6a0' },
  red: { name: '红色', swatch: '#ff7979' },
  brown: { name: '棕色', swatch: '#cd925f' },
  blue: { name: '蓝色', swatch: '#669fff' },
  yellow: { name: '黄色', swatch: '#f5c24e' },
  white: { name: '白色', swatch: '#eef1f7' },
} as const
export type Color = keyof typeof colors
// The printed boards keep the original wire IDs and numbered destinations.
export const contestColors = {
  green: { name: '浅绿', swatch: '#9bdbaa' },
  red: { name: '玫紫', swatch: '#dc73af' },
  brown: { name: '乳白', swatch: '#fff1cd' },
} as const
const taupeColors = { ...contestColors, brown: { name: '灰棕', swatch: '#b19a87' } } as const
const contestPalette = { ...colors, ...contestColors }
const taupePalette = { ...colors, ...taupeColors }
export const usesContestStones = (table?: TableConfig | null) =>
  isPrinted(table) && table?.contest_stones === true
export const contestColorsFor = (table: TableConfig) =>
  table.contest_third === 'taupe' ? taupeColors : contestColors
export function colorsFor(table?: TableConfig | null) {
  if (!usesContestStones(table)) return colors
  return table?.contest_third === 'taupe' ? taupePalette : contestPalette
}
export function wristScope(picks?: Color[] | null, table?: TableConfig | null) {
  const palette = colorsFor(table)
  return picks?.length ? picks.map(color => palette[color]?.name ?? color).join('、') + '预抓' : '腕摄'
}
export type SceneType = 'lightbox' | 'open_table'
type Plane = 'pick' | 'place'
interface PlaneDraft {
  points: number[][]
  error_mm: number
  note?: string
}

export const contexts = {
  front_pick: '全景取料', front_place: '全景放盘', wrist_pick: '夹爪取料', wrist_place: '夹爪放置',
} as const
export const scenarios = {
  normal: '正常抓放', random: '随机摆放', shift: '全景偏移', dark: '光照不足', occluded: '标记遮挡', slip: '带载滑移',
  loaded: '提起时遮住原位', sticky: '松爪后未落盘', outside: '玉石落在盘外', rim: '玉石压住盘沿', covered: '盘面被遮挡',
} as const
export type Scenario = keyof typeof scenarios | 'occupied' | 'miss_once' | 'empty' | 'blocked' | 'unfold' | 'angle'
export type Context = keyof typeof contexts
export type Optics = { center: number[]; matrix: number[][] }
export interface LightingProfile {
  gray_roi: number[]
  gray_board_mm?: number[]
  board_neutral?: boolean
  target_gray: number
  gain_bgr: number[]
  max_clip_pct: number
  min_sharpness: number
  max_cast_pct: number
  color_samples?: Partial<Record<Color, number[]>>
}
export interface NumberedDrop {
  id: number
  color: Color
  xy: number[]
  tray_radius_mm?: number
  inner_radius_mm?: number
  bottom_radius_mm?: number
  rim_height_mm?: number
  floor_height_mm?: number
  max_drop_mm?: number
}
export interface BatchItem {
  color: Color
  number: number
  state: 'pending' | 'running' | 'deferred' | 'completed' | 'skipped' | 'interrupted'
  rechecks: number
  reason: string
  delivery_status?: '' | 'confirmed' | 'unverified' | 'empty_grip'
  landed_source?: '' | 'wrist' | 'planned'
}
export interface SortRisk {
  objects?: {name:string;xyz:number[];radius_mm:number;height_mm:number}[]
  resolved?: boolean
  step: string
  first: string
  second: string
  ticks: number[]
  first_xyz?: number[] | null
  second_xyz?: number[] | null
  distance_mm: number | null
  message: string
}
export interface TableConfig {
  board_model?: 'u_r1' | 'u_r2'
  contest_stones?: boolean
  contest_third?: 'taupe'
  colored_trays?: boolean
  destinations?: NumberedDrop[]
  surveyed: boolean
  trial_markers?: boolean
  unfold?: { left_mm:number; height_mm:number }
  // Optional upper-left cut-out, dimensions in mm from the board's outer corner.
  corner?: { width_mm:number; depth_mm:number; surface_z_mm:number }
  board_bounds: number[]
  pick_bounds: number[]
  place_bounds: number[]
  // Coordinates are in the robot frame. Absence keeps the saved tray workflow.
  fixed_drop?: { xy:number[] }
  stone_radius_mm: number
  tray_radius_mm: number
  inner_radius_mm: number
  bottom_radius_mm?: number
  stone_height_mm: number
  rim_height_mm: number
  floor_height_mm?: number
  max_drop_mm?: number
  uncertainty_mm: number
  obstacles: number[][]
  start_ticks: number[]
  reserve_mm: number
  release: { hover: Optics; lower: Optics; yaw_deg: number; max_step_mm: number; max_total_mm: number; tolerance_mm: number; max_steps: number; external?:object|null }
  camera: { fx: number; fy: number; cx: number; cy: number; dist: number[]; wide_left?: boolean }
  marker_xy: number[][]
  marker_corners?: number[][][]|null
  marker_size_mm: number
  board_tol_mm: number
  drift_tol_mm: number
  profiles: Record<Context, LightingProfile>
  camera_controls: Record<CameraName, Partial<Record<'exposure'|'gain'|'white_balance'|'focus', number>>>
}
export interface BoardCheck {
  preview?: { scale:number; origin:number[] }
  ids: number[]
  fit_ids: number[]
  rms_px?: number
  camera_mm?: number[]
  samples?: { used: number; total: number }
  fit_errors_mm?: Record<string, number>
  fit_limit_mm?: number
  errors_mm: Record<string, number>
  max_error_mm: number
  drift_mm?: number
}
export interface Quality {
  context: Context
  ok: boolean
  reason: string
  gray_bgr: number[]
  gray_quad_uv?: number[][]
  reference_source?: string
  gray_valid_count?: number
  gray_total_count?: number
  // Only a few representative outlines, never the total number used for calibration.
  gray_regions?: {quad_uv:number[][]; ok:boolean; reason?:string}[]
  corrected_gray_bgr: number[]
  gain_bgr: number[]
  clip_pct: number
  sharpness: number
  cast_pct: number
  sample_colors?: Partial<Record<Color, {ok: boolean; hsv:number[]; coverage_pct:number}>>
}
interface LightZone {
  ok: boolean
  reason: string
  gain_bgr: number[]
  coverage_pct?: number
  clip_pct?: number
  patches?: number
}
interface FrontQuality extends Partial<Record<Context, Quality>> {
  segmentation?: {model_id: string; stable_frames: number; instances: number; unknown: number; obstacles?: number; elapsed_ms: number}
  seg_light?: {ok: boolean; reason: string; zones: Record<string, LightZone>}
}
export function qualityReadings(report?: Quality | FrontQuality): Quality[] {
  if (!report) return []
  if ('context' in report) return [report]
  return (Object.keys(contexts) as Context[]).flatMap(key => report[key] ?? [])
}
export interface TableCheck {
  geometry_ok?: boolean
  geometry_error?: string
  lighting_ok?: boolean
  lighting_warnings?: string[]
  all_slots?: {id: number; xy: number[]; uv: number[]; state: string}[]
  simulated?: boolean
  board?: BoardCheck
  quality?: Quality | FrontQuality
  controls?: { mode: string; values: Record<string, number> }
  image: string
  raw_image?: string
}

// Only a live, registered board can approve a station. Colour quality is
// reported separately and re-evaluated from fresh frames before each pick.
export function liveBoardReady(report?: TableCheck): boolean {
  return !!report?.board && !!report.image && report.simulated === false &&
    report.geometry_ok !== false && !report.geometry_error
}

export function lightingIssues(report: TableCheck): string[] {
  const messages = report.lighting_warnings?.filter(Boolean) ?? []
  if (messages.length) return [...new Set(messages)]
  const readings = qualityReadings(report.quality).filter(q => !q.ok)
  if (readings.length) return readings.map(q => q.reason || contexts[q.context]+'校色未通过')
  return report.lighting_ok === false ? ['未通过照明校色检查'] : []
}

export function showRawFirst(report: TableCheck): boolean {
  return Boolean(report.raw_image && (report.geometry_error || report.geometry_ok === false ||
    lightingIssues(report).length > 0))
}
export interface Combination {
  pick: number[]; place: number[]; ok: boolean; min_mm: number | null; reason: string
}
export interface Reach {
  id: string
  phase: 'running'|'completed'|'error'|'stopped'
  total: number
  results: Combination[]
  message: string
}

export interface GraspProfile {
  roll_tick: number
  hold_box: number[]
  verified: boolean
}
export interface GraspPlan {
  roll_tick: number
  angle_deg: number
  width_mm: number
  clearance_mm: number
  offset_mm?: number[]
  point_count?: number
  candidates: { roll_tick: number; reason: string; width_mm?: number; clearance_mm?: number; neighbor_mm?: number }[]
}

export interface SortWarning {
  time: string
  step: string
  code: string
  message: string
  color?: string | null
  number?: number | null
}
export interface SortConfig {
  table?: TableConfig
  pick: number[][]
  place: number[][]
  wrist: { center: number[]; contact_center?: number[]; matrix: number[][]; yaw_deg: number; hold_box: number[] }
  pick_z: number
  place_z: number
  hover_mm: number
  transit_z: number
  open_tick: number
  close_tick: number
  roll_tick: number
  grasp_profiles?: GraspProfile[]
  adaptive_pick?: boolean
  collision_only_mode?: boolean
}
export type OpenConfig = SortConfig & { table:TableConfig }

export interface SceneItem {
  kind: 'stone' | 'tray'
  color: Color | 'obstacle' | 'unknown'
  unverified?: boolean
  outline_uv?: [number, number][]
  outline_mm?: [number, number][]
  uv: [number, number]
  xy: [number, number]
  radius_mm: number
  box: [number, number, number, number]
}

// Only a verified colour can be selected as a pick or placement target.
export interface SortItem extends SceneItem {
  color: Color
}

export interface FixedDestination extends Omit<SortItem, 'color'|'kind'> {
  kind: 'fixed'
  outer_radius_mm: number
}

export interface SortLeg {
  kind: 'orient' | 'level' | 'vertical' | 'jaw' | 'direct'
  start: number
  end: number
  from_xyz: number[]
  to_xyz: number[]
  sample_gap_mm?: number
  nearest?: string[]
}

export interface SortPath {
  step: string
  legs?: SortLeg[]
  measured_xyz_mm?: number[]
}

export interface FixedPickStatus {
  available: boolean
  source?: 'preset' | 'taught'
  board_xy?: [number, number] | null
  inset_mm?: [number, number] | null
  taught: boolean
  ready: boolean
  planning?: boolean
  planning_token?: string
  reason: string
  plan_id: string
  pick_xy?: number[] | null
  place_xy?: number[] | null
  number?: number | null
  duration_s?: number | null
  min_clearance_mm?: number | null
}

export interface FixedPickPreview {
  plan_id: string
  frames: number[][]
  fps: number
}

export interface SortState extends TableCheck {
  fixed_pick?: FixedPickStatus
  path_summary?: SortPath[] | null
  motion_feedback?: SortPath[] | null
  auto_capture?: 'off'|'on'|'warning'|'paused'
  grasp_plan?: GraspPlan | null
  order_plan?: {
    order: number[]
    reason: string
    feasible_count?: number
    steps?: {number: number; feasible: boolean; stone_xy?: number[]; gap_mm: number|null}[]
  } | null
  seg_model_id?: string
  wrist_seg_model_id?: string
  wrist_pick_colors?: Color[] | null
  scene_type?: SceneType
  needs_review?: boolean
  review_reason?: string
  possible_load?: boolean
  load_jammed?: boolean
  load_id?: string
  phase: 'idle' | 'scanned' | 'planning' | 'ready' | 'running' | 'completed' | 'stopped' | 'error'
  auto_run?: boolean
  fixed_pick_run?: boolean
  control_version?: number
  batch?: {id: string; items: BatchItem[]; current: number | null; can_resume?: boolean} | null
  risk?: SortRisk | null
  contact?: { target: number; actual: number; hold: number } | null
  recovery_count?: number
  recovery_message?: string
  warnings?: SortWarning[]
  collision_only_mode?: boolean
  message: string
  config: SortConfig | null
  calibration_id: string
  color: Color | ''
  scan_id: string
  plan_id: string
  scene: {
    stone: SortItem | null
    tray: SortItem | null
    destination?: FixedDestination | null
    items: SceneItem[]
    reason: string
    occlusion_note?: string
    lighting_artifacts?: { kind: 'glare' | 'shadow'; box: [number, number, number, number] }[]
  } | null
  wrist_image: string
  wrist_contact_uv?: number[] | null
  wrist_servo?: {
    stage: string
    state: 'observing' | 'retry' | 'correcting' | 'aligned' | 'blocked'
    message: string
    aim_uv?: [number, number] | null
    z_mm?: number
    target_z_mm?: number
    compensation_ticks?: [number, number]
    error_mm?: number
    delta_mm?: number[]
    attempt?: number
  } | null
  wrist_quality?: Quality
  verification?: {
    source?: 'wrist' | 'fast_direct' | 'fixed_pick'
    jaw_open?: boolean
    tray_frames?: number
    cleared: boolean
    landed_xy?: number[]
    landed_source?: 'wrist' | 'planned'
    delivery_status?: 'confirmed' | 'unverified' | 'empty_grip'
  }
  alignment?: { error_mm: number; delta:number[]; stone_uv:number[]; tray_uv:number[]; stage:string; margin_mm?:number }
  drop_corrections?: number[][]
  expires_in_ms?: number
  simulated?: boolean
  initial?: { image: string; scene: SortState['scene'] }
  simulation?: {
    pick_error_mm?: number|null
    pick_eccentricity_mm?: number|null
    writes: number
    release_error_mm: number|null
    release_count:number
    seed?: number|null
    pick_xy?:number[]
    tray_xy?:number[]|null
    destination_xy?:number[]
  }
  mask_image?: string
  steps: string[]
  corrections: number[][]
  step: string
}

export const autoCaptureEvents = {
  round_start:'每轮开始', before_pick:'抓取前', after_pick:'抓取后',
  wrist:'夹爪相机', failure:'异常留样',
} as const
export interface AutoCaptureSettings extends Record<keyof typeof autoCaptureEvents,boolean> {
  enabled:boolean
  deduplicate:boolean
  to_yolo:boolean
  session:string
}
export interface AutoCaptureStatus {
  settings:AutoCaptureSettings
  root:string
  day:string
  active_session:string
  today:{front:number;wrist:number;duplicates:number;pending:number;dropped:number;failures:number}
  queued:number
  paused:boolean
  last_error:string
}

export const stressScenes = {
  mixed:'混合场景', normal:'正常', shadow:'阴影', shift:'机位偏移', near:'近邻', combined:'叠加',
} as const
export type StressScene = keyof typeof stressScenes
export type StressMode = 'screen'|'full'
export interface StressRequest {
  config: OpenConfig
  mode: StressMode
  scenario: StressScene
  seed: number
  rounds: number
}
export interface StressStats {
  rounds: number
  passed: number
  first_ok: number
  attempts: number
  retries: number
  unavailable: number
  assistance: number
  recognized: number
  stones: number
  mean_ms: number
}
export interface StressRow {
  seed: number
  scenario: Exclude<StressScene,'mixed'>
  passed: boolean
  recognized: number
  completed: number
  attempts: number
  first_ok: number
  retries: number
  unavailable: boolean
  ms: number
  reason: string
  order: number[]
  shift_px?: number[]
  shadow_strength?: number
  stones: {color: string;xy: number[];angle_deg: number;width_mm?: number}[]
}
export interface StressReport {
  id: string
  phase: 'running'|'completed'|'stopped'|'error'
  message: string
  simulated: true
  mode: StressMode
  scenario: StressScene
  seed: number
  total: number
  done: number
  elapsed_ms: number
  stats: StressStats
  groups: Partial<Record<StressRow['scenario'],StressStats>>
  results: StressRow[]
}

const root = '/api/color-sort'
function post<T = SortState>(path: string, body: object, ms = 12000): Promise<T> {
  return requestJson<T>(root + path, { method: 'POST', body: JSON.stringify(body), signal: AbortSignal.timeout(ms) })
}

export interface GrabConfirmation {
  confirmed_empty?: true
  load_id?: string
  control_version: number
  allow_folded_open?: true
}

export const colorSort = {
  autoCapture: () => requestJson<AutoCaptureStatus>(root+'/auto-capture',{cache:'no-store',signal:AbortSignal.timeout(5000)}),
  setAutoCapture: (settings:AutoCaptureSettings) => post<AutoCaptureStatus>('/auto-capture',settings),
  openAutoCapture: () => post<AutoCaptureStatus>('/auto-capture/open',{}),
  printedTemplate: (layout:PrintedLayout) => requestJson<OpenConfig>(root+'/template?layout='+layout+'&fixed=true',
    {cache:'no-store',signal:AbortSignal.timeout(5000)}),
  printedSavedLayout: (layout:PrintedLayout) => requestJson<{config:OpenConfig|null;needs_review?:boolean}>(
    root+'/saved-layout?layout='+layout+'&fixed=true', {cache:'no-store',signal:AbortSignal.timeout(5000)}),
  template: (corner=false, fixed=false) => requestJson<OpenConfig>(
    root+'/template?layout='+(corner?'corner':'rect')+(fixed?'&fixed=true':''), {
    cache:'no-store', signal:AbortSignal.timeout(5000),
  }),
  savedLayout: (corner:boolean, fixed:boolean) => requestJson<{config:OpenConfig|null;needs_review?:boolean}>(
    root+'/saved-layout?layout='+(corner?'corner':'rect')+'&fixed='+fixed,
    {cache:'no-store',signal:AbortSignal.timeout(5000)},
  ),
  board: (config:OpenConfig, simulate:boolean) => post<TableCheck>('/board/check', {config,simulate}, 15000),
  light: (config:OpenConfig, simulate:boolean, context:Context) => post<TableCheck>('/lighting/check',{config,simulate,context}),
  simulate: (config:OpenConfig, color:Color, scenario:Scenario) => post<SortState>('/simulate',{config,color,scenario},30000),
  stress: (payload:StressRequest) => post<StressReport>('/stress',payload,30000),
  currentStress: () => requestJson<{job:StressReport|null;config?:OpenConfig}>(root+'/stress',
    {cache:'no-store',signal:AbortSignal.timeout(3000)}),
  stressStatus: (id:string) => requestJson<StressReport>(root+'/stress/'+encodeURIComponent(id), {cache:'no-store',signal:AbortSignal.timeout(8000)}),
  stressStop: (id:string) => post<StressReport>('/stress/'+encodeURIComponent(id)+'/stop',{}),
  reach: (config:OpenConfig, step_mm:number, simulate:boolean) => post<Reach>('/reachability/build',{config,step_mm,simulate}),
  reachStatus: (id:string) => requestJson<Reach>(root+'/reachability/'+encodeURIComponent(id), {cache:'no-store',signal:AbortSignal.timeout(8000)}),
  reachCancel: (id:string) => post<Reach>('/reachability/'+encodeURIComponent(id)+'/cancel',{}),
  status: () => requestJson<SortState>(root + '/status', { cache: 'no-store', signal: AbortSignal.timeout(5000) }),
  teachPick: (calibration_id: string) => post<FixedPickStatus>('/fixed/teach', { calibration_id }),
  presetPick: (calibration_id: string) => post<FixedPickStatus>('/fixed/preset', { calibration_id }),
  planPick: (calibration_id: string, planning_token: string) =>
    post<FixedPickStatus>('/fixed/plan', { calibration_id, planning_token }, 120000),
  cancelPick: (planning_token: string) => post('/fixed/cancel', { planning_token }, 5000),
  previewPick: () => requestJson<FixedPickPreview>(root + '/fixed/preview', {
    cache: 'no-store', signal: AbortSignal.timeout(10000),
  }),
  startFixedPick: (
    calibration_id: string,
    fixed_plan_id: string,
    control_version: number,
    confirmation: Pick<GrabConfirmation, 'confirmed_empty' | 'allow_folded_open'>,
    seg_model_id?: string,
    wrist_seg_model_id?: string,
  ) => post<SortState>('/fixed/start', {
    calibration_id, fixed_plan_id, control_version, confirmed: true, ...confirmation, seg_model_id, wrist_seg_model_id,
  }),
  setMode: (collision_only_mode: boolean) => post<SortState>('/mode', { collision_only_mode }),
  loadPlane: (plane: Plane) => requestJson<PlaneDraft>(root + '/draft/' + plane, { cache: 'no-store', signal: AbortSignal.timeout(5000) }),
  savePlane: (plane: Plane, points: number[][]) => post<PlaneDraft>('/draft/' + plane, { points }),
  snapshot: (camera: CameraName) => post<{ image: string }>('/snapshot', { camera }, 15000),
  calibrate: (config: SortConfig) => post('/calibrate', { config, confirmed: true }),
  confirmEmpty: (load_id: string) => post('/confirm-empty', { load_id, confirmed_empty: true }),
  scan: (color: Color) => post('/scan', { color }),
  plan: (scan_id: string) => post('/plan', { scan_id }, 30000),
  start: (plan_id: string, confirmation: GrabConfirmation) => post('/start', { plan_id, confirmed: true, ...confirmation }),
  auto: (color: Color, calibration_id: string, confirmation: GrabConfirmation) =>
    post('/auto', { color, calibration_id, confirmed: true, ...confirmation }),
  batch: (colors: Color[], calibration_id: string, confirmation: GrabConfirmation, resume_id?: string,
          seg_model_id?: string, wrist_seg_model_id?: string) =>
    post('/auto', { colors, calibration_id, confirmed: true, ...confirmation, resume_id, seg_model_id, wrist_seg_model_id }),
  stop: () => post('/stop', {}, 5000),
}
