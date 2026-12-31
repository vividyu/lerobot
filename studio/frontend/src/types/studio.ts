export type RobotState =
  | 'DISCONNECTED'
  | 'IDLE_MONITOR'
  | 'JOG_CONTROL'
  | 'TELEOP_RECORD'
  | 'TRAJ_PLAYBACK'
  | 'EXTERNAL_TASK'
  | 'ESTOP'

export type LimitStatus = 'ok' | 'warn' | 'limit'

export const CAMERA_LABELS = {
  wrist: '夹爪摄像头',
  front: '全局摄像头',
} as const
export type CameraName = keyof typeof CAMERA_LABELS

export interface TcpPose {
  x_mm: number
  y_mm: number
  z_mm: number
  roll_deg: number
  pitch_deg: number
  yaw_deg: number
}

export interface JobStatus {
  uses_camera?: boolean
  running: boolean
  kind: string
  pid: number | null
}

export interface SelfTestReport {
  ok: boolean
  aborted: boolean
  arm_role?: 'follower' | 'leader'
  profile?: 'two_axis' | 'full'
  include_base?: boolean
  port: string
  start_pose: number[]
  axis_status?: Record<string, 'passed' | 'failed' | 'untested'>
  passed_axes: number[]
  passed_axis_labels: string[]
  untested_axes: Record<string, string>
  failed_stage: string
  failed_axes: number[]
  failed_axis_labels: string[]
  reason: string
  stages: Record<string, unknown>[]
}

export interface MotionReport {
  ok: boolean
  label: string
  port: string
  ts: string
  start: number[]
  target: number[]
  actual: number[] | null
  diffs: number[] | null
  moved_axes: number[]
  failed_axes: number[]
  reason: string
}

export interface PositionSample extends TelemetrySnapshot {
  angles_deg: number[]
  gripper_open_pct: number
}

export type FirmwareAction = 'unlock' | 'pc' | 'idle' | 'listen' | 'follow'

export interface TakeoverPreflight {
  session: number
  ok: boolean
  direct_follow?: boolean
  stage: 'direct' | 'ready' | 'start' | 'target' | 'path' | 'limits'
  message: string
  start: number[]
  target: number[]
  start_mm: number | null
  target_mm: number | null
  unfolding: boolean
  sampled_at: number
}

export interface FollowerFirmware {
  version: 1
  mode: 'locked' | 'idle' | 'pc' | 'listening' | 'verifying' | 'following' | 'unknown'
  fault: number
  radio_ready: boolean
  gradual_supported?: boolean
  direct_follow?: boolean
  autonomous_follow?: boolean
  aligning?: boolean
  fresh: boolean
  authorized: boolean
  channel: number
  mac: string
  heartbeat_age_ms: number | null
  page_heartbeat_age_ms?: number | null
  session: number
}

export function supportsLeaderPreview(board: FollowerFirmware) {
  return board.gradual_supported === true || board.direct_follow === true
}

export function isFactoryControl(board?: FollowerFirmware | null) {
  return board?.autonomous_follow === true && board.mode === 'locked' && board.fault === 0
}

export function isIndependentFollow(board?: FollowerFirmware | null) {
  return board?.autonomous_follow === true && board.mode === 'following' && board.authorized
}

export function v1Firmware(snapshot: TelemetrySnapshot) {
  const board = snapshot.firmware
  if (snapshot.follower_connected && board?.version === 1 && Number.isSafeInteger(board.session) && board.session >= 0 &&
      (!board.aligning || (board.mode === 'following' && board.gradual_supported === true)) &&
      (board.autonomous_follow === undefined || board.autonomous_follow === false ||
        (board.autonomous_follow === true && board.direct_follow === true && board.gradual_supported === false)) &&
      (board.direct_follow === undefined || board.direct_follow === false ||
        (board.direct_follow === true && typeof board.gradual_supported === 'boolean'))) {
    return board
  }
}

export function canDriveFollower(snapshot: TelemetrySnapshot) {
  const board = v1Firmware(snapshot)
  return board?.mode === 'pc' && board.authorized && snapshot.pulse_owner === true &&
    !!snapshot.pulse_token && !snapshot.handover_pending && !snapshot.telemetry_stale &&
    !snapshot.estop && snapshot.sync_mode === 'pc'
}

export const firmwareModes: Record<FollowerFirmware['mode'], string> = {
  locked: '从臂已锁定',
  idle: '电脑控制 · 待上电',
  pc: '电脑控制',
  listening: '未开始跟随',
  verifying: '正在核对姿态',
  following: '正在跟随主臂',
  unknown: '急停未确认',
}

export interface TelemetrySnapshot {
  firmware?: FollowerFirmware | null
  pulse_owner?: boolean
  handover_pending?: boolean
  pulse_token?: string
  torque_requested?: boolean | null
  ts: number
  state: RobotState
  sync_mode: 'unknown' | 'pc' | 'espnow'
  estop: boolean
  torque_enabled: boolean
  torque_verified?: boolean
  follower_connected: boolean
  leader_connected: boolean
  follower_port: string
  leader_port: string
  poll_hz: number
  latency_ms: number
  follower_ticks: number[]
  commanded_ticks?: number[] | null
  leader_ticks: number[] | null
  leader_mapped: number[] | null
  urdf_joints: Record<string, number>
  commanded_urdf_joints?: Record<string, number> | null
  tcp: TcpPose
  limit_status: LimitStatus[]
  joint_limits: [number, number][]
  motion_label: string
  motion_progress: number
  record_frames: number
  record_fps: number
  demo_following?: boolean
  telemetry_stale?: boolean
  consecutive_errors?: number
  error: string
  last_motion_report?: MotionReport | null
  last_test_report?: SelfTestReport | null
  job?: JobStatus
}

export interface UrdfCalibration {
  zero_ticks: number[]
  sign: number[]
  offset_deg: number[]
  gripper_open_ticks: number
  gripper_closed_ticks: number
  jaw_max_travel_m: number
}

export interface HardwareYamlConfig {
  follower_port: string
  leader_port: string
  front_cam: string
  wrist_cam: string
  fps: number
}

export interface LightboxConfig {
  calibrated: boolean
  ap_ratio: number
  ap_ratio_ci: [number, number]
  g_over_l_ratio: number
  g_over_l_ratio_ci: [number, number]
  origin_x_mm: number
  origin_y_mm: number
  width_mm: number
  depth_mm: number
  height_mm: number
  floor_z_mm: number
  g_mm: number
  ap_mm: number
  yaw_deg: number
  wall_thickness_mm: number
  floor_thickness_mm: number
  threshold_height_mm: number
  threshold_depth_mm: number
  frame_left_width_mm: number
  frame_right_width_mm: number
  curtain_drop_mm: number
  base_plate_half_x_mm: number
  base_plate_half_y_mm: number
}

// Millimetres about base_link. The top of this plate is the robot's Z datum.
export const MOUNT_HALF_X_MM = 84
export const MOUNT_HALF_Y_MM = 60
export const MOUNT_THICKNESS_MM = 4

export const DEFAULT_LIGHTBOX_CONFIG: LightboxConfig = {
  calibrated: false,
  ap_ratio: 0.5,
  ap_ratio_ci: [0.45, 0.55],
  g_over_l_ratio: 0.632,
  g_over_l_ratio_ci: [0.59, 0.68],
  origin_x_mm: 0.0,
  origin_y_mm: 0.0,
  width_mm: 300.0,
  depth_mm: 260.0,
  height_mm: 260.0,
  floor_z_mm: 4.0,
  g_mm: 164.3,
  ap_mm: 150.0,
  yaw_deg: 0.0,
  wall_thickness_mm: 12.0,
  floor_thickness_mm: 8.0,
  threshold_height_mm: 16.0,
  threshold_depth_mm: 18.0,
  frame_left_width_mm: 22.0,
  frame_right_width_mm: 22.0,
  curtain_drop_mm: 64.0,
  base_plate_half_x_mm: MOUNT_HALF_X_MM,
  base_plate_half_y_mm: MOUNT_HALF_Y_MM,
}

export interface HealthPayload {
  scene_type?: import('../services/colorSort').SceneType
  scene_preview?: import('../services/colorSort').TableConfig|null
  sort_table?: import('../services/colorSort').TableConfig|null
  status: string
  python: string
  telemetry: TelemetrySnapshot
  job: JobStatus
  yaml: HardwareYamlConfig
  sorting_config: {
    bins?: Record<string, SortingBin>
    backend_url?: string
    joint_limits?: [number, number][]
    open_gripper?: number
    home_pose?: number[]
    transfer_pose?: number[]
    [key: string]: unknown
  }
  datasets: LocalDataset[]
  policies: { label: string; path: string }[]
  calibration: UrdfCalibration
  lightbox?: LightboxConfig
}

export interface PickConfig {
  repo_id: string
  task: string
  fps: number
  follow_only?: boolean
  record_shape?: [number, number, number]
}

export interface PickSegmentSummary {
  session_id?: string
  segment_id: string
  segment_index: number
  repo_id: string
  task: string
  fps: number
  record_shape: [number, number, number]
  status: 'saving' | 'committed' | 'partial' | 'empty' | 'interrupted' | 'discarded' | 'corrupt' | 'failed'
  frames: number
  elapsed_s: number
  gap_count: number
  missing_frames: number
  trainable: boolean
  export_state: 'pending' | 'exporting' | 'exported' | 'failed' | 'needs_review'
  export_error?: string
  review_reason?: string
  export_result?: { root: string; episodes: number; total_frames: number } | null
  error: string
  root: string
  bytes_written?: number
}

export interface PickCameraHealth {
  ok: boolean
  fps?: number | null
  age_ms: number | null
  reason?: string
  error?: string
}

export interface PickCameraStream {
  fps: number | null
  format: string
  error: string
  age_ms: number | null
}

export interface DemoStream extends PickCameraStream {
  index?: number | null
  state: 'connecting' | 'live' | 'recovering' | 'uncertain' | 'idle'
  generation: number
  seq: number
  width: number
  height: number
  releasing?: boolean
  releasing_ms?: number | null
  thread_alive?: boolean
  subscribers?: number
  close_reason?: string
}

export interface PickExportReceipt {
  repo_id: string
  task: string
  fps: number
  record_shape: [number, number, number]
  segment_id: string
  root: string
  episodes: number
  total_frames: number
}

export interface PickStatus extends PickConfig {
  fast_mode?: boolean
  demo_streams?: Partial<Record<CameraName, DemoStream>>
  phase: 'idle' | 'preparing' | 'recording' | 'stopping' | 'saving' | 'saved' | 'discarded' | 'error'
  follow_state?: 'idle' | 'preparing' | 'following' | 'stopping' | 'stopped' | 'error'
  record_state?: 'idle' | 'recording' | 'degraded' | 'follow_only' | 'storage_error' | 'saving' | 'saved' | 'discarded' | 'stopped' | 'error'
  recording_id: string
  segment_id?: string
  segment_index?: number
  frames: number
  actual_fps: number
  control_fps?: number | null
  episodes: number
  existing_episodes?: number
  session_exported_episodes?: number
  export_receipt?: PickExportReceipt | null
  total_frames: number
  root: string
  error: string
  max_skew_ms: number
  elapsed_s: number
  message: string
  follow_only?: boolean
  can_follow_only?: boolean
  record_shape?: [number, number, number]
  source_shape?: [number, number, number]
  suggested_repo_id?: string
  gaps?: number
  gap_reason?: string
  gap_camera?: string
  missing_frames?: number
  queue_depth?: number
  queue_capacity?: number
  dropped_samples?: number
  storage_ok?: boolean
  storage_error?: string
  saving_segments?: number
  sealed_count?: number
  pending_export_count?: number
  total_segments_count?: number
  exporting?: boolean
  camera_health?: Record<CameraName, PickCameraHealth>
  streams?: Record<string, PickCameraStream>
  segments?: PickSegmentSummary[]
}

export interface LocalDataset {
  repo_id: string
  root: string
  pick_fps?: number
  pick_task?: string
  pick_shape?: [number, number, number]
}

export type ReturnDestination = 'home' | 'high_home'

export interface PhotoPlan {
  return_scene?: string
  warnings?: string[]
  elbow_departure?: boolean
  pick_exit?: boolean
  destination: 'photo' | ReturnDestination
  destination_label: string
  target_ticks: number[]
  plan_id: string
  state: 'planning' | 'ready' | 'executing' | 'failed' | 'completed' | 'cancelled'
  reasons: string[]
  example_start: boolean
  executable: boolean
  trajectory?: TrajectoryDetail
  collision?: string[]
  target: Record<string, number>
  message?: string
  kind?: string
  length_mm?: number
  duration_s?: number
  min_clearance_mm?: number
  planning_ms?: number
}

export interface TrajectoryDetail {
  name: string
  fps: number
  frame_count: number
  duration_s: number
  sampled_ticks: number[][]
  sampled_urdf: Record<string, number>[]
}

export interface LogEntry {
  id: number
  ts: string
  level: 'info' | 'ok' | 'warn' | 'err' | 'cmd'
  message: string
}

export interface PortProbeItem {
  port: string
  role: string
  probe_state?: 'silent'
  firmware: 'v1' | 'factory' | null
  detail: string
  hwid?: string
  description?: string
}

export interface PortProbeResult {
  ports: PortProbeItem[]
  follower_port: string | null
  leader_port: string | null
  follower_firmware: 'v1' | null
  ambiguous: boolean
  synced: boolean
}

export interface ArmConnection {
  follower_port: string
  leader_port: string
}

export type StudioJob =
  | { kind: 'train'; params: Record<string, unknown> }
  | { kind: 'yolo_train'; params: { version: string; weight: string; device: string; epochs: number; batch: number; imgsz: number } }
  | { kind: 'jade_sorting'; params: { backend_url: string; vision_only: true } }

export const JOINT_META = [
  { id: 1, key: 'joint1', label: '底座旋转', short: 'J1 底座', color: '#38bdf8' },
  { id: 2, key: 'joint2', label: '肩部俯仰', short: 'J2 肩部', color: '#818cf8' },
  { id: 3, key: 'joint3', label: '肘部俯仰', short: 'J3 肘部', color: '#34d399' },
  { id: 4, key: 'joint4', label: '腕部俯仰', short: 'J4 腕俯', color: '#fbbf24' },
  { id: 5, key: 'joint5', label: '腕部旋转', short: 'J5 腕旋', color: '#f472b6' },
  { id: 6, key: 'gripper', label: '夹爪开合', short: 'J6 夹爪', color: '#22d3ee' },
] as const

export const DEFAULT_CALIBRATION: UrdfCalibration = {
  zero_ticks: [1024, 2048, 1024, 2048, 2048, 2833],
  sign: [1, -1, -1, 1, 1, 1],
  offset_deg: [0, 0, 10.3, 79, 0, 0],
  gripper_open_ticks: 1195,
  gripper_closed_ticks: 2833,
  jaw_max_travel_m: 0.025,
}

export function cloneCalibration(c: UrdfCalibration): UrdfCalibration {
  return {
    zero_ticks: [...(c.zero_ticks ?? DEFAULT_CALIBRATION.zero_ticks)],
    sign: [...(c.sign ?? DEFAULT_CALIBRATION.sign)],
    offset_deg: [...(c.offset_deg ?? DEFAULT_CALIBRATION.offset_deg)],
    gripper_open_ticks: Number(c.gripper_open_ticks ?? DEFAULT_CALIBRATION.gripper_open_ticks),
    gripper_closed_ticks: Number(c.gripper_closed_ticks ?? DEFAULT_CALIBRATION.gripper_closed_ticks),
    jaw_max_travel_m: Number(c.jaw_max_travel_m ?? DEFAULT_CALIBRATION.jaw_max_travel_m),
  }
}

const TICKS_TO_RAD = (2.0 * Math.PI) / 4096.0

/** Mirrors backend ticks_to_urdf_joints for instant 60 FPS ghost preview. */
export function ticksToUrdfJoints(ticks: number[], cal: UrdfCalibration): Record<string, number> {
  const out: Record<string, number> = {}
  for (let i = 0; i < 5; i++) {
    const rad = cal.sign[i] * (ticks[i] - cal.zero_ticks[i]) * TICKS_TO_RAD + (cal.offset_deg[i] * Math.PI) / 180.0
    out[`joint${i + 1}`] = rad
  }
  const gOpen = cal.gripper_open_ticks ?? 1195
  const gClosed = cal.gripper_closed_ticks ?? 2833
  const span = Math.abs(gClosed - gOpen) > 1 ? gClosed - gOpen : 1638
  const closedFrac = Math.max(0, Math.min(1, (ticks[5] - gOpen) / span))
  const travel = cal.jaw_max_travel_m ?? 0.032
  const shift = closedFrac * travel
  out.left_jaw_joint = -shift
  out.right_jaw_joint = shift
  out.gripper_open_pct = Math.round((1 - closedFrac) * 1000) / 10
  return out
}

// Exact URDF chain from studio/assets/urdf/nexarm.urdf (Z-up meters)
const URDF_CHAIN: Array<{
  name: string
  xyz: [number, number, number]
  axis: [number, number, number]
}> = [
  { name: 'joint1', xyz: [0.00042383, 0.0, 0.071003], axis: [0, 0, -1] },
  { name: 'joint2', xyz: [-0.00041844, 0.03728, 0.039446], axis: [0, 1, 0] },
  { name: 'joint3', xyz: [0.0348, -0.01893, 0.22535], axis: [0, 1, 0] },
  { name: 'joint4', xyz: [0.027316, 0.0, -0.14239], axis: [0, 1, 0] },
  { name: 'joint5', xyz: [0.049832, -0.018351, -0.00031098], axis: [0.99998, 0, -0.0060546] },
]
const GRIPPER_TIP_OFFSET: [number, number, number] = [0.085, 0.0, -0.013]

function mul4(a: number[], b: number[]): number[] {
  const out = new Array<number>(16).fill(0)
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      let s = 0
      for (let k = 0; k < 4; k++) s += a[r * 4 + k] * b[k * 4 + c]
      out[r * 4 + c] = s
    }
  }
  return out
}

function trans4(x: number, y: number, z: number): number[] {
  return [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z, 0, 0, 0, 1]
}

function rotAxis4(axis: [number, number, number], angle: number): number[] {
  const len = Math.hypot(axis[0], axis[1], axis[2])
  if (len < 1e-12 || Math.abs(angle) < 1e-12) {
    return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
  }
  const x = axis[0] / len
  const y = axis[1] / len
  const z = axis[2] / len
  const c = Math.cos(angle)
  const s = Math.sin(angle)
  const C = 1 - c
  return [
    x * x * C + c,
    x * y * C - z * s,
    x * z * C + y * s,
    0,
    y * x * C + z * s,
    y * y * C + c,
    y * z * C - x * s,
    0,
    z * x * C - y * s,
    z * y * C + x * s,
    z * z * C + c,
    0,
    0,
    0,
    0,
    1,
  ]
}

/** Computes TCP position in Three.js Y-up meters (matching robot root rotation.x = -PI/2). */
export function computeTcpThreeMeters(urdfJoints: Record<string, number>): [number, number, number] {
  let T = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
  for (const link of URDF_CHAIN) {
    T = mul4(T, trans4(link.xyz[0], link.xyz[1], link.xyz[2]))
    T = mul4(T, rotAxis4(link.axis, urdfJoints[link.name] ?? 0))
  }
  T = mul4(T, trans4(GRIPPER_TIP_OFFSET[0], GRIPPER_TIP_OFFSET[1], GRIPPER_TIP_OFFSET[2]))
  // ROS Z-up (x, y, z) -> Three.js Y-up via rotation.x = -PI/2: (x, z, -y)
  return [T[3], T[11], -T[7]]
}

export interface SortingBin {
  number: string
  label: string
  drop_pose: number[] | null
}
export type Workspace =
  | 'control'
  | 'pick'
  | 'training'
  | 'sorting'
  | 'vision'
  | 'calibration'
  | 'settings'

export function axisValue(idx: number, ticks: number[], cal: UrdfCalibration): number {
  if (idx === 5) return ticksToUrdfJoints(ticks, cal).gripper_open_pct
  return (cal.sign[idx] * (ticks[idx] - cal.zero_ticks[idx]) * 360) / 4096 + cal.offset_deg[idx]
}

export function axisTicks(idx: number, value: number, cal: UrdfCalibration): number {
  if (idx === 5) return cal.gripper_closed_ticks + ((cal.gripper_open_ticks - cal.gripper_closed_ticks) * value) / 100
  return cal.zero_ticks[idx] + ((value - cal.offset_deg[idx]) * 4096) / (360 * cal.sign[idx])
}
