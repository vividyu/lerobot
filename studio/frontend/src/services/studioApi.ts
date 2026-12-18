import { onBeforeUnmount, onMounted, ref } from 'vue'
import type {
  FirmwareAction,
  HealthPayload,
  JobStatus,
  LightboxConfig,
  LogEntry,
  MidpointAction,
  PositionSample,
  PortProbeResult,
  TelemetrySnapshot,
  TrajectoryDetail,
  TrajectorySummary,
  UrdfCalibration,
} from '../types/studio'

// Keep the same identity through socket reconnects, never across page loads.
const pageId = Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('')
let followerSession: number | undefined

export function setFollowerSession(session: number | undefined) {
  followerSession = session
}

export async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  // Bind all local writes, including photo plans and trajectory execution, to
  // the V1 owner that issued them. Never retry a stale request with a new ID.
  if (followerSession !== undefined && url.startsWith('/api/') && init?.method?.toUpperCase() === 'POST') {
    headers.set('X-NexArm-Session', String(followerSession))
    headers.set('X-NexArm-Page', pageId)
  }
  const res = await fetch(url, { ...init, headers })
  const text = await res.text()
  let data: unknown = {}
  if (text) {
    try {
      data = JSON.parse(text)
    } catch {
      data = { detail: text }
    }
  }
  if (!res.ok) {
    const detail =
      typeof data === 'object' && data !== null && 'detail' in data
        ? String((data as { detail: unknown }).detail)
        : `HTTP ${res.status}`
    throw new Error(detail)
  }
  return data as T
}

export const studioApi = {
  health: () => requestJson<HealthPayload>('/api/health'),
  connect: (payload: { follower_port?: string; leader_port?: string; connect_leader?: boolean; firmware_v1: boolean }) =>
    requestJson<TelemetrySnapshot>('/api/connect', {
      method: 'POST',
      body: JSON.stringify(payload.firmware_v1 ? payload : { ...payload, confirmed_pc: true }),
    }),
  controlFollower: (action: FirmwareAction, session: number, mac?: string, pulseToken?: string) =>
    requestJson<TelemetrySnapshot>('/api/follower/control', {
      method: 'POST',
      body: JSON.stringify({
        action, session, mac, confirmed: true,
        ...(action === 'follow' ? { page_id: pageId, pulse_token: pulseToken } : {}),
      }),
    }),
  pulse: (session: number, signal: AbortSignal, pulseToken?: string) =>
    requestJson<{ ok: boolean }>('/api/follower/pulse', {
      method: 'POST',
      body: JSON.stringify(pulseToken ? { session, page_id: pageId, pulse_token: pulseToken } : { session }),
      signal,
    }),
  disconnect: () => requestJson<TelemetrySnapshot>('/api/disconnect', { method: 'POST' }),
  probePorts: () => requestJson<PortProbeResult>('/api/ports/probe', {
    method: 'POST',
    body: JSON.stringify({ query_status: true }),
  }),
  saveHardwareConfig: (payload: {
    follower_port: string
    leader_port: string
    front_cam: string
    wrist_cam: string
    fps: number
    id2_max_limit: number
    open_gripper: number
  }) =>
    requestJson<{ updated_yamls: string[]; joint_limits: [number, number][]; open_gripper: number }>(
      '/api/config/hardware',
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  estop: () => requestJson<TelemetrySnapshot>('/api/motion/estop', { method: 'POST' }),
  resetEstop: () => requestJson<TelemetrySnapshot>('/api/motion/reset-estop', { method: 'POST' }),
  switchSyncMode: (mode: 'off' | 'espnow') =>
    requestJson<TelemetrySnapshot>('/api/sync-mode', {
      method: 'POST',
      body: JSON.stringify({ mode, confirmed: true }),
    }),
  readPosition: () => requestJson<PositionSample>('/api/motion/read-position', { method: 'POST' }),
  midpoint: (action: MidpointAction, session_id?: string, confirmed = false) =>
    requestJson<TelemetrySnapshot>('/api/calibration/midpoint', {
      method: 'POST',
      body: JSON.stringify({ action, session_id, confirmed }),
    }),
  setTorque: (enable: boolean, session?: number, pulseToken?: string) =>
    requestJson<TelemetrySnapshot>('/api/motion/torque', {
      method: 'POST',
      body: JSON.stringify({
        enable, session,
        ...(enable && session !== undefined ? { page_id: pageId, pulse_token: pulseToken } : {}),
      }),
    }),
  jogTo: (ticks: number[], duration_s = 0.0) =>
    requestJson<TelemetrySnapshot>('/api/motion/jog', {
      method: 'POST',
      body: JSON.stringify({ ticks, duration_s }),
    }),
  setGripper: (action: 'open' | 'close' | 'set', value?: number) =>
    requestJson<TelemetrySnapshot>('/api/motion/gripper', {
      method: 'POST',
      body: JSON.stringify({ action, value }),
    }),
  movePose: (pose: string, gripper_mode: 'keep' | 'open' | 'target' = 'keep', via_transfer = false) =>
    requestJson<TelemetrySnapshot>('/api/motion/move-pose', {
      method: 'POST',
      body: JSON.stringify({ pose, gripper_mode, via_transfer }),
    }),
  savePose: (pose = 'home') =>
    requestJson<Record<string, unknown>>('/api/motion/save-pose', {
      method: 'POST',
      body: JSON.stringify({ pose }),
    }),
  testArm: (
    target: 'follower' | 'leader',
    profile: 'two_axis' | 'full' = 'two_axis',
    include_base = false,
  ) =>
    requestJson<Record<string, unknown>>('/api/motion/test-arm', {
      method: 'POST',
      body: JSON.stringify({ target, profile, include_base }),
    }),

  listTrajectories: () => requestJson<{ trajectories: TrajectorySummary[] }>('/api/trajectories'),
  getTrajectory: (name: string) => requestJson<TrajectoryDetail>(`/api/trajectories/${encodeURIComponent(name)}`),
  startRecord: (name: string, mode: 'teleop' | 'follower' | 'leader' = 'teleop', fps = 60) =>
    requestJson<TelemetrySnapshot>('/api/trajectories/record/start', {
      method: 'POST',
      body: JSON.stringify({ name, mode, fps }),
    }),
  stopRecord: () =>
    requestJson<{ saved: boolean; name?: string; frames?: number; fps?: number }>(
      '/api/trajectories/record/stop',
      { method: 'POST' },
    ),
  playTrajectory: (payload: {
    name: string
    reverse?: boolean
    speed?: number
    gripper_mode?: 'recorded' | 'keep' | 'open'
    play_hz?: number
    force_bridge?: boolean
  }) =>
    requestJson<TelemetrySnapshot>('/api/trajectories/play', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getCalibration: () => requestJson<UrdfCalibration>('/api/urdf/calibration'),
  saveCalibration: (cal: UrdfCalibration) =>
    requestJson<UrdfCalibration>('/api/urdf/calibration', {
      method: 'POST',
      body: JSON.stringify(cal),
    }),
  getLightboxConfig: () => requestJson<LightboxConfig>('/api/lightbox/config'),
  saveLightboxConfig: (cfg: LightboxConfig) =>
    requestJson<LightboxConfig>('/api/lightbox/config', {
      method: 'POST',
      body: JSON.stringify(cfg),
    }),

  startJob: (kind: string, params: Record<string, unknown> = {}) =>
    requestJson<JobStatus>('/api/jobs/start', {
      method: 'POST',
      body: JSON.stringify({ kind, params }),
    }),
  stopJob: () => requestJson<JobStatus>('/api/jobs/stop', { method: 'POST' }),
}

function wsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}${path}`
}

export function useTelemetrySocket(onSnapshot: (snap: TelemetrySnapshot) => void) {
  const wsConnected = ref(false)
  let ws: WebSocket | null = null
  let timer: number | null = null
  let disposed = false
  let failures = 0

  function retry() {
    ws = null
    wsConnected.value = false
    // Reopen immediately once, even if background timers are throttled.
    if (failures++ === 0) return connect()
    const delay = Math.min(2000, 100 * 2 ** Math.min(5, failures - 2))
    timer = window.setTimeout(connect, delay)
  }

  function connect(): void {
    if (disposed || ws) return
    timer = null
    let socket: WebSocket
    try {
      socket = new WebSocket(wsUrl(`/ws/telemetry?page_id=${pageId}`))
    } catch {
      retry()
      return
    }
    ws = socket
    let firstFrame: number | undefined
    socket.onmessage = (ev) => {
      if (disposed || ws !== socket) return
      let data: TelemetrySnapshot
      try {
        data = JSON.parse(ev.data) as TelemetrySnapshot
      } catch {
        return
      }
      if (!data || typeof data.state !== 'string' || typeof data.estop !== 'boolean' ||
          typeof data.follower_connected !== 'boolean' || !Number.isFinite(data.ts)) return
      wsConnected.value = true
      onSnapshot(data)
      // An open/close loop or one isolated frame must not reset the backoff.
      const now = performance.now()
      firstFrame ??= now
      if (now - firstFrame >= 500) failures = 0
    }
    socket.onclose = () => {
      if (!disposed && ws === socket) retry()
    }
    socket.onerror = () => {
      if (!disposed && ws === socket) socket.close()
    }
  }

  onMounted(connect)
  onBeforeUnmount(() => {
    disposed = true
    if (timer !== null) window.clearTimeout(timer)
    ws?.close()
  })

  return { wsConnected }
}

export function useLogSocket(onEntry: (entry: LogEntry) => void) {
  const logConnected = ref(false)
  let ws: WebSocket | null = null
  let timer: number | null = null
  let disposed = false

  function connect() {
    if (disposed) return
    try {
      ws = new WebSocket(wsUrl('/ws/logs'))
      ws.onopen = () => {
        logConnected.value = true
      }
      ws.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data) as LogEntry
          onEntry(data)
        } catch {
          // ignore
        }
      }
      ws.onclose = () => {
        logConnected.value = false
        if (!disposed) {
          timer = window.setTimeout(connect, 1500)
        }
      }
      ws.onerror = () => {
        ws?.close()
      }
    } catch {
      logConnected.value = false
      if (!disposed) {
        timer = window.setTimeout(connect, 2000)
      }
    }
  }

  onMounted(connect)
  onBeforeUnmount(() => {
    disposed = true
    if (timer !== null) window.clearTimeout(timer)
    ws?.close()
  })

  return { logConnected }
}
