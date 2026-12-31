import { onBeforeUnmount, onMounted, ref } from 'vue'
import type {
  FirmwareAction,
  HardwareYamlConfig,
  HealthPayload,
  JobStatus,
  LightboxConfig,
  LogEntry,
  StudioJob,
  PositionSample,
  PortProbeResult,
  TakeoverPreflight,
  TelemetrySnapshot,
  PickConfig,
  PickStatus,
  UrdfCalibration,
} from '../types/studio'

// Keep the same identity through socket reconnects, never across page loads.
export const gatewayId = document.querySelector<HTMLMetaElement>('meta[name="nexarm-gateway"]')?.content
export const newControlId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('')
const pageId = newControlId()
let followerSession: number | undefined

export function setFollowerSession(session: number | undefined) {
  followerSession = session
}

export class StudioRequestError extends Error {
  constructor(readonly status: number, detail: string) {
    super(detail)
  }
}

export async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (!headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  if (url.startsWith('/api/') && init?.method?.toUpperCase() === 'POST') {
    if (gatewayId) headers.set('X-NexArm-Gateway', gatewayId)
    // Emergency stop must remain available even before a valid V1 handshake.
    const standalone = ['/api/motion/estop', '/api/motion/reset-estop', '/api/follower/pairing', '/api/follower/cancel-handover']
    if (!standalone.includes(url) && followerSession === undefined &&
        (url === '/api/pick/start' || url === '/api/pick/segment' || /^\/api\/(motion|follower|trajectories|photo-pose)\//.test(url))) {
      throw new Error('还没有连上从臂，请重新连接')
    }
    if (followerSession !== undefined) {
      headers.set('X-NexArm-Session', String(followerSession))
      headers.set('X-NexArm-Page', pageId)
    }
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
    throw new StudioRequestError(res.status, detail)
  }
  return data as T
}

export const studioApi = {
  health: () => requestJson<HealthPayload>('/api/health'),
  pairing: () => requestJson<{ mac: string }>('/api/follower/pairing'),
  savePairing: (mac: string) => requestJson<{ mac: string }>('/api/follower/pairing', {
    method: 'POST', body: JSON.stringify({ mac, confirmed: true }),
  }),
  cancelHandover: (handover_id: string) => requestJson<{ ok: boolean }>('/api/follower/cancel-handover', {
    method: 'POST', body: JSON.stringify({ handover_id, page_id: pageId }), keepalive: true,
  }),
  connect: (payload: { follower_port: string; leader_port: string; connect_leader: boolean }) =>
    requestJson<TelemetrySnapshot>('/api/connect', {
      method: 'POST',
      body: JSON.stringify({ ...payload, firmware_v1: true }),
    }),
  controlFollower: (action: FirmwareAction, session: number, pulseToken?: string, handover_id?: string, mac?: string, signal?: AbortSignal) =>
    requestJson<TelemetrySnapshot>('/api/follower/control', {
      method: 'POST',
      signal,
      body: JSON.stringify({
        action, session, mac, confirmed: true, handover_id, page_id: pageId, pulse_token: pulseToken,
      }),
    }),
  preflight: (session: number, pulseToken: string, signal: AbortSignal, handover_id?: string) =>
    requestJson<TakeoverPreflight>('/api/follower/preflight', {
      method: 'POST',
      signal,
      body: JSON.stringify({ session, page_id: pageId, pulse_token: pulseToken, handover_id }),
    }),
  pulse: (session: number, signal: AbortSignal, pulseToken?: string) =>
    requestJson<{ ok: boolean }>('/api/follower/pulse', {
      method: 'POST',
      body: JSON.stringify(pulseToken ? { session, page_id: pageId, pulse_token: pulseToken } : { session }),
      signal,
    }),
  disconnect: () => requestJson<TelemetrySnapshot>('/api/disconnect', { method: 'POST' }),
  probePorts: (options: { confirmed_nexarm_only: boolean }) => requestJson<PortProbeResult>('/api/ports/probe', {
    method: 'POST',
    body: JSON.stringify({ query_status: true, ...options }),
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
    requestJson<{ yaml?: HardwareYamlConfig; updated_yamls: string[]; joint_limits: [number, number][]; open_gripper: number }>(
      '/api/config/hardware',
      { method: 'POST', body: JSON.stringify(payload) },
    ),

  estop: () => requestJson<TelemetrySnapshot>('/api/motion/estop', {
    method: 'POST', keepalive: true, signal: AbortSignal.timeout(2500),
  }),
  resetEstop: () => requestJson<TelemetrySnapshot>('/api/motion/reset-estop', { method: 'POST' }),
  readPosition: (signal?: AbortSignal) => requestJson<PositionSample>('/api/motion/read-position', { method: 'POST', signal }),
  setTorque: (enable: boolean, session: number, pulseToken?: string, handover_id?: string, signal?: AbortSignal) =>
    requestJson<TelemetrySnapshot>('/api/motion/torque', {
      method: 'POST',
      signal,
      body: JSON.stringify({
        enable, session, page_id: pageId, handover_id,
        ...(enable ? { pulse_token: pulseToken } : {}),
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
  testArm: (profile: 'two_axis' | 'full' = 'two_axis', include_base = false) =>
    requestJson<Record<string, unknown>>('/api/motion/test-arm', {
      method: 'POST',
      body: JSON.stringify({ target: 'follower', profile, include_base }),
    }),

  pickStatus: () => requestJson<PickStatus>('/api/pick/status', {
    cache: 'no-store', signal: AbortSignal.timeout(3000),
  }),
  startPick: (config: PickConfig | { fast_mode: true }, session: number, pulseToken: string) =>
    requestJson<PickStatus>('/api/pick/start', {
      method: 'POST',
      body: JSON.stringify({ ...config, session, pulse_token: pulseToken, page_id: pageId, confirmed: true }),
      signal: AbortSignal.timeout(10000),
    }),
  segmentPick: (recording_id: string, segment_id: string, request_id: string, session: number) =>
    requestJson<PickStatus>('/api/pick/segment', {
      method: 'POST',
      body: JSON.stringify({ recording_id, segment_id, request_id, session, page_id: pageId }),
      signal: AbortSignal.timeout(10000),
    }),
  stopPick: (recording_id: string, save: boolean, segment_id?: string) =>
    requestJson<PickStatus>('/api/pick/stop', {
      method: 'POST',
      body: JSON.stringify(segment_id ? { recording_id, save, segment_id } : { recording_id, save }),
      signal: AbortSignal.timeout(10000),
    }),
  exportPick: (segment_id?: string) =>
    requestJson<PickStatus>('/api/pick/export', {
      method: 'POST',
      body: JSON.stringify(segment_id ? { segment_id } : {}),
      signal: AbortSignal.timeout(10000),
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

  startJob: (job: StudioJob) =>
    requestJson<JobStatus>('/api/jobs/start', {
      method: 'POST',
      body: JSON.stringify(job),
    }),
  stopJob: () => requestJson<JobStatus>('/api/jobs/stop', { method: 'POST' }),
}

function wsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const url = new URL(path, `${proto}//${window.location.host}`)
  if (gatewayId) url.searchParams.set('gateway', gatewayId)
  return url.href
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
    socket.onclose = (event) => {
      if (event.code === 4001) {
        wsConnected.value = false
        return
      }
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
      ws.onclose = (event) => {
        logConnected.value = false
        if (!disposed && event.code !== 4001) {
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
