import type { CameraName } from '../types/studio'
import { requestJson } from './studioApi'

export const colors = {
  green: { name: '绿色', swatch: '#51d6a0' },
  red: { name: '红色', swatch: '#ff7979' },
  blue: { name: '蓝色', swatch: '#669fff' },
  yellow: { name: '黄色', swatch: '#f5c24e' },
  white: { name: '白色', swatch: '#eef1f7' },
} as const
export type Color = keyof typeof colors

export interface SortConfig {
  pick: number[][]
  place: number[][]
  wrist: { center: number[]; matrix: number[][]; yaw_deg: number; hold_box: number[] }
  pick_z: number
  place_z: number
  hover_mm: number
  transit_z: number
  open_tick: number
  close_tick: number
  roll_tick: number
}

export interface SortItem {
  kind: 'stone' | 'tray'
  color: Color
  uv: [number, number]
  xy: [number, number]
  radius_mm: number
  box: [number, number, number, number]
}

export interface SortState {
  phase: 'idle' | 'scanned' | 'planning' | 'ready' | 'running' | 'completed' | 'stopped' | 'error'
  message: string
  config: SortConfig | null
  color: Color | ''
  scan_id: string
  plan_id: string
  scene: { stone: SortItem | null; tray: SortItem | null; items: SortItem[]; reason: string } | null
  image: string
  wrist_image: string
  steps: string[]
  corrections: number[][]
  step: string
}

const root = '/api/color-sort'
function post<T = SortState>(path: string, body: object, ms = 12000): Promise<T> {
  return requestJson<T>(root + path, { method: 'POST', body: JSON.stringify(body), signal: AbortSignal.timeout(ms) })
}

export const colorSort = {
  status: () => requestJson<SortState>(root + '/status', { cache: 'no-store', signal: AbortSignal.timeout(5000) }),
  snapshot: (camera: CameraName) => post<{ image: string }>('/snapshot', { camera }),
  calibrate: (config: SortConfig) => post('/calibrate', { config, confirmed: true }),
  scan: (color: Color) => post('/scan', { color }),
  plan: (scan_id: string) => post('/plan', { scan_id }, 30000),
  start: (plan_id: string) => post('/start', { plan_id, confirmed: true }),
  stop: () => post('/stop', {}, 5000),
}
