import { requestJson } from './studioApi'

export type MeasurementKind = 'repeatability' | 'backlash' | 'gravity' | 'gripper'
export type Direction = 'increasing' | 'decreasing'

export interface MeasurementSample {
  id: string
  created_at: string
  start: number[]
  target: number[]
  ticks: number[]
  spread: number[]
  tcp_mm: number[]
  direction: Direction
  load_g: number
  external_mm: number[] | null
  warning: string
}

interface RunLabel {
  id: string
  name: string
  axis: number
  kind: MeasurementKind
}

interface Run extends RunLabel {
  reference: string
  created_at: string
  target: number[] | null
  samples: MeasurementSample[]
  summary: {
    ready: boolean
    external_count: number
    metrics: { label: string; value: number | string; unit: string; source: 'external' | 'encoder' | 'model' }[]
    notes: string[]
    curve?: { direction: Direction; target_tick: number; tick: number; width_mm: number; count: number; spread_mm: number }[]
  }
}

export interface MeasurementState {
  runs: (RunLabel & { count: number })[]
  run: Run | null
  arrival: { id: string; start: number[]; target: number[]; actual: number[]; warning: string } | null
  reason: string
}

const root = '/api/calibration/mechanical'

export function measurements(id?: string) {
  return requestJson<MeasurementState>(root + (id ? '?run_id=' + encodeURIComponent(id) : ''),
    { cache: 'no-store', signal: AbortSignal.timeout(10000) })
}

export function saveMeasurement(action: 'runs' | 'sample' | 'external' | 'undo', data: object) {
  return requestJson<MeasurementState>(root + '/' + action, {
    method: 'POST', body: JSON.stringify(data), signal: AbortSignal.timeout(15000),
  })
}

export function exportUrl(id: string, csv = false) {
  return root + '/export/' + encodeURIComponent(id) + (csv ? '.csv' : '')
}
