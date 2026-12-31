import { requestJson } from './studioApi'
import type { Color } from './colorSort'
import type { JobStatus } from '../types/studio'

export const splits = { train: '训练集', val: '验证集', test: '留出集' } as const
export type Split = keyof typeof splits
export const shades = {
  green: { label: '绿色', ink: '#28efad' },
  red: { label: '红色', ink: '#ff6b75' },
  brown: { label: '棕色', ink: '#ffc163' },
  obstacle: { label: '障碍物', ink: '#c79cff' },
} as const
export type Shade = keyof typeof shades
export type Point = [number, number]
export interface Polygon { color: Shade; points: Point[] }
export interface Suggestion {
  polygons: Polygon[]
  elapsed_ms?: number
  comparison?: {
    expected: number
    found: number
    missing: number
    extra: number
    wrong_color: number
    mean_iou: number
    center_error_px: number | null
    center_error_mm: number | null
  }
}
export interface Sample {
  id: string
  name: string
  session: string
  split: Split
  width: number
  height: number
  meta: Record<string, unknown>
  polygons: Polygon[]
  reviewed: boolean
  revision: number
}
export interface Version {
  id: string
  created: string
  counts: Record<Split, number>
  single_class: boolean
  classes?: string[]
}
export interface Model {
  id: string
  created: string
  version: string
  single_class: boolean
  classes?: string[]
  wrist_pick_colors?: Color[] | null
  verified: boolean
  metrics: Record<string, number>
}
export interface Epoch {
  epoch: number
  loss: number
  map50: number
  map: number
}
export interface Run {
  id: string
  created?: string
  device?: string
  batch?: number
  weight?: string
  imgsz?: number
  version: string
  status: 'running' | 'completed' | 'failed' | 'stopped'
  message: string
  epochs: number
  history: Epoch[]
  model_id?: string
}
export interface SegStatus {
  checking?: boolean
  available: boolean
  reason: string
  weights: string[]
  devices: string[]
  active: string
  previous: string
  wrist_active?: string
  wrist_previous?: string
  models: Model[]
  runs: Run[]
}
export type Confirm = (text: string, action: string, title: string) => Promise<boolean>
export type Task = (label: string, operation: () => Promise<string | void>) => Promise<void>
export const metric = (value?: number) => Number.isFinite(value) ? value!.toFixed(3) : '—'
export const shorten = (id: string) => id.length > 16 ? id.slice(0, 10) : id
export const modelLabel = (id?: string) => id === 'opencv' ? 'OpenCV' : id ? 'YOLO ' + shorten(id) : '—'
export const classLabel = (item: Version | Model) =>
  item.classes?.includes('obstacle') ? '三色玉石 + 障碍物' : item.single_class ? '玉石单类' : '三色玉石'
export const versionLabel = (version: Version) => shorten(version.id) + ' · ' + classLabel(version)
export const localDate = (date?: string) => date ? new Date(date).toLocaleString('zh-CN', { hour12: false }) : ''

export function fileData(file: File) {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(new Error('读取文件失败，请检查文件是否可访问。'))
    reader.onload = () => resolve(String(reader.result).split(',')[1])
    reader.readAsDataURL(file)
  })
}

const base = '/api/seg'
const idPath = encodeURIComponent
const post = <T>(path: string, payload: unknown) =>
  requestJson<T>(base + path, { method: 'POST', body: JSON.stringify(payload) })
const sampleUrl = (id: string) => '/samples/' + idPath(id)

export const segmentation = {
  samples: () => requestJson<{samples: Sample[]; versions: Version[]}>(base + '/samples', { cache: 'no-store' }),
  image: (id: string) => base + sampleUrl(id) + '/image',
  capture: (session: string, split: Split, camera: 'front' | 'wrist' = 'front') =>
    post<Sample>('/capture', { session, split, camera }),
  importSamples: (name: string, session: string, split: Split, data: string) =>
    post<{imported: number; skipped: number}>('/samples/import', { name, session, split, data }),
  split: (session: string, split: Split) => post('/sessions/split', { session, split }),
  suggest: (id: string, model_id: string) => post<Suggestion>(sampleUrl(id) + '/suggest', { model_id }),
  save: (id: string, revision: number, polygons: Polygon[], reviewed: boolean, empty: boolean) =>
    post<Sample>(sampleUrl(id) + '/save', { revision, polygons, reviewed, empty }),
  freeze: (single_class: boolean) => post<Version>('/versions', { single_class }),
  exportVersion: (id: string) => base + '/versions/' + idPath(id) + '/export',
  status: () => requestJson<SegStatus>(base + '/status', { cache: 'no-store' }),
  job: () => requestJson<JobStatus>('/api/jobs/status', { cache: 'no-store' }),
  importWeight: (name: string, data: string) => post('/weights/import', { name, data }),
  importModel: (data: string) => post<Model>('/models/import', { data }),
  exportModel: (id: string) => base + '/models/' + idPath(id) + '/export',
  activate: (model_id: string, target: 'front' | 'wrist' = 'front') => post('/activate', { model_id, target }),
}
