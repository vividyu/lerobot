import { computed, ref, shallowRef } from 'vue'
import type { PickSegmentSummary, PickStatus } from '../types/studio'

// Only display fields. This module never receives a frame, a joint sample or a training dataset.
export type SegmentRow = Pick<PickSegmentSummary,
  'segment_id' | 'segment_index' | 'frames' | 'elapsed_s' | 'status' |
  'missing_frames' | 'gap_count' | 'trainable' | 'export_state'>

function clock(seconds: number) {
  return [Math.floor(seconds / 60), Math.floor(seconds % 60)].map(n => String(n).padStart(2, '0')).join(':')
}

export function usePickDemo(log: (message: string) => void) {
  const config = shallowRef({ repo_id: '', fps: 10 })
  const rows = shallowRef<SegmentRow[]>([])
  const sealed = ref(0)
  const exported = ref(0)
  const index = ref(1)
  const total = ref(0)
  const offset = ref(0)
  let finished = false
  let session = ''
  let saveOnStop = false
  let lastLog = -1
  const stats = computed(() => {
    const fps = config.value.fps
    const elapsed_s = Math.max(0, total.value - offset.value)
    const frames = Math.floor(elapsed_s * fps + 1e-6)
    return {
      segment_index: index.value, elapsed_s, frames, fps,
      actual_fps: frames ? fps : 0,
      // Synthetic skew for display only. Never presented as camera health.
      max_skew_ms: frames ? Math.min(frames, 12) * 0.5 : 0,
      sealed_count: sealed.value,
    }
  })
  const elapsed = computed(() => clock(total.value))

  function seal(advance: boolean) {
    const { segment_index, frames, elapsed_s } = stats.value
    if (!frames) return
    const row: SegmentRow = {
      segment_id: `demo-${segment_index}`, segment_index, frames, elapsed_s,
      status: 'committed', trainable: false, export_state: 'pending', gap_count: 0, missing_frames: 0,
    }
    rows.value = [row, ...rows.value.slice(0, 5)]
    sealed.value++
    log(`[模拟采集] 第 ${segment_index} 段 · ${frames} 帧 · 模拟保存完成`)
    if (advance) {
      offset.value = total.value
      index.value++
      lastLog = Math.floor(total.value / 5)
    }
  }

  function accept(next: PickStatus, repo_id: string, fps: number) {
    if (!next.fast_mode || session !== next.recording_id) {
      if (!session && !next.fast_mode) return
      session = next.fast_mode ? next.recording_id : ''
      config.value = { repo_id, fps }
      rows.value = []
      total.value = offset.value = sealed.value = exported.value = 0
      index.value = 1
      finished = saveOnStop = false
      lastLog = -1
    }
    if (!session || finished) return
    if (next.phase === 'error') {
      finished = true
      saveOnStop = false
      return
    }
    if (next.phase === 'recording' && next.follow_state === 'following') {
      total.value = Math.max(total.value, next.elapsed_s)
      const bucket = Math.floor(total.value / 5)
      if (bucket !== lastLog) {
        lastLog = bucket
        log(`[模拟采集] ${elapsed.value} · ${stats.value.frames} 帧 · ${stats.value.fps} Hz · 第 ${index.value} 段`)
      }
    } else if (next.phase === 'discarded') {
      // Only a confirmed, orderly stop can finish the last simulated segment.
      finished = true
      if (lastLog < 0) return
      total.value = Math.max(total.value, next.elapsed_s)
      if (saveOnStop) seal(false)
      log(`[模拟采集] 演示结束 · ${elapsed.value} · 未保存任何示教数据`)
    }
  }

  function simulateExport(id?: string) {
    const count = id ? Number(rows.value.some(r => r.segment_id === id && r.export_state === 'pending'))
      : sealed.value - exported.value
    if (!count) return
    rows.value = rows.value.map(row => !id || row.segment_id === id ? { ...row, export_state: 'exported' } : row)
    exported.value += count
    log(`[模拟采集] 模拟导出 ${count} 段 · 未生成训练文件`)
  }

  return {
    accept, config, rows, stats, elapsed, exported,
    pendingCount: computed(() => sealed.value - exported.value),
    cut: () => seal(true),
    requestStop: (save: boolean) => { saveOnStop = save },
    simulateExport,
  }
}
