import type { CameraName, DemoStream } from '../types/studio'
import { gatewayId, newControlId } from './studioApi'

interface Frame {
  generation: number
  seq: number
  jpeg: Uint8Array<ArrayBuffer>
}

// Both profiles use role-tagged MJPEG. HTTP chunks can split the header/JPEG
// or contain several frames. Never queue decoded pictures.
async function readFrames(body: ReadableStream<Uint8Array>, camera: CameraName, onFrame: (frame: Frame) => void) {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let bytes = new Uint8Array()
  let frame: Omit<Frame, 'jpeg'> & { length: number } | undefined
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) return
      const joined = new Uint8Array(bytes.length + value.length)
      joined.set(bytes)
      joined.set(value, bytes.length)
      bytes = joined
      while (bytes.length) {
        if (!frame) {
          const header = decoder.decode(bytes.subarray(0, 512))
          const end = header.indexOf('\r\n\r\n')
          if (end < 0 && bytes.length < 512) break
          if (end < 0 || !header.trimStart().startsWith('--frame\r\n')) throw Error('视频流帧头无效')
          const fields = new Headers()
          for (const line of header.slice(0, end).trim().split('\r\n').slice(1)) {
            const colon = line.indexOf(':')
            if (colon <= 0) throw Error('视频流帧头无效')
            fields.set(line.slice(0, colon), line.slice(colon + 1).trim())
          }
          if (fields.get('X-Role') !== camera) throw Error('画面来源与窗口不符')
          const length = Number(fields.get('Content-Length'))
          const generation = Number(fields.get('X-Generation') ?? NaN)
          const seq = Number(fields.get('X-Seq') ?? NaN)
          if (![length, generation, seq].every(Number.isSafeInteger) || generation < 0 || seq < 0 ||
            length < 1 || length > 1024 * 1024) throw Error('视频帧信息无效')
          frame = { generation, seq, length }
          bytes = bytes.subarray(end + 4)
        }
        if (bytes.length < frame.length) break
        onFrame({ generation: frame.generation, seq: frame.seq, jpeg: bytes.subarray(0, frame.length) })
        bytes = bytes.subarray(frame.length)
        frame = undefined
      }
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
}

export function previewFeed(
  camera: CameraName, device: string, canvas: HTMLCanvasElement, health: () => DemoStream | undefined,
  report: (problem: string) => void, sample: (jpeg: Uint8Array) => void,
  standard?: { wideLeft?: boolean },
) {
  const context = canvas.getContext('2d')!
  let closed = false
  let retryTimer = 0
  let failures = 0
  let active: AbortController | undefined
  const stagger = camera === 'wrist' ? 180 : 0

  async function connect() {
    if (closed) return
    const control = new AbortController()
    active = control
    let generation = -1, seq = -1, lastShown = performance.now()
    let pending: Frame | undefined
    let decoding = false
    let reason = '视频流已断开'
    const watchdog = window.setInterval(() => {
      const age = performance.now() - lastShown
      const state = health()?.state
      // Device recovery belongs to the gateway. Only restart a stalled HTTP
      // subscription if the gateway is delivering frames or lost our reader.
      if (state === 'recovering' || state === 'uncertain' || state === 'connecting') {
        lastShown = performance.now()
        return
      }
      if (age > 550) report('正在等待新画面')
      if (age > (state === 'live' ? 1600 : standard && generation < 0 ? 12000 : 4000)) {
        reason = '视频传输超时'
        control.abort()
      }
    }, 250)

    async function paint() {
      decoding = true
      try {
        while (pending && !control.signal.aborted) {
          const frame = pending
          pending = undefined
          const bitmap = await createImageBitmap(new Blob([frame.jpeg], { type: 'image/jpeg' }))
          try {
            if (control.signal.aborted || frame.generation < generation ||
                frame.generation < (health()?.generation ?? 0)) continue
            if (canvas.width !== bitmap.width) canvas.width = bitmap.width
            if (canvas.height !== bitmap.height) canvas.height = bitmap.height
            context.drawImage(bitmap, 0, 0)
            sample(frame.jpeg)
            report('')
            lastShown = performance.now()
            failures = 0
          } finally {
            bitmap.close()
          }
        }
      } catch {
        reason = '视频帧无法解码'
        control.abort()
      } finally {
        decoding = false
      }
    }

    try {
      const query = new URLSearchParams({ device, preview: newControlId(), framed: 'true' })
      if (!standard) query.set('teach_fast', 'true')
      if (standard?.wideLeft && camera === 'front') query.set('wide_left', 'true')
      if (gatewayId) query.set('gateway_id', gatewayId)
      const response = await fetch('/api/cameras/' + camera + '/stream?' + query, {
        cache: 'no-store', signal: control.signal,
      })
      if (response.status === 410) {
        if (!closed) report('网关已重启，请刷新此页面')
        closed = true
        return
      }
      if (!response.ok || !response.body) {
        const detail = await response.json().catch(() => null)
        throw Error(typeof detail?.detail === 'string' ? detail.detail : '无法订阅视频流')
      }
      await readFrames(response.body, camera, frame => {
        if (control.signal.aborted || frame.generation < generation ||
            (frame.generation === generation && frame.seq <= seq)) return
        generation = frame.generation
        seq = frame.seq
        pending = frame
        if (!decoding) void paint()
      })
    } catch (error) {
      if (!control.signal.aborted && error instanceof Error) reason = error.message
    } finally {
      control.abort()
      clearInterval(watchdog)
      if (!closed) {
        report('正在恢复 · ' + reason)
        retryTimer = window.setTimeout(connect, Math.min(5000, 450 * 2 ** failures++ + stagger))
      }
    }
  }
  retryTimer = window.setTimeout(connect, stagger)
  return () => {
    closed = true
    clearTimeout(retryTimer)
    active?.abort()
  }
}
