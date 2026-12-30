<script setup lang="ts">
import { onBeforeUnmount, reactive, ref, watch } from 'vue'
import { Camera, CameraOff } from 'lucide-vue-next'
import { previewFeed } from '../services/fastPreview'
import { CAMERA_LABELS, type CameraName, type HardwareYamlConfig, type PickStatus } from '../types/studio'

const props = defineProps<{ yaml: HardwareYamlConfig; streams: PickStatus['demo_streams'] }>()
const cameras: CameraName[] = ['front', 'wrist']
const screens: Partial<Record<CameraName, HTMLCanvasElement>> = {}
const notices = reactive({ front: '', wrist: '' })
const paintedGeneration = reactive({ front: 0, wrist: 0 })
const duplicate = ref(false)

// Compare sparse samples of recently displayed JPEGs. Repeated copies of a
// single static image are not enough evidence to call the two feeds identical.
// Suspicion only affects the labels; it never causes a camera swap or restart.
const recent = { front: new Map<number, number>(), wrist: new Map<number, number>() }
const matches = new Map<number, number>()
let clearWarning = 0
function hasDetail(camera: CameraName) {
  const canvas = screens[camera]
  if (!canvas) return false
  // Only read pixels if matching frames are suspected. Ignore flat/dark previews.
  const thumb = document.createElement('canvas')
  thumb.width = 16
  thumb.height = 12
  const ctx = thumb.getContext('2d')!
  ctx.drawImage(canvas, 0, 0, 16, 12)
  const pixels = ctx.getImageData(0, 0, 16, 12).data
  for (let i = 4; i < pixels.length; i += 4) {
    for (let c = 0; c < 3; c++) if (Math.abs(pixels[i+c] - pixels[c]) > 12) return true
  }
  return false
}
function sample(camera: CameraName, jpeg: Uint8Array) {
  const now = performance.now()
  let fingerprint = jpeg.length
  for (let i = 0; i < jpeg.length; i += Math.ceil(jpeg.length / 128)) {
    fingerprint = Math.imul(fingerprint ^ jpeg[i], 16777619)
  }
  const other = camera === 'front' ? 'wrist' : 'front'
  for (const [key, at] of recent[camera]) if (now - at > 300) recent[camera].delete(key)
  recent[camera].set(fingerprint, now)
  if (now - (recent[other].get(fingerprint) ?? -Infinity) > 300) return
  for (const [key, at] of matches) if (now - at > 1200) matches.delete(key)
  matches.set(fingerprint, now)
  if (matches.size >= 3 && (duplicate.value || hasDetail(camera))) {
    if (!duplicate.value) console.warn('双摄预览出现相同画面，请核对视频来源')
    duplicate.value = true
    clearTimeout(clearWarning)
    clearWarning = window.setTimeout(() => { duplicate.value = false }, 1300)
  }
}

function problem(camera: CameraName) {
  const info = props.streams?.[camera]
  if (info?.releasing) return info.error || '正在释放摄像头'
  if (info?.state === 'uncertain') return '来源待核实 · ' + (info.error || '请检查双摄设备')
  if (info?.state === 'recovering') return info.error ? '正在恢复 · ' + info.error : '正在恢复'
  if (info?.state === 'connecting') return '正在连接'
  if (info?.state === 'live' && info.generation > 0 && paintedGeneration[camera] < info.generation) {
    return notices[camera] || '正在等待新画面'
  }
  return notices[camera]
}

for (const camera of cameras) {
  watch(() => props.yaml[`${camera}_cam`], (device, _old, cleanup) => {
    notices[camera] = '正在连接'
    paintedGeneration[camera] = 0
    matches.clear()
    recent[camera].clear()
    duplicate.value = false
    // Defer first acquisition until the two keyed canvases are mounted.
    let dispose: (() => void) | undefined
    const timer = window.setTimeout(() => {
      const canvas = screens[camera]
      if (!canvas) return
      dispose = previewFeed(camera, device, canvas, () => props.streams?.[camera],
        message => { notices[camera] = message }, jpeg => sample(camera, jpeg),
        undefined, generation => { paintedGeneration[camera] = generation })
    }, 0)
    cleanup(() => {
      clearTimeout(timer)
      dispose?.()
    })
  }, { immediate: true })
}
onBeforeUnmount(() => clearTimeout(clearWarning))
</script>

<template>
  <div class="demo-grid">
    <section v-for="camera of cameras" :key="camera">
      <h3>
        <Camera class="blue" />{{ CAMERA_LABELS[camera] }}
        <small v-if="streams?.[camera]?.index != null" class="meta">设备 {{ streams[camera]?.index }}</small>
        <small v-else class="meta">配置 {{ yaml[`${camera}_cam`] }}</small>
        <small v-if="streams?.[camera]?.fps != null" class="demo-rate" :data-testid="`pick-cam-rate-${camera}`">
          {{ streams[camera]?.fps?.toFixed(1) }} FPS
        </small>
        <small v-if="streams?.[camera]?.width" class="meta">
          {{ streams[camera]?.width }} × {{ streams[camera]?.height }} · {{ streams[camera]?.format }}
        </small>
      </h3>
      <div class="demo-feed">
        <canvas :ref="el => screens[camera] = el as HTMLCanvasElement"
          :aria-label="CAMERA_LABELS[camera]" role="img" :class="{ obscured: problem(camera) }" />
        <div v-if="problem(camera)" class="cover warn" :data-testid="`pick-cam-health-${camera}`">
          <CameraOff />{{ problem(camera) }}
        </div>
        <small v-else-if="duplicate" class="duplicate warn">双摄画面重复 · 来源待核实</small>
      </div>
    </section>
  </div>
</template>

<style scoped>
.demo-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  height: 100%;
  gap: 12px;
}
.demo-grid section {
  display: flex;
  flex-direction: column;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--panel);
  overflow: hidden;
}
.demo-grid h3 {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 8px;
  align-items: center;
  padding: 10px 12px;
  border-bottom: 1px solid var(--line);
}
.demo-rate { margin-left: auto; color: #bcd9ff; font-variant-numeric: tabular-nums; }
.demo-feed { position: relative; flex: 1; background: #0c1015; }
.demo-feed canvas { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
.obscured { visibility: hidden; }
.cover {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  align-content: center;
  gap: 10px;
  padding: 12px;
  text-align: center;
}
.duplicate { position: absolute; bottom: 8px; left: 8px; padding: 4px 8px; background: #0c1015eb; border-radius: 4px; }
</style>
