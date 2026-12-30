<script setup lang="ts">
import { shallowRef, watch } from 'vue'
import { CameraOff } from 'lucide-vue-next'
import { previewFeed } from '../services/fastPreview'
import type { CameraName, HardwareYamlConfig } from '../types/studio'

const props = defineProps<{ camera: CameraName; yaml: HardwareYamlConfig; alt: string; wideLeft?: boolean; shareView?: boolean }>()
const emit = defineEmits<{ dimensions: [size: string] }>()
const canvas = shallowRef<HTMLCanvasElement>()
const notice = shallowRef('')
// Discard a previous device's last frame immediately, including on an ID swap.
watch([canvas, () => props.camera, () => props.yaml[`${props.camera}_cam`], () => props.wideLeft, () => props.shareView],
  ([screen, camera, device, wideLeft, shareView], _, cleanup) => {
    if (!screen) return
    notice.value = '正在连接摄像头…'
    let size = ''
    cleanup(previewFeed(camera, device, screen, () => undefined,
      message => { notice.value = message }, () => {
        const next = screen.width + ' × ' + screen.height
        if (size !== next) {
          size = next
          emit('dimensions', size)
        }
      }, { wideLeft, shareView }))
  }, { flush: 'post' })
</script>

<template>
  <div class="usb-feed" role="img" :aria-label="alt">
    <canvas v-show="!notice" ref="canvas" />
    <div v-if="notice" class="usb-wait"><CameraOff />{{ notice }}</div>
  </div>
</template>

<style scoped>
.usb-feed { position: relative; overflow: hidden; background: #0c1015; }
canvas { display: block; width: 100%; height: 100%; object-fit: contain; }
.usb-wait { position: absolute; inset: 0; display: grid; place-items: center; align-content: center;
  gap: 8px; padding: 12px; text-align: center; color: #ffbc51; }
</style>
