<script setup lang="ts">
import { computed, onBeforeUnmount, shallowRef } from 'vue'
import { newControlId } from '../services/studioApi'
import type { CameraName, HardwareYamlConfig } from '../types/studio'

const props = defineProps<{ camera: CameraName; yaml: HardwareYamlConfig; wideLeft?: boolean }>()
const image = shallowRef<HTMLImageElement>()
// A browser may keep an MJPEG request alive after its img is removed. Use a
// fresh URL on every open, stable across unrelated telemetry renders. The
// gateway always resolves the device from its own configuration.
const preview = newControlId()
const src = computed(() => {
  const id = props.yaml[`${props.camera}_cam`]
  const view = props.camera === 'front' && props.wideLeft ? '&wide_left=true' : ''
  return `/api/cameras/${props.camera}/stream?device=${encodeURIComponent(id)}&preview=${preview}${view}`
})
onBeforeUnmount(() => image.value?.removeAttribute('src'))
</script>

<template>
  <img ref="image" :key="src" :src="src" />
</template>
