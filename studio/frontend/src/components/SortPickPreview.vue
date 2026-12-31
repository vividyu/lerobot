<script setup lang="ts">
import { X } from 'lucide-vue-next'
import type { FixedPickPreview, TableConfig } from '../services/colorSort'
import { ticksToUrdfJoints, type TelemetrySnapshot, type TrajectoryDetail, type UrdfCalibration } from '../types/studio'
import DigitalTwinViewport from './DigitalTwinViewport.vue'

const props = defineProps<{
  preview: FixedPickPreview
  table: TableConfig
  calibration: UrdfCalibration
  telemetry: TelemetrySnapshot
}>()
defineEmits<{ close: [] }>()

// Snapshot the reviewed geometry. Nothing in this viewer shares control or jog state.
const table = props.table
const { frames, fps } = props.preview
const trajectory: TrajectoryDetail = {
  name: '抓放预演',
  fps,
  frame_count: frames.length,
  duration_s: (frames.length - 1) / fps,
  sampled_ticks: frames,
  sampled_urdf: frames.map(frame => ticksToUrdfJoints(frame, props.calibration)),
}
const origin = trajectory.sampled_urdf[0]
</script>

<template>
  <div class="preview" data-testid="pick-preview">
    <div class="heading">
      <strong>抓放预演 · {{ trajectory.duration_s.toFixed(1) }} s</strong>
      <span>蓝色虚影显示计划动作，实机不移动。</span>
      <button data-testid="pick-preview-close" @click="$emit('close')"><X />返回双摄</button>
    </div>
    <div class="model">
      <DigitalTwinViewport :table="table" :telemetry="telemetry" :real-joints="origin" :reference="origin"
        :has-last-real-pose="false" :fresh="false" :arm-visible="true" :photo="false" :live="false"
        :selected="-1" :panel="true" :presenting="false" :ghost-urdf-joints="null" :ghost-active="false"
        :preview-trajectory="trajectory" single-preview />
    </div>
  </div>
</template>

<style scoped>
.preview { display:flex; flex-direction:column; flex:1; min-height:340px; gap:10px; font-size:13px }
.heading { display:flex; align-items:center; flex-wrap:wrap; gap:12px }
.heading span { color:var(--muted) }
.heading button { margin-left:auto; background:#1d395a; color:#bfdcff }
.model { position:relative; flex:1; min-height:250px; border-radius:8px; overflow:hidden }
</style>
