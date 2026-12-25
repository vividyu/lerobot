<script setup lang="ts">
import { computed } from 'vue'
import { X } from 'lucide-vue-next'
import { ticksToUrdfJoints, type TelemetrySnapshot, type UrdfCalibration } from '../types/studio'
import type { SortRisk, TableConfig } from '../services/colorSort'
import DigitalTwinViewport from './DigitalTwinViewport.vue'

const props=defineProps<{risk:SortRisk;table:TableConfig;telemetry:TelemetrySnapshot;calibration:UrdfCalibration}>()
defineEmits<{close:[]}>()
// A separate read-only viewport keeps the planning pose out of the live layer,
// preview controllers, trajectory player and command state.
const snapshotTable=props.table
const location=(point:number[])=>point.map(v=>Math.round(v)).join(' / ')
const pose=computed(()=>ticksToUrdfJoints(props.risk.ticks,props.calibration))
</script>

<template>
  <div class="model" data-testid="risk-preview">
    <div class="head">
      <strong>模型预检 · {{risk.step}}</strong>
      <small>仅显示预警姿态，不控制实机</small>
      <button @click="$emit('close')"><X/>返回双摄</button>
    </div>
    <div class="body">
      <DigitalTwinViewport :risk="risk" :table="snapshotTable" :telemetry="telemetry"
          :real-joints="pose" :reference="pose" :has-last-real-pose="false" :fresh="false"
          :arm-visible="true" :photo="false" :live="false" :selected="-1" :panel="true" :presenting="false"
          :ghost-urdf-joints="null" :ghost-active="false" :preview-trajectory="null"/>
    </div>
    <p v-if="risk.first_xyz&&risk.second_xyz">模型最近点 · 工控台 XYZ（mm）　白点 {{location(risk.first_xyz)}}　橙点 {{location(risk.second_xyz)}}</p>
    <p v-else>当前只有部件信息，无法确定精确接触点。</p>
  </div>
</template>

<style scoped>
.model {display:flex;flex-direction:column;gap:10px;flex:1;min-height:360px;font-size:13px}
.body {flex:1;position:relative;overflow:hidden;min-height:250px;border-radius:8px}
.body :deep(.view-tools) {left:10px;bottom:10px;transform:none;max-width:calc(50% - 24px)}
.head {display:flex;align-items:center;gap:12px}
.head button {color:#bfdcff;background:#1d395a;margin-left:auto}
p {color:var(--muted)}
</style>
