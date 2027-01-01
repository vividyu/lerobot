<script setup lang="ts">
import { computed } from 'vue'
import { contexts, lightingIssues, liveBoardReady, qualityReadings, type TableCheck } from '../services/colorSort'

const props=defineProps<{report:TableCheck}>()
const lighting=computed(()=>lightingIssues(props.report))
const readings=computed(()=>qualityReadings(props.report.quality).filter(
  row=>row.gray_valid_count!=null&&row.gray_total_count!=null
))
</script>

<template>
  <p v-if="report.geometry_ok===false||report.geometry_error" role="alert" class="issue error"
     data-testid="calibration-geometry-error">
    底板定位未通过。{{ report.geometry_error || '请检查九码和相机位置。' }}
  </p>
  <div v-else-if="lighting.length" role="status" class="issue" data-testid="calibration-lighting-warning">
    <strong>校色待调整</strong>
    <p v-for="reason in lighting" :key="reason">{{ reason }}</p>
    <p class="hint" v-if="liveBoardReady(report)">可保存工位，抓取前会重新检查画面。</p>
  </div>
  <div v-if="readings.length" class="samples" data-testid="neutral-counts">
    <p v-for="row in readings" :key="row.context">{{ contexts[row.context] }} · 有效采样 {{ row.gray_valid_count }} / {{ row.gray_total_count }}</p>
  </div>
</template>

<style scoped>
.issue { padding-left:10px; border-left:2px solid currentColor; color:#ffc268; line-height:1.5; overflow-wrap:anywhere; }
.issue.error { color:#ff9292; }
.hint,.samples { color:var(--muted); }
.samples { font-size:13px; font-variant-numeric:tabular-nums; }
</style>
