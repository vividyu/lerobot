<script setup lang="ts">
import { computed } from 'vue'
import { contexts, colors, type TableCheck, type Quality, type Color } from '../services/colorSort'
const props = defineProps<{ report:TableCheck; wrist?:Quality; compact?:boolean; fixed?:boolean }>()
const list = computed<Quality[]>(() => {
  const q = props.report.quality
  const all = !q ? [] : 'context' in q ? [q] : Object.values(q)
  if (props.wrist) all.push(props.wrist)
  return all.filter(Boolean)
})
const fmt = (n?:number|null) => Number.isFinite(n) ? n!.toFixed(2) : '—'
const ids = (x?:number[]) => x?.map(id=>String(id).padStart(2,'0')).join(' · ') || '—'
</script>

<template>
  <div class="metrics">
    <section v-if="report.board">
      <strong>底板复核 <small>ArUco {{ report.board.ids.length }}/9</small></strong>
      <div v-if="report.board.samples">有效帧 <b>{{ report.board.samples.used }}/{{ report.board.samples.total }}</b></div>
      <div>独立复核码最大误差 <b>{{ fmt(report.board.max_error_mm) }} mm</b></div>
      <div v-if="report.board.drift_mm != null">坐标漂移 <b>{{ fmt(report.board.drift_mm) }} mm</b></div>
      <details :open="!compact">
        <summary>标记与独立复核</summary>
        <p>已识别 {{ ids(report.board.ids) }}</p>
        <p>用于定位 {{ ids(report.board.fit_ids) }}</p>
        <div v-if="report.board.rms_px!=null">重投影误差 <b>{{ fmt(report.board.rms_px) }} px</b></div>
        <div v-if="report.board.camera_mm">相机 XYZ <b>{{ report.board.camera_mm.map(n=>n.toFixed(1)).join(' / ') }} mm</b></div>
        <div v-if="report.board.fit_limit_mm != null">定位码角点误差上限 <b>{{ fmt(report.board.fit_limit_mm) }} mm</b></div>
        <div v-for="(e,k) in report.board.fit_errors_mm" :key="k">定位码 {{ String(k).padStart(2,'0') }} · 最大角点误差 <b>{{ fmt(e) }} mm</b></div>
        <div v-for="(e,k) in report.board.errors_mm" :key="k">复核码 {{ String(k).padStart(2,'0') }} · 最大角点误差 <b>{{ fmt(e) }} mm</b></div>
      </details>
    </section>
    <section v-for="q in list" :key="q.context">
      <strong>{{ fixed&&q.context==='front_place'?'全景落点':contexts[q.context] || q.context }} <small :class="q.ok ? 'ok' : 'warn'">{{ q.ok ? '光照正常' : '需调整' }}</small></strong>
      <p v-if="q.reason" class="warn">{{ q.reason }}</p>
      <details :open="!compact">
        <summary>画面指标</summary>
        <div>过曝占比 <b>{{ fmt(q.clip_pct) }}%</b></div>
        <div>偏色 <b>{{ fmt(q.cast_pct) }}%</b></div>
        <div>清晰度 <b>{{ fmt(q.sharpness) }}</b></div>
        <div v-if="q.gray_quad_uv?.length===4">底板灰块 <b>原图青框内采样</b></div>
        <div v-if="q.gray_bgr">{{ fixed?'中性取样':'灰块' }} BGR <b>{{ q.gray_bgr.map(Math.round).join(' / ') }}</b></div>
        <div v-if="q.corrected_gray_bgr">校正后 <b>{{ q.corrected_gray_bgr.map(Math.round).join(' / ') }}</b></div>
        <template v-for="(sample,key) in q.sample_colors" :key="key">
          <div v-if="sample">{{ colors[key as Color].name }} HSV
            <span :class="sample.ok?'ok':'warn'">{{ sample.hsv?.map(Math.round).join(' / ') }} · 匹配 {{ sample.coverage_pct }}%</span>
          </div>
        </template>
      </details>
    </section>
    <section v-if="report.controls">
      <strong>{{ report.controls.mode === 'simulated' ? '模拟样本' : report.controls.mode === 'software' ? '软件校色' : '设备参数回读' }}</strong>
      <div v-for="(value,key) in report.controls.values" :key="key">{{ key }}<b>{{ value }}</b></div>
    </section>
  </div>
</template>

<style scoped>
.metrics section { border-top:1px solid var(--line); display:grid; gap:4px; padding:9px 0; font-size:13px; }
.metrics :is(strong,section>div,details>div) { display:flex; flex-wrap:wrap; justify-content:space-between; gap:4px; }
.metrics b { font: 13px var(--mono); color:#a9d3ff; }
.metrics summary { color:#9dc0ff; cursor:pointer; }
.metrics details[open] { display:grid; gap:5px; }
.metrics p { font-size:13px; }
</style>
