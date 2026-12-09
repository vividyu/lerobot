<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import * as echarts from 'echarts'
import { Activity, ChevronDown, ChevronUp, Terminal, Trash2 } from 'lucide-vue-next'
import { JOINT_META, type LogEntry, type TelemetrySnapshot } from '../types/studio'

const props = defineProps<{
  telemetry: TelemetrySnapshot
  logs: LogEntry[]
}>()

const emit = defineEmits<{
  (e: 'clear-logs'): void
}>()

const expanded = ref(true)
const activeTab = ref<'chart' | 'logs'>('logs')
const chartContainerRef = ref<HTMLDivElement | null>(null)
const logBoxRef = ref<HTMLDivElement | null>(null)
const chartInstance = shallowRef<echarts.ECharts | null>(null)

const MAX_POINTS = 100
const timeAxis: string[] = []
const seriesData: number[][] = Array.from({ length: 6 }, () => [])
let lastChartPush = 0
let resizeObs: ResizeObserver | null = null

function initChart() {
  const el = chartContainerRef.value
  if (!el || chartInstance.value) return
  const inst = echarts.init(el, undefined, { renderer: 'canvas' })
  inst.setOption({
    backgroundColor: 'transparent',
    animation: false,
    tooltip: {
      trigger: 'axis',
      backgroundColor: '#0f172a',
      borderColor: '#334155',
      textStyle: { color: '#e2e8f0', fontSize: 11 },
    },
    legend: {
      top: 2,
      right: 12,
      textStyle: { color: '#94a3b8', fontSize: 11 },
      itemWidth: 12,
      itemHeight: 8,
    },
    grid: { left: 48, right: 16, top: 28, bottom: 22 },
    xAxis: {
      type: 'category',
      data: timeAxis,
      axisLine: { lineStyle: { color: '#334155' } },
      axisLabel: { color: '#64748b', fontSize: 10 },
    },
    yAxis: {
      type: 'value',
      min: 0,
      max: 4095,
      splitLine: { lineStyle: { color: '#1e293b' } },
      axisLabel: { color: '#64748b', fontSize: 10 },
    },
    series: JOINT_META.map((j, idx) => ({
      name: j.short,
      type: 'line',
      showSymbol: false,
      smooth: true,
      lineStyle: { width: 1.8, color: j.color },
      itemStyle: { color: j.color },
      data: seriesData[idx],
    })),
  })
  chartInstance.value = inst
  resizeObs = new ResizeObserver(() => inst.resize())
  resizeObs.observe(el)
}

watch(
  () => props.telemetry.ts,
  () => {
    const now = performance.now()
    if (now - lastChartPush < 80) return // ~12.5 Hz smooth update
    lastChartPush = now

    const d = new Date()
    const label = `${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`
    timeAxis.push(label)
    if (timeAxis.length > MAX_POINTS) timeAxis.shift()

    const ticks = props.telemetry.follower_ticks
    for (let i = 0; i < 6; i++) {
      seriesData[i].push(ticks[i] ?? 0)
      if (seriesData[i].length > MAX_POINTS) seriesData[i].shift()
    }

    if (expanded.value && activeTab.value === 'chart' && chartInstance.value) {
      chartInstance.value.setOption({
        xAxis: { data: timeAxis },
        series: seriesData.map((dArr) => ({ data: dArr })),
      })
    }
  },
)

watch([expanded, activeTab], async ([isExp, tab]) => {
  if (isExp && tab === 'chart') {
    await nextTick()
    if (!chartInstance.value) {
      initChart()
    } else {
      chartInstance.value.resize()
      chartInstance.value.setOption({
        xAxis: { data: timeAxis },
        series: seriesData.map((dArr) => ({ data: dArr })),
      })
    }
  }
  if (isExp && tab === 'logs') {
    await nextTick()
    if (logBoxRef.value) logBoxRef.value.scrollTop = logBoxRef.value.scrollHeight
  }
})

watch(
  () => props.logs.length,
  async () => {
    if (!expanded.value || activeTab.value !== 'logs') return
    await nextTick()
    if (logBoxRef.value) {
      logBoxRef.value.scrollTop = logBoxRef.value.scrollHeight
    }
  },
)

function logColor(level: LogEntry['level']) {
  switch (level) {
    case 'ok':
      return 'text-emerald-400'
    case 'warn':
      return 'text-amber-300'
    case 'err':
      return 'text-rose-400'
    case 'cmd':
      return 'text-sky-300'
    default:
      return 'text-slate-300'
  }
}

onMounted(() => {
  if (activeTab.value === 'chart') initChart()
})

onBeforeUnmount(() => {
  resizeObs?.disconnect()
  chartInstance.value?.dispose()
})
</script>

<template>
  <div
    class="panel-card flex flex-col transition-all duration-200 shrink-0"
    :class="expanded ? 'h-48' : 'h-9'"
  >
    <!-- Header Bar -->
    <div class="h-9 px-3 flex items-center justify-between border-b border-studio-border/80 shrink-0">
      <div class="flex items-center gap-1.5">
        <button
          class="btn-industrial px-2.5 py-1"
          :class="activeTab === 'logs' ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40' : 'text-slate-400 hover:text-slate-200'"
          @click="activeTab = 'logs'; expanded = true"
        >
          <Terminal class="w-3.5 h-3.5" /> 实时工控日志
          <span class="text-[10px] font-mono opacity-75">({{ logs.length }})</span>
        </button>
        <button
          class="btn-industrial px-2.5 py-1"
          :class="activeTab === 'chart' ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40' : 'text-slate-400 hover:text-slate-200'"
          @click="activeTab = 'chart'; expanded = true"
        >
          <Activity class="w-3.5 h-3.5" /> 6 轴实时示波器 (Ticks)
        </button>
      </div>

      <div class="flex items-center gap-1.5">
        <button
          v-if="activeTab === 'logs' && expanded"
          class="btn-industrial px-2 py-1 text-slate-400 hover:text-slate-200"
          @click="emit('clear-logs')"
        >
          <Trash2 class="w-3.5 h-3.5" /> 清空
        </button>
        <button
          class="btn-industrial px-2 py-1 text-slate-400 hover:text-slate-100"
          @click="expanded = !expanded"
        >
          <ChevronDown v-if="expanded" class="w-4 h-4" />
          <ChevronUp v-else class="w-4 h-4" />
        </button>
      </div>
    </div>

    <!-- Body -->
    <div v-show="expanded" class="flex-1 min-h-0 overflow-hidden">
      <!-- Logs Stream -->
      <div
        v-show="activeTab === 'logs'"
        ref="logBoxRef"
        class="h-full overflow-y-auto px-3 py-1.5 font-mono text-[11.5px] leading-5 select-text"
      >
        <div v-if="!logs.length" class="text-slate-500 py-4 text-center">暂无工控日志输出...</div>
        <div v-for="entry in logs" :key="entry.id" class="flex gap-2.5 hover:bg-slate-800/40 px-1 rounded">
          <span class="text-slate-500 shrink-0">{{ entry.ts }}</span>
          <span :class="logColor(entry.level)" class="break-all">{{ entry.message }}</span>
        </div>
      </div>

      <!-- ECharts 6-Axis Real-time Waveform -->
      <div v-show="activeTab === 'chart'" ref="chartContainerRef" class="w-full h-full" />
    </div>
  </div>
</template>
