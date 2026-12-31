<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import * as echarts from 'echarts/core'
import { LineChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { Activity, Box, ChevronDown, ChevronUp, History, Terminal, Trash2 } from 'lucide-vue-next'
import { JOINT_META, type LogEntry, type TcpPose, type TelemetrySnapshot } from '../types/studio'

echarts.use([LineChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer])

const props = defineProps<{
  telemetry: TelemetrySnapshot
  logs: LogEntry[]
  fresh: boolean
  hasLastRealPose: boolean
  frozenTcp: TcpPose
  poseDisabledReason: string
  fps: number
  presenting: boolean
  compact?: boolean
}>()

const emit = defineEmits<{
  (e: 'clear-logs'): void
}>()

const regularOpen = ref(true)
const compactOpen = ref(false)
const open = computed({
  get: () => props.compact ? compactOpen.value : regularOpen.value,
  set: value => { if (props.compact) compactOpen.value = value; else regularOpen.value = value },
})
const expanded = computed(() => open.value && !props.presenting)
const height = ref(Number(localStorage.getItem('studio.drawer')) || 180)
const filter = ref('all')
const visibleLogs = computed(() =>
  props.logs.filter(
    (l) =>
      filter.value === 'all' ||
      (filter.value === 'info' ? ['info', 'ok', 'cmd'].includes(l.level) : l.level === filter.value),
  ),
)
const errors = computed(() => props.logs.filter((l) => l.level === 'err' || l.level === 'warn').length)
function toggle(tab: 'chart' | 'logs') {
  open.value = tab !== activeTab.value || !open.value
  activeTab.value = tab
}
function drag(e: PointerEvent) {
  const handle = e.currentTarget as HTMLElement
  const start = handle.parentElement!.clientHeight
  handle.setPointerCapture(e.pointerId)
  handle.onpointermove = (ev) => {
    height.value = Math.max(150, Math.min(window.innerHeight * 0.5, start + e.clientY - ev.clientY))
  }
  handle.onlostpointercapture = () => {
    handle.onpointermove = null
    localStorage.setItem('studio.drawer', String(height.value))
  }
}
const activeTab = ref<'chart' | 'logs'>('logs')
const chartContainerRef = ref<HTMLDivElement | null>(null)
const logBoxRef = ref<HTMLDivElement | null>(null)
const chartInstance = shallowRef<echarts.ECharts | null>(null)
const demoChart = computed(() => !!props.telemetry.demo_following)

const MAX_POINTS = 100
const timeAxis: string[] = []
const seriesData: number[][] = Array.from({ length: 6 }, () => [])
let lastChartPush = 0
let resizeObs: ResizeObserver | null = null

function renderChart() {
  const chart = chartInstance.value
  if (!chart || !expanded.value || activeTab.value !== 'chart') return
  if (demoChart.value) {
    // Draw a synthetic window directly. Never sample joints or append to the live history.
    const now = performance.now() / 1000
    const offsets = Array.from({ length: MAX_POINTS }, (_, i) => (i + 1 - MAX_POINTS) * 0.08)
    chart.setOption({
      xAxis: { data: offsets.map(t => `${t.toFixed(1)} s`) },
      series: JOINT_META.map((_, i) => ({
        data: offsets.map(t => Math.round(880 + i * 425 + 280 * Math.sin((now + t) * (1 + i * 0.12) + i))),
      })),
    })
    return
  }
  chart.setOption({ xAxis: { data: timeAxis }, series: seriesData.map(data => ({ data })) })
}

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
      data: [],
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
    series: JOINT_META.map(j => ({
      name: j.short,
      type: 'line',
      showSymbol: false,
      smooth: true,
      lineStyle: { width: 1.8, color: j.color },
      itemStyle: { color: j.color },
      data: [],
    })),
  })
  chartInstance.value = inst
  renderChart()
  resizeObs = new ResizeObserver(() => inst.resize())
  resizeObs.observe(el)
}

watch(
  () => props.telemetry.ts,
  () => {
    if (!props.fresh) return
    const now = performance.now()
    if (now - lastChartPush < 80) return // ~12.5 Hz smooth update
    lastChartPush = now
    if (demoChart.value) return renderChart()

    const d = new Date()
    const label = `${String(d.getMinutes()).padStart(2, '0')}:${String(d.getSeconds()).padStart(2, '0')}`
    timeAxis.push(label)
    if (timeAxis.length > MAX_POINTS) timeAxis.shift()

    const ticks = props.telemetry.follower_ticks
    for (let i = 0; i < 6; i++) {
      seriesData[i].push(ticks[i] ?? 0)
      if (seriesData[i].length > MAX_POINTS) seriesData[i].shift()
    }

    renderChart()
  },
)

watch(demoChart, renderChart)
watch([expanded, activeTab], async ([isExp, tab]) => {
  if (isExp && tab === 'chart') {
    await nextTick()
    if (!chartInstance.value) {
      initChart()
    } else {
      chartInstance.value.resize()
      renderChart()
    }
  }
  if (isExp && tab === 'logs') {
    await nextTick()
    if (logBoxRef.value) logBoxRef.value.scrollTop = logBoxRef.value.scrollHeight
  }
})

watch(
  () => visibleLogs.value.at(-1),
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
      return 'text-slate-400'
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
  <footer class="analytics" :style="{ height: expanded ? height + 'px' : '' }">
    <div v-if="expanded" class="resize-grip" @pointerdown="drag" title="拖动调整高度" />
    <div class="statusbar">
      <div
        class="readout"
        :class="{ frozen: !fresh }"
        title="统一坐标原点 (0, 0, 0) = 从臂底座右侧中点（桌面 Z=0），+X 向右，+Y 向后，+Z 向上"
      >
        <b>
          <span
            v-if="!fresh"
            class="pose-source"
            :class="{ historical: hasLastRealPose }"
            role="status"
            :title="(hasLastRealPose ? '最后一次实测位置，已停止更新。' : '仅显示示例模型，暂无实测位置。') + poseDisabledReason"
          >
            <component :is="hasLastRealPose ? History : Box" :size="14" />
            {{ hasLastRealPose ? '历史位置' : '示例姿态' }}
          </span>
          <span class="tcp-origin">TCP（底座右侧中点）</span>
        </b>
        <span v-for="k in ['x_mm', 'y_mm', 'z_mm'] as const" :key="k">
          <i>{{ k[0].toUpperCase() }}</i>
          {{ fresh ? telemetry.tcp[k].toFixed(1) : hasLastRealPose ? frozenTcp[k].toFixed(1) : '—' }}
        </span>
        <span>mm</span>
        <span class="angles" v-for="k in ['roll_deg', 'pitch_deg', 'yaw_deg'] as const" :key="k">
          <i>{{ k[0].toUpperCase() }}</i>
          {{ fresh ? telemetry.tcp[k].toFixed(1) + '°' : hasLastRealPose ? frozenTcp[k].toFixed(1) + '°' : '—' }}
        </span>
      </div>
      <template v-if="!presenting">
        <button :class="{ active: expanded && activeTab === 'logs' }" @click="toggle('logs')">
          <Terminal />日志 {{ logs.length }}<span v-if="errors" class="warn">{{ errors }} 条需注意</span>
        </button>
        <button :class="{ active: expanded && activeTab === 'chart' }" @click="toggle('chart')">
          <Activity />六轴示波器
        </button>
        <template v-if="expanded && activeTab === 'logs'">
          <select v-model="filter" aria-label="日志级别">
            <option value="all">全部</option>
            <option value="info">信息</option>
            <option value="warn">警告</option>
            <option value="err">错误</option>
          </select>
          <button title="清空日志" @click="emit('clear-logs')"><Trash2 /></button>
        </template>
        <button title="展开或收起" @click="open = !open">
          <component :is="expanded ? ChevronDown : ChevronUp" />
        </button>
      </template>
      <small>{{ fps || '—' }} FPS</small>
    </div>
    <div v-show="expanded && activeTab === 'logs'" ref="logBoxRef" class="log-body">
      <p v-if="!visibleLogs.length">暂无匹配的日志</p>
      <p v-for="(l, i) in visibleLogs" :key="l.id + '-' + i" :class="logColor(l.level)">
        <time>{{ l.ts }}</time> {{ l.message }}
      </p>
    </div>
    <div
      v-show="expanded && activeTab === 'chart'"
      ref="chartContainerRef"
      class="chart-body"
      :class="{ 'opacity-45 pointer-events-none': !fresh }"
    ></div>
    <small v-if="expanded && activeTab === 'chart'" class="absolute top-12 left-3 text-slate-400">
      <span v-if="demoChart" class="text-sky-300" data-testid="demo-chart">模拟曲线 · 非实测</span>
      <span v-if="!fresh" class="block">{{ poseDisabledReason }} · 六轴示波器已冻结暂停</span>
    </small>
  </footer>
</template>
