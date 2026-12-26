<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts/core'
import { LineChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { Epoch } from '../../services/segmentation'

echarts.use([LineChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer])
const props = defineProps<{ history: Epoch[] }>()
const container = ref<HTMLDivElement>()
let observer: ResizeObserver
let chart: echarts.ECharts | undefined

function update() {
  const host = container.value
  if (!host?.clientWidth || !host.clientHeight) return
  chart ??= echarts.init(host, undefined, { renderer: 'canvas' })
  chart.resize()
  chart.setOption({
    animation: false,
    color: ['#80b5ff', '#41d9a5', '#ffbe70'],
    tooltip: { trigger: 'axis', backgroundColor: '#161e29', borderColor: '#384659', textStyle: { color: '#e7edf8' } },
    legend: { top: 4, textStyle: { color: '#bac6d5' }, itemWidth: 14, itemHeight: 8 },
    grid: { top: 45, left: 56, right: 45, bottom: 25 },
    xAxis: { type: 'category', data: props.history.map(row => row.epoch), axisLabel: {color: '#a3afc1'} },
    yAxis: ['Loss', 'mAP'].map((name, i) => ({
      type: 'value', min: 0, max: i ? 1 : undefined, splitNumber: 4,
      axisLabel: { color: '#a3afc1' }, splitLine: { show: !i, lineStyle: { color: '#29323f' } },
    })),
    series: (['loss', 'map50', 'map'] as const).map((k, i) => ({
      name: ['Loss', '掩膜 mAP50', '掩膜 mAP50–95'][i],
      type: 'line', yAxisIndex: i ? 1 : 0, symbolSize: 5, showSymbol: props.history.length < 24,
      data: props.history.map(row => row[k]),
    })),
  })
}
onMounted(() => {
  observer = new ResizeObserver(update)
  observer.observe(container.value!)
})
watch(() => props.history, update)
onBeforeUnmount(() => { observer.disconnect(); chart?.dispose() })
</script>

<template>
  <div ref="container" class="epoch-chart" role="img" aria-label="逐轮训练损失与验证集掩膜 mAP 曲线"></div>
</template>

<style scoped>
.epoch-chart { min-height: 175px; flex: 1; }
</style>
