<script setup lang="ts">
import { computed } from 'vue'
import type { TableConfig, Combination, BoardCheck } from '../services/colorSort'

const props = defineProps<{
  table: TableConfig
  board?: BoardCheck
  picks?: number[][]
  selected?: number[]
  placements?: Combination[]
  current?: Combination
}>()
const emit = defineEmits<{ pick: [point:number[]]; place: [pair:Combination] }>()
const fmt = (n: number) => Math.round(n)
const markers=computed(()=>props.table.marker_corners?.map(corners=>
  [0,1].map(i=>corners.reduce((sum,p)=>sum+p[i],0)/4)
)??props.table.marker_xy)
const origin = computed(() => props.table.board_bounds)
const width = computed(() => origin.value[2] - origin.value[0])
const height = computed(() => origin.value[3] - origin.value[1])
const regions = computed(() => [
  { bounds:props.table.pick_bounds, name:'取料', color:'#40d6ac' },
  { bounds:props.table.place_bounds, name:'落盘', color:'#ffbb66' },
])
const px = (p:number[]) => p[0] - origin.value[0]
const py = (p:number[]) => origin.value[3] - p[1]
const loc = (p:number[]) => 'translate(' + px(p) + ' ' + py(p) + ')'
const equal = (a:number[], b?:number[]) => b && a[0] === b[0] && a[1] === b[1]
const label = (p:number[]) => p.map(v=>v.toFixed(1)).join(', ')
</script>

<template>
  <svg class="board" v-if="width > 0 && height > 0" :viewBox="[-16,-16,width+32,height+32].join(' ')"
       role="group" aria-label="开放式桌面俯视图">
    <rect :width="width" :height="height" rx="9" stroke="#66798d" stroke-width="2" fill="#1b2734" />
    <path v-for="i in 19" :key="i" :d="'M0 '+height*i/20+'h'+width+' M'+width*i/20+' 0v'+height"
          stroke="#2a3949" stroke-width="1" />
    <g :transform="loc([0,0])">
      <rect x="-111.4" y="-55" width="111" height="110" rx="6" fill="#49586a" stroke="#91a3b5" />
      <circle cx="-55.7" r="41" fill="#1b2734" stroke="#91a3b5" stroke-width="6" />
      <text x="-55.7" y="6" text-anchor="middle">底座</text>
      <path d="M0 -68V0H47" stroke="#93baff" stroke-width="3" fill="none" />
      <text x="5" y="-54">+Y</text>
      <text x="52" y="6">+X</text>
    </g>
    <g v-for="(mark, i) in markers" :key="i" :transform="loc(mark)">
      <rect :x="-table.marker_size_mm/2" :y="-table.marker_size_mm/2" :width="table.marker_size_mm"
            :height="table.marker_size_mm" rx="4" stroke-width="2" fill="#1b2734"
            :stroke="board && !board.ids.includes(i+1) ? '#ef6565' : i<6 ? '#6faaff' : '#c59df8'" />
      <text y="7" text-anchor="middle">{{ String(i+1).padStart(2,'0') }}</text>
    </g>
    <g v-for="{bounds,name,color} in regions" :key="name" :transform="loc([bounds[0],bounds[3]])">
      <rect :width="Math.max(0,bounds[2]-bounds[0])" :height="Math.max(0,bounds[3]-bounds[1])"
            :fill="color" fill-opacity=".11" :stroke="color" stroke-width="2" stroke-dasharray="6 5" />
      <text x="0" y="-15" :style="{fill:color}">{{ name }}</text>
    </g>
    <rect v-for="(obs,i) in table.obstacles" :key="i" :x="px(obs)" :y="py([0,obs[4]])"
          :width="Math.max(0,obs[3]-obs[0])" :height="Math.max(0,obs[4]-obs[1])" fill="#f85e5540" stroke="#ff8b81" />
    <g v-for="p in picks" :key="'p'+label(p)" :transform="loc(p)" role="button" tabindex="0"
       class="dot" :aria-label="'取料点 '+label(p)" @click="emit('pick',p)" @keydown.enter="emit('pick',p)">
      <title>{{ label(p) }}</title>
      <circle :r="equal(p,selected)?11:8" fill="#71b9fa" :stroke="equal(p,selected)?'#fff':'#183930'" stroke-width="3" />
    </g>
    <g v-for="pair in placements" :key="'t'+label(pair.place)" :transform="loc(pair.place)" class="dot"
       role="button" tabindex="0" :aria-label="'落盘点 '+label(pair.place)"
       @click="emit('place',pair)" @keydown.enter="emit('place',pair)">
      <title>{{ label(pair.place) }} · {{ pair.reason || '通过' }}</title>
      <circle :r="current === pair ? 11 : 8" :fill="pair.ok ? '#47d294' : '#ff7676'" :stroke="current === pair?'white':'#1b2734'" stroke-width="3" />
    </g>
    <text x="14" :y="height/2+78">{{ fmt(width) }} × {{ fmt(height) }} mm</text>
  </svg>
  <p v-else class="warn">请检查板面边界。</p>
</template>

<style scoped>
.board { display:block; width:100%; min-height:0; height:100%; background:#10171f; border-radius:6px; }
.board text { fill:#d6e3f5; font: 600 18px var(--mono), sans-serif; }
.dot { cursor:pointer; }
.dot:hover circle, .dot:focus-visible circle { stroke:white; }
</style>
