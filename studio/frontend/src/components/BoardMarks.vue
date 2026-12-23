<script setup lang="ts">
import { computed } from 'vue'
import type { BoardCheck, TableConfig } from '../services/colorSort'

const props=defineProps<{table:TableConfig;board:BoardCheck}>()
const half=computed(()=>props.table.marker_size_mm*.4+2)
// Only draw this overlay on the rectified 640 × 480 view from prepare_front.
const points=computed(()=>props.table.marker_xy.map(([x,y],i)=>{
  const corners=props.table.marker_corners?.[i]
  if(corners) [x,y]=[0,1].map(k=>corners.reduce((sum,p)=>sum+p[k],0)/4)
  const id=i+1
  return {id, x:240+.8*x,y:240-.8*y,
    color:!props.board.ids.includes(id)?'#ff8e81':id>6?'#61efb2':props.board.fit_ids.includes(id)?'#a1c9ff':'#ffca66'}
}))
</script>

<template>
  <g v-for="mark in points" :key="mark.id" :transform="'translate('+mark.x+' '+mark.y+')'" :color="mark.color">
    <rect class="fiducial" :x="-half" :y="-half" :width="half*2" :height="half*2" rx="2"/>
    <text :x="half+5" y="5" class="tag">{{ String(mark.id).padStart(2,'0') }}</text>
  </g>
</template>

<style scoped>
.fiducial { stroke:currentColor; stroke-width:2; fill:none; }
.tag { fill:currentColor; paint-order:stroke; stroke:#121d29; stroke-width:4; font:600 15px var(--mono); }
</style>
