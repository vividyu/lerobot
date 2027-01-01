<script setup lang="ts">
import { computed } from 'vue'
import { colorsFor } from '../services/colorSort'
import { FIXED_CLEARANCE_MM, printSpec } from '../utils/tableLayout'
import type { BoardCheck, TableConfig, TableCheck } from '../services/colorSort'

const props=defineProps<{table:TableConfig;board:BoardCheck;slots?:TableCheck['all_slots']}>()
const scale=computed(()=>props.board.preview?.scale??.8)
const printed=computed(()=>printSpec(props.table))
const drops=computed(()=>props.table.destinations?.map(({id,color,xy:[x,y]})=>{
  const [u,v]=props.board.preview?.origin??[240,240]
  const uv=props.slots?.find(slot=>slot.id===id)?.uv
  return {id,color:colorsFor(props.table)[color].swatch,x:uv?.[0]??u+scale.value*x,y:uv?.[1]??v-scale.value*y}
}))
const half=computed(()=>props.table.marker_size_mm*scale.value/2+2)
// Match the printed legends. The three closely spaced lower tags have no room
// for overlay labels on their right. Keep stones visible at the drop centres.
function legend(id:number) {
  if(!printed.value)return {x:half.value+5,y:5}
  const below=[4,5,6,8].includes(id)
  return {x:below?0:half.value+11,y:below?half.value+15:5,'text-anchor':'middle'}
}
// Only draw this overlay on the rectified 640 × 480 view from prepare_front.
const points=computed(()=>props.table.marker_xy.map(([x,y],i)=>{
  const corners=props.table.marker_corners?.[i]
  if(corners) [x,y]=[0,1].map(k=>corners.reduce((sum,p)=>sum+p[k],0)/4)
  const id=i+1
  const [u,v]=props.board.preview?.origin??[240,240]
  return {id, x:u+scale.value*x,y:v-scale.value*y,
    color:!props.board.ids.includes(id)?'#ff8e81':id>6?'#61efb2':props.board.fit_ids.includes(id)?'#a1c9ff':'#ffca66'}
}))
</script>

<template>
  <g v-for="mark in points" :key="mark.id" :transform="'translate('+mark.x+' '+mark.y+')'" :color="mark.color">
    <rect class="fiducial" :x="-half" :y="-half" :width="half*2" :height="half*2" rx="2"/>
    <text v-bind="legend(mark.id)" class="tag">{{ String(mark.id).padStart(2,'0') }}</text>
  </g>
  <g v-for="d in drops" :key="'drop-'+d.id" :transform="'translate('+d.x+' '+d.y+')'" :color="d.color" pointer-events="none" data-testid="camera-drop">
    <circle :r="(printed?.circleRadius??FIXED_CLEARANCE_MM)*scale" stroke="currentColor" stroke-width="2" stroke-dasharray="5 3" fill="none"/>
    <path d="M-6 0H6 M0-6V6" stroke="currentColor" stroke-width="2"/>
    <text v-if="!printed" x="6" y="-7" class="tag" style="fill:currentColor">{{d.id}}号</text>
  </g>
</template>

<style scoped>
.fiducial { stroke:currentColor; stroke-width:2; fill:none; }
.tag { fill:currentColor; paint-order:stroke; stroke:#121d29; stroke-width:4; font:600 15px var(--mono); }
</style>
