<script setup lang="ts">
import { computed } from 'vue'
import type { TableCheck } from '../services/colorSort'
import { contexts } from '../services/colorSort'

// The gateway returns sample corners in camera pixels, never rectified board coordinates.
const props=defineProps<{quality:TableCheck['quality']}>()
const patches=computed(()=>{
  const q=props.quality
  const outlines=new Map<string,string>()
  for(const reading of (!q ? [] : 'context' in q ? [q] : Object.values(q))){
    if(reading?.gray_quad_uv?.length!==4)continue
    const points=reading.gray_quad_uv.map(p=>p.join(',')).join(' ')
    const title=contexts[reading.context]
    outlines.set(points,outlines.has(points)?outlines.get(points)+'、'+title:title)
  }
  return [...outlines]
})
</script>

<template>
  <polygon v-for="[points,label] in patches" :key="points" :points="points" fill="none"
           stroke="#68f6ea" stroke-width="2" data-testid="gray-projection">
    <title>{{ label }}灰块采样范围</title>
  </polygon>
</template>
