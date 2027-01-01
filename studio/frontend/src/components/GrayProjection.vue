<script setup lang="ts">
import { computed } from 'vue'
import type { TableCheck } from '../services/colorSort'
import { contexts, qualityReadings } from '../services/colorSort'

// The gateway returns sample corners in camera pixels, never rectified board coordinates.
const props=defineProps<{quality:TableCheck['quality']}>()
const patches=computed(()=>{
  const outlines=new Map<string,{ok:boolean; labels:string[]}>()
  for(const reading of qualityReadings(props.quality)){
    const regions=reading.gray_regions?.length ? reading.gray_regions :
      reading.gray_quad_uv ? [{quad_uv:reading.gray_quad_uv,ok:reading.ok,reason:reading.reason}] : []
    for(const region of regions){
      if(region.quad_uv.length!==4)continue
      const points=region.quad_uv.map(p=>p.join(',')).join(' ')
      // Pick and drop often share samples. Draw them once and never cover a rejected one.
      const mark=outlines.get(points)??{ok:true,labels:[] as string[]}
      mark.ok &&= region.ok
      const title=contexts[reading.context]
      mark.labels.push(title+' · '+(region.ok?'有效采样':region.reason||'未采用'))
      outlines.set(points,mark)
    }
  }
  return [...outlines]
})
</script>

<template>
  <polygon v-for="[points,mark] in patches" :key="points" :points="points" fill="none"
           :stroke="mark.ok?'#03986e':'#dc2626'" :stroke-dasharray="mark.ok?undefined:'4 2'"
           stroke-width="1.6" vector-effect="non-scaling-stroke"
           :data-testid="mark.ok?'gray-projection':'gray-region-alert'">
    <title>{{ mark.labels.join(' / ') }}</title>
  </polygon>
</template>
