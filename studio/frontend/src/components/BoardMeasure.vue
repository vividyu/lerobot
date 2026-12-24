<script setup lang="ts">
import { ref, watch } from 'vue'

// Converted coordinates may be temporarily empty while typing. Do not turn that
// editing state into a zero axis offset or send NaN to the drawing and planner.
const props=defineProps<{ value:number }>()
const emit=defineEmits<{ changeValue:[value:number]; incomplete:[value:boolean] }>()
const empty=ref(false)
watch(empty,value=>emit('incomplete',value))
function update(event:Event){
  const n=(event.target as HTMLInputElement).valueAsNumber
  empty.value=!Number.isFinite(n)
  if(!empty.value)emit('changeValue',n)
}
</script>

<template>
  <input type="number" step="any" min="0" :value="empty?'':props.value" @input="update" @blur="empty=false">
</template>
