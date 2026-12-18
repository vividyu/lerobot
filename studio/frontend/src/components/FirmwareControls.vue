<script setup lang="ts">
import { computed } from 'vue'
import { Laptop, LockKeyholeOpen, Radio, ArrowLeft, Square, Link2, LoaderCircle } from 'lucide-vue-next'
import type { FollowerFirmware } from '../types/studio'

const props = defineProps<{
  board?: FollowerFirmware
  paired: boolean
  state: { title: string; note: string; tone: string }
  disabled: boolean
  switching: boolean
  allowFollow: boolean
}>()
defineEmits<{
  unlock: []
  follow: []
  computer: []
  stop: []
  settings: []
}>()
const following = computed(() => props.board?.mode === 'following')
const waiting = computed(() => props.board?.mode === 'listening')
const computer = computed(() => !!props.board && ['pc', 'idle', 'locked'].includes(props.board.mode))
</script>

<template>
  <section class="control-choice" aria-label="控制方式">
    <div class="choice-title">
      <h3>控制方式</h3>
      <span v-if="paired">主臂已配对</span>
      <button v-else data-testid="pairing-link" @click="$emit('settings')"><Link2 /> 配对主臂</button>
    </div>
    <div class="mode-switch">
      <button
        data-testid="mode-pc" :aria-pressed="computer"
        :disabled="disabled || (!following && !waiting)"
        @click="following ? $emit('computer') : $emit('stop')"
      ><Laptop />电脑控制</button>
      <button
        data-testid="mode-follow" :aria-pressed="following"
        :disabled="!allowFollow" @click="$emit('follow')"
      ><Radio />主从控制</button>
    </div>
    <div role="status" class="control-state" :class="state.tone">
      <strong data-testid="control-title">
        <LoaderCircle v-if="switching || (following && board?.aligning)" class="animate-spin" />{{ state.title }}
      </strong>
      <p data-testid="control-note">{{ state.note }}</p>
      <p v-if="board && !board.gradual_supported && board.mode !== 'unknown'" data-testid="upgrade-note">
        当前仅支持小幅偏差（±80 ticks）。升级从臂固件后可平滑对齐更大差距。
      </p>
      <button v-if="board?.mode === 'locked'" class="unlock" data-testid="unlock"
        :disabled="disabled" @click="$emit('unlock')"><LockKeyholeOpen />解除锁定</button>
      <button v-else-if="following" data-testid="stop-follow" :disabled="disabled"
        @click="$emit('stop')"><Square />只停止跟随</button>
      <button v-else-if="waiting && !switching" data-testid="return-pc" :disabled="disabled"
        @click="$emit('stop')"><ArrowLeft />返回电脑控制</button>
    </div>
  </section>
</template>

<style scoped>
.control-choice { padding: 14px 13px 14px 17px; border-bottom: 1px solid var(--line); }
.choice-title, .control-state strong { display: flex; align-items: center; gap: 6px; }
.choice-title { justify-content: space-between; margin-bottom: 9px; }
.choice-title h3, .control-state strong { font-weight: 600; }
.choice-title span, .choice-title button { color: #a9b8cb; font-size: 12px; }
.choice-title button { color: #9ac4ff; padding: 0 4px; min-height: 24px; }
.control-choice :deep(svg) { width: 15px; height: 15px; }
.mode-switch { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.mode-switch button { min-height: 36px; border: 1px solid #444e5e; background: #292f39; font-weight: 600; }
.mode-switch button[aria-pressed=true] { background: #203959; border-color: #4a85dc; color: #b4d5ff; opacity: 1; }
.control-state {
  --accent: #9abfff; margin-top: 10px; padding: 10px 12px; background: #131920;
  border-left: 3px solid var(--accent); border-radius: 6px;
}
.control-state.ready { --accent: #63d6a5; }
.control-state.attention { --accent: #f6be61; }
.control-state.danger { --accent: #ff8888; }
.control-state strong { color: var(--accent); }
.control-state p { font-size: 13px; margin: 4px 0 0; color: #bcc8d7; line-height: 1.55; overflow-wrap: anywhere; }
.control-state button { margin-top: 9px; width: 100%; background: #2b3543; border: 1px solid #45546a; }
.control-state .unlock { background: #235aba; color: white; border-color: #4986df; }
.control-state button:enabled:hover { filter: brightness(1.17); }
</style>
