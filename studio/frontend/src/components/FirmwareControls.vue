<script setup lang="ts">
import { computed } from 'vue'
import { Laptop, LockKeyholeOpen, Radio, ArrowLeft, Square, Link2, LoaderCircle, ScanLine } from 'lucide-vue-next'
import { isFactoryControl, supportsLeaderPreview, type FollowerFirmware, type TakeoverPreflight } from '../types/studio'

const props = defineProps<{
  board?: FollowerFirmware
  paired: boolean
  state: { title: string; note: string; tone: string }
  disabled: boolean
  switching: boolean
  allowFollow: boolean
  allowPreview: boolean
  preflight?: TakeoverPreflight
}>()
defineEmits<{
  unlock: []
  follow: []
  preview: []
  computer: []
  stop: []
  settings: []
}>()
const following = computed(() => props.board?.mode === 'following')
const waiting = computed(() => props.board?.mode === 'listening')
const computer = computed(() => !!props.board && !isFactoryControl(props.board) && ['pc', 'idle', 'locked'].includes(props.board.mode))
const clearance = (mm: number | null) => mm == null ? '—' : mm.toFixed(2)
const parts: Record<string, string> = {
  base_link: '底座', link1: '肩部支架', link2: '大臂', link3: '小臂', link4: '手腕', link5: '腕部转轴',
  camera_link: '相机', gripper_base_link: '夹爪底座', gripper_link: '夹爪组件',
  left_jaw_link: '左夹指', right_jaw_link: '右夹指', table: '桌面',
}
const note = computed(() => props.state.note.replace(/\b[a-z][a-z0-9_]*\b/g, key => parts[key] ?? key))
</script>

<template>
  <section class="control-choice" aria-label="控制方式">
    <div class="choice-title">
      <h3>控制方式</h3>
      <button v-if="paired && board && supportsLeaderPreview(board) && !board.authorized && ['idle', 'pc'].includes(board.mode)"
        data-testid="preview-leader" :disabled="!allowPreview" @click="$emit('preview')"
        :title="board.direct_follow ? '只显示两臂位置，不请求上电或跟随' : '只监听主臂，检查目标和路径，不请求上电或跟随'"
        ><ScanLine /> {{ board.direct_follow ? '主臂预览' : '主臂预检' }}</button>
      <span v-else-if="paired">主臂已配对</span>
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
    <p v-if="board?.direct_follow" class="direct-warning" data-testid="direct-warning">
      <template v-if="board.gradual_supported">主从模式无几何防碰撞，不限制两臂姿态差。渐进对齐后，跟随不额外限速。</template>
      <template v-else>主从模式无几何防碰撞，跟随不额外限速。接管后从臂会立即跟随主臂，姿态差大时可能突然动作。</template>
      <strong v-if="board.autonomous_follow" data-testid="autonomous-warning">关闭页面或断开串口不会停止跟随。</strong>
    </p>
    <div role="status" class="control-state" :class="state.tone">
      <strong data-testid="control-title">
        <LoaderCircle v-if="switching || (following && board?.aligning)" class="animate-spin" />{{ state.title }}
      </strong>
      <p data-testid="control-note">{{ note }}</p>
      <div v-if="preflight && waiting && !switching" data-testid="preflight-result"
        :data-stage="preflight.stage" class="readings">
        <table :aria-label="board?.direct_follow ? '两臂位置' : '接管姿态与模型净距'">
          <thead><tr><th>姿态</th><th>J3 肘</th><th>J4 腕</th><th v-if="!board?.direct_follow">净距 mm</th></tr></thead>
          <tbody>
            <tr data-testid="preflight-start" :class="{ blocked: preflight.stage === 'start' }">
              <th>从臂起姿</th><td>{{ preflight.start[2] }}</td><td>{{ preflight.start[3] }}</td>
              <td v-if="!board?.direct_follow">{{ clearance(preflight.start_mm) }}</td>
            </tr>
            <tr data-testid="preflight-target" :class="{ blocked: preflight.stage === 'target' }">
              <th>主臂目标</th><td>{{ preflight.target[2] }}</td><td>{{ preflight.target[3] }}</td>
              <td v-if="!board?.direct_follow">{{ clearance(preflight.target_mm) }}</td>
            </tr>
          </tbody>
        </table>
        <details>
          <summary>查看六轴读数 · ticks</summary>
          <div>从臂 {{ preflight.start.join(' · ') }}</div>
          <div>目标 {{ preflight.target.join(' · ') }}</div>
        </details>
        <small>主臂目标按从臂坐标换算，不会自动跟随。</small>
      </div>
      <p v-if="board && !supportsLeaderPreview(board) && board.mode !== 'unknown'" data-testid="upgrade-note">
        当前仅支持小幅偏差（±80 ticks）。升级从臂固件后可平滑对齐更大差距。
      </p>
      <button v-if="board?.mode === 'locked'" class="unlock" data-testid="unlock"
        :disabled="disabled" @click="$emit('unlock')"><LockKeyholeOpen />{{ isFactoryControl(board) ? '由工控台接管' : '解除锁定' }}</button>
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
.choice-title button { display: inline-flex; align-items: center; gap: 5px; color: #9ac4ff; padding: 0 4px; min-height: 24px; }
.control-choice :deep(svg) { width: 15px; height: 15px; }
.mode-switch { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.mode-switch button { min-height: 36px; border: 1px solid #444e5e; background: #292f39; font-weight: 600; }
.mode-switch button[aria-pressed=true] { background: #203959; border-color: #4a85dc; color: #b4d5ff; opacity: 1; }
.direct-warning { color: #f6be61; margin: 9px 0 0; font-size: 13px; line-height: 1.5; }
.direct-warning strong { display: block; }
.control-state {
  --accent: #9abfff; margin-top: 10px; padding: 10px 12px; background: #131920;
  border-left: 3px solid var(--accent); border-radius: 6px;
}
.control-state.ready { --accent: #63d6a5; }
.control-state.attention { --accent: #f6be61; }
.control-state.danger { --accent: #ff8888; }
.control-state strong { color: var(--accent); }
.control-state p { font-size: 13px; margin: 4px 0 0; color: #bcc8d7; line-height: 1.55; overflow-wrap: anywhere; }
.readings { border-top: 1px solid var(--line); padding-top: 6px; margin-top: 8px; }
.readings table { width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; }
.readings th, .readings td { padding: 2px 0; text-align: right; font-weight: 500; }
.readings th:first-child { text-align: left; }
.readings thead, .readings small { color: #a9b8cb; font-size: 11px; }
.readings details { margin-top: 5px; font-size: 12px; font-variant-numeric: tabular-nums; }
.readings summary { cursor: pointer; color: #9ac4ff; }
.readings .blocked { color: var(--accent); }
.control-state button { margin-top: 9px; width: 100%; background: #2b3543; border: 1px solid #45546a; }
.control-state .unlock { background: #235aba; color: white; border-color: #4986df; }
.control-state button:enabled:hover { filter: brightness(1.17); }
</style>
