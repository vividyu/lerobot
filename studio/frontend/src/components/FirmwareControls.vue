<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { Laptop, LockKeyholeOpen, Power, Radio, Square } from 'lucide-vue-next'
import { firmwareModes, type FirmwareAction, type FollowerFirmware } from '../types/studio'

const props = defineProps<{
  board: FollowerFirmware
  online: boolean
  disabled: boolean
  fresh: boolean
  pulseError: boolean
  pulseOwner: boolean
  stopPending: boolean
}>()
const emit = defineEmits<{
  action: [action: FirmwareAction, mac?: string]
  power: []
}>()
const mac = ref(props.board.mac || '')
watch(() => props.board.mac, (v) => {
  if (v) mac.value = v
})
const normalized = computed(() => {
  const value = mac.value.trim().toUpperCase()
  if (!/^(?:[\dA-F]{12}|(?:[\dA-F]{2}:){5}[\dA-F]{2}|(?:[\dA-F]{2}-){5}[\dA-F]{2})$/.test(value)) return ''
  const hex = value.replace(/[:-]/g, '')
  if (hex === '000000000000' || (parseInt(hex.slice(0, 2), 16) & 1)) return ''
  return hex.match(/../g)!.join(':')
})
const reasons: Record<number, string> = {
  2: '无线模块未就绪',
  4: '两臂姿态偏差过大',
  5: '通信超时',
  6: '数据异常',
  7: '传输错误',
  8: '开机或急停锁存',
}
const wireless = computed(() => ['listening', 'verifying', 'following'].includes(props.board.mode))
</script>

<template>
  <div class="tool-forms">
    <section class="firmware">
      <h3 class="flex items-center justify-between">
        从臂控制权 <small class="mr-auto">V1</small>
        <span :class="!online || board.mode === 'unknown' ? 'err' : board.mode === 'locked' ? 'warn' : 'ok'">
          {{ !online ? '网关离线' : stopPending ? '急停待确认' : firmwareModes[board.mode] }}
        </span>
      </h3>
      <p v-if="!online" class="err">遥测中断，无法确认板端状态，请核实机械臂已停止。</p>
      <p v-else-if="stopPending || board.mode === 'unknown'" class="err">未收到板端确认。请重发急停，并现场核实机械臂已停止。</p>
      <template v-else-if="board.mode === 'locked'">
        <p class="warn">{{ reasons[board.fault] || '板端已锁存' }} · 解锁后仅进入空闲，不恢复旧动作。</p>
        <button class="btn-industrial w-full" :disabled="disabled" @click="emit('action', 'unlock')">
          <LockKeyholeOpen /> 解锁从臂
        </button>
      </template>
      <template v-else>
        <div class="flex justify-between text-xs">
          <span :class="board.authorized ? 'ok' : 'muted'">{{ board.authorized ? '本次已授权写入' : '未授权写入' }}</span>
          <span v-if="board.heartbeat_age_ms != null" :class="board.heartbeat_age_ms >= 450 ? 'warn' : 'muted'">
            板端心跳 {{ Math.round(board.heartbeat_age_ms) }} ms 前
          </span>
          <span v-else class="muted">暂无板端心跳</span>
        </div>
        <small v-if="!pulseOwner" class="warn">由其他页面或客户端维持心跳，本页不续期。</small>
        <small v-else-if="pulseError" class="err">网关未确认页面心跳</small>
        <small v-else-if="board.page_heartbeat_age_ms != null"
               :class="board.page_heartbeat_age_ms >= 600 ? 'warn' : 'muted'">
          页面心跳 {{ board.page_heartbeat_age_ms }} ms 前
        </small>
        <template v-if="wireless">
          <div class="flex justify-between text-xs text-slate-300">
            <span class="font-mono">CH {{ board.channel }} · {{ board.mac }}</span>
            <span :class="board.fresh ? 'ok' : 'warn'">{{ board.fresh ? '主臂在线' : '等待主臂数据' }}</span>
          </div>
          <div v-if="board.mode === 'listening'" class="grid grid-cols-2 gap-1.5">
            <button class="btn-industrial" :disabled="disabled || !fresh || !board.fresh || board.authorized" @click="emit('power')">
              <Power /> {{ board.authorized ? '已请求上电' : '从臂上电' }}
            </button>
          <button class="btn-industrial caution" :disabled="disabled || !pulseOwner || !fresh || !board.authorized || !board.fresh" @click="emit('action', 'follow')">
              <Radio /> 确认跟随
            </button>
          </div>
        </template>
        <p v-else-if="!board.radio_ready" class="warn">无线模块未就绪，可使用 PC 控制。</p>
        <template v-else>
          <div class="flex gap-1.5">
            <input
              v-model="mac" type="text" aria-label="主臂 MAC 地址" autocomplete="off" spellcheck="false"
              placeholder="主臂 MAC 地址" class="font-mono" :disabled="disabled"
            />
            <button
              class="btn-industrial shrink-0" :disabled="disabled || !normalized"
              title="仅接收指定主臂的无线数据，不启动跟随"
              @click="emit('action', 'listen', normalized)"
            >
              <Radio /> 无线监听
            </button>
          </div>
          <small v-if="mac && !normalized" class="warn">请输入有效的单播地址，例如 02:03:04:05:06:07</small>
        </template>
        <div class="flex gap-1.5">
          <button v-if="board.mode !== 'pc'" class="btn-industrial primary flex-1" :disabled="disabled" @click="emit('action', 'pc')">
            <Laptop /> 接管 PC 控制
          </button>
          <button v-if="board.mode !== 'idle'" class="btn-industrial flex-1" :disabled="disabled" @click="emit('action', 'idle')">
            <Square /> {{ board.mode === 'following' ? '停止跟随' : '切回空闲' }}
          </button>
        </div>
        <p v-if="board.mode === 'pc' && !board.authorized" class="meta">请先在舵机控制中上电，取得本轮运动授权。</p>
        <p v-else-if="wireless" class="meta">切换控制权不会卸力。请保持工控台在线，通信超时后需重新解锁。</p>
      </template>
    </section>
  </div>
</template>

<style scoped>
.tool-forms .firmware {
  gap: 9px;
}
.firmware p {
  font-size: 12px;
  line-height: 1.6;
}
.firmware h3 span {
  font-size: 13px;
}
</style>
