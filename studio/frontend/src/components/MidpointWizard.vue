<script setup lang="ts">
import { ref, watch } from 'vue'
import type { MidpointAction, MidpointSession } from '../types/studio'

const props = defineProps<{
  session?: MidpointSession | null
  canBegin: boolean
  busy: boolean
  estop: boolean
}>()
const emit = defineEmits<{ step: [action: MidpointAction, confirmed?: boolean] }>()
const disconnected = ref(false)
watch(() => props.session?.session_id, () => { disconnected.value = false })

function release() {
  if (window.confirm('请确认机械臂已固定。工控台将断开主从臂串口，交接期间无法通过工控台急停。确认释放？')) {
    emit('step', 'release', true)
  }
}

function cancel() {
  if (['released', 'invalid'].includes(props.session?.phase ?? '') &&
      !window.confirm('请确认原厂上位机已断开。退出后将保持离线，本次不核对校准结果。')) return
  emit('step', 'cancel', true)
}
</script>

<template>
  <div class="tool-forms">
    <section class="midpoint">
      <h3 class="flex items-center justify-between">
        舵机中位校准
        <small>{{ session?.port || '原厂工具' }}</small>
      </h3>
      <p>仅校准 ID1–ID4，排除 ID5、ID6。工控台只读取位置，不写入中位。</p>
      <template v-if="!session">
        <button class="btn-industrial" :disabled="!canBegin" @click="emit('step', 'begin')">
          1 / 5 · 记录端口和六轴位置
        </button>
        <p v-if="!canBegin">请在 PC 控制模式连接从臂，确认已复位急停且无任务运行。</p>
      </template>
      <template v-else>
        <p v-if="session.phase === 'invalid'" class="warning">上次校准记录损坏，已禁止自动连接。请确认原厂工具已断开后退出。</p>
        <template v-else>
          <table>
            <caption>位置对照 · ticks</caption>
            <thead><tr><th>轴</th><th>校准前</th><th>校准后</th><th>变化</th></tr></thead>
            <tbody>
              <tr v-for="(value, i) in session.before" :key="i" :class="{ passive: i > 3 }">
                <th>ID{{ i + 1 }}{{ i > 3 ? ' *' : '' }}</th>
                <td>{{ value }}</td>
                <td>{{ session.after?.[i] ?? '—' }}</td>
                <td>{{ session.after ? session.after[i] - value : '—' }}</td>
              </tr>
            </tbody>
          </table>
          <p>* 仅对照。校准期间暂停其他控制任务。</p>
        </template>
        <template v-if="session.phase === 'prepared'">
          <p class="warning">先固定机械臂，再释放串口。断开期间工控台无法急停。</p>
          <button class="btn-industrial" :disabled="busy || estop" @click="release">
            2 / 5 · 确认固定并释放串口
          </button>
        </template>
        <template v-else-if="session.phase === 'released'">
          <strong>3 / 5 · 已释放 {{ session.port }}</strong>
          <p>打开原厂 NexArm 上位机，连接 {{ session.port }}，按手册摆好中位后点击「校准中位」。完成后断开原厂连接。</p>
          <p class="warning">工控台不会自动重连，当前无法通过工控台急停。</p>
          <label class="flex items-center gap-2">
            <input v-model="disconnected" type="checkbox" /> 已校准并断开原厂工具，确认板端为 WiFi AP、无线跟随已关闭
          </label>
          <button class="btn-industrial" :disabled="busy || estop || !disconnected" @click="emit('step', 'reconnect', true)">
            4 / 5 · 重连 {{ session.port }} 并读取位置
          </button>
        </template>
        <template v-else-if="session.phase === 'verified'">
          <strong>5 / 5 · 已读取校准后的位置</strong>
          <p class="warning">请人工核对中位。再次运动前请复核待命位、拍照位和历史轨迹，原有记录均未修改。</p>
          <button class="btn-industrial" :disabled="busy" @click="emit('step', 'finish')">已核对，结束校准</button>
        </template>
        <button v-if="session.phase !== 'verified'" class="btn-industrial" :disabled="busy" @click="cancel">退出向导</button>
      </template>
    </section>
  </div>
</template>

<style scoped>
.midpoint { font-size: 12px; line-height: 1.6; color: #aebaca; }
strong { color: #dcebf9; }
.warning { color: #f4c67a; }
table { width: 100%; text-align: right; font-variant-numeric: tabular-nums; }
caption, th:first-child { text-align: left; }
caption { padding-bottom: 6px; }
th, td { padding: 3px 5px; border-bottom: 1px solid var(--line); }
td { color: #dfebf9; }
.passive { opacity: .72; }
.midpoint input[type=checkbox] { width: 14px; height: 14px; }
</style>
