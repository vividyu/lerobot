<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, shallowRef } from 'vue'
import { Camera, Cable, Usb, X } from 'lucide-vue-next'
import { requestJson } from '../services/studioApi'
import { CAMERA_LABELS, type CameraName, type HardwareYamlConfig } from '../types/studio'

const bindingLabels = { manual: '手动按编号', model: '按 USB 型号自动匹配', index: '按保存编号' }
const stages = [
  ['enumerate', '启动及枚举'], ['open', '打开'], ['negotiate', '协商及复核'], ['warmup', '首帧预热'],
] as const
type StartupTimings = Partial<Record<typeof stages[number][0] | 'total', number>>

interface CameraInfo {
  state: 'idle' | 'starting' | 'online' | 'recovering' | 'releasing' | 'error'
  device: string | number | null
  index?: number | null
  identity: string
  expected_model?: string
  binding_mode?: keyof typeof bindingLabels
  configured_model?: string
  model_match?: boolean | null
  age_ms: number | null
  fps: number | null
  format: string
  requested?: string
  driver_fps?: number | null
  timings_ms?: StartupTimings
  width: number
  height: number
  reconnects: number
  interruptions: number
  error: string
  last_error?: string
  profile: string
  subscribers?: number
  thread_alive?: boolean
  releasing_ms?: number | null
  close_reason?: string
}
interface ArmInfo {
  port: string
  connected: boolean
  state: 'online' | 'offline' | 'stale' | 'unknown'
  age_ms: number | null
  disconnects: number
  error: string
}
interface Snapshot {
  cameras: Record<CameraName, CameraInfo>
  serial: Record<'leader' | 'follower', ArmInfo>
}
const props = defineProps<{
  yaml: HardwareYamlConfig
  locked: boolean
  confirmControl: (message: string, action: string, title: string) => Promise<boolean>
}>()
const emit = defineEmits<{ close: []; notify: [message: string, kind: 'ok' | 'warn' | 'err'] }>()
const cameraNames = ['front', 'wrist'] as const
const armNames = ['leader', 'follower'] as const
const states = {
  idle: '未采集', starting: '连接中', online: '正常', recovering: '恢复中', releasing: '释放中', error: '需注意',
  offline: '未连接', stale: '反馈过期', unknown: '待核实',
}
const data = shallowRef<Snapshot>()
const cameras = computed(() => {
  const snapshot = data.value
  if (!snapshot) return []
  return cameraNames.map(role => {
    const info = snapshot.cameras[role]
    const match = info.identity && info.configured_model ? info.model_match : null
    return { ...info, role, match }
  })
})
const searchLabel = computed(() => cameras.value.length && cameras.value.every(c => c.configured_model || c.expected_model)
  ? '重新查找原设备' : '重新查找双摄')
const failed = shallowRef(false)
const binding = shallowRef(false)
const canBind = computed(() => !!data.value && !binding.value && !props.locked &&
  Number(props.yaml.front_cam) !== Number(props.yaml.wrist_cam))
let timer = 0
let pending: AbortController | undefined
let disposed = false

function age(ms: number | null) {
  if (ms == null || ms < 0) return '暂无记录'
  if (ms < 1000) return Math.round(ms) + ' ms 前'
  if (ms < 60000) return (ms / 1000).toFixed(1) + ' 秒前'
  return Math.floor(ms / 60000) + ' 分钟前'
}

// Only read cached observations while this panel is open. Never probe or open a device here.
function refresh() {
  clearTimeout(timer)
  pending?.abort()
  if (disposed || document.hidden) return
  const request = pending = new AbortController()
  const timeout = window.setTimeout(() => request.abort(), 4000)
  requestJson<Snapshot>('/api/usb/diagnostics', { signal: request.signal, cache: 'no-store' })
    .then(snapshot => {
      if (pending !== request || disposed) return
      if (!snapshot.cameras?.front || !snapshot.cameras.wrist || !snapshot.serial?.leader || !snapshot.serial.follower) {
        throw Error('诊断数据缺失')
      }
      data.value = snapshot
      failed.value = false
    })
    .catch(() => {
      if (pending !== request || disposed) return
      data.value = undefined
      failed.value = true
    })
    .finally(() => {
      clearTimeout(timeout)
      if (!disposed && !document.hidden && pending === request) timer = window.setTimeout(refresh, failed.value ? 5000 : 2000)
    })
}
async function rebind(mode: 'auto' | 'manual' = 'auto') {
  if (!canBind.value) return
  const { front_cam, wrist_cam } = props.yaml
  const summary = cameras.value.map(c =>
    `${CAMERA_LABELS[c.role]} · 保存编号 ${props.yaml[`${c.role}_cam`]} / 当前编号 ${c.index ?? '—'} / 来源 ${c.identity || '未核实'}` +
    (c.configured_model ? ` / .env 型号 ${c.configured_model}` : c.expected_model ? ` / 预期型号 ${c.expected_model}` : '')
  ).join('\n')
  const confirmed = mode === 'auto'
    ? await props.confirmControl(
        `将关闭双摄预览，清除旧 USB 路径、识别结果和分拣计划。下次采集时按配置或记忆的型号查找，无法唯一匹配时保持未绑定。没有型号记录的摄像头将按保存编号查找。请核对画面和标定。\n${summary}`,
        '确认重新查找', searchLabel.value)
    : await props.confirmControl(
        `将关闭双摄预览并覆盖 USB 型号匹配，改为严格按已保存编号（全局 ${front_cam}、夹爪 ${wrist_cam}）手动绑定，同时清空旧识别结果与分拣计划。请确认编号无误，完成后先预览并复核标定。\n${summary}`,
        '确认手动重绑', '手动按编号重绑双摄')
  if (!confirmed || disposed || !canBind.value || props.yaml.front_cam !== front_cam || props.yaml.wrist_cam !== wrist_cam) return
  binding.value = true
  try {
    const response = await requestJson<{ message?: string }>('/api/usb/rebind', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
      signal: AbortSignal.timeout(10000),
    })
    emit('notify', response.message || '双摄绑定已更新，请重新检查全局和夹爪画面。', 'ok')
    refresh()
  } catch (error) {
    emit('notify', error instanceof Error ? error.message : '双摄绑定未完成', 'err')
  } finally {
    binding.value = false
  }
}
onMounted(() => {
  document.addEventListener('visibilitychange', refresh)
  refresh()
})
onBeforeUnmount(() => {
  disposed = true
  clearTimeout(timer)
  pending?.abort()
  document.removeEventListener('visibilitychange', refresh)
})
</script>

<template>
  <section class="usb-panel" aria-label="USB 设备诊断" data-testid="usb-diagnostics">
    <header>
      <Usb class="blue" /><h2>USB 设备诊断</h2>
      <small>每 2 秒更新 · 仅读取网关记录</small>
      <button title="关闭 USB 诊断" @click="emit('close')"><X /></button>
    </header>
    <div v-if="data" class="grid-devices">
      <article v-for="cam in cameras" :key="cam.role" :data-testid="'usb-' + cam.role">
        <h3><Camera />{{ CAMERA_LABELS[cam.role] }}<small>配置 {{ cam.device ?? '—' }} · 实际 {{ cam.index ?? '—' }}</small>
          <strong :class="cam.state">{{ states[cam.state] }}</strong>
        </h3>
        <dl>
          <dt>来源</dt><dd>{{ cam.identity || '尚未核实' }}</dd>
          <template v-if="cam.binding_mode">
            <dt>首次绑定</dt>
            <dd>{{ bindingLabels[cam.binding_mode] }}<span v-if="cam.binding_mode === 'manual' && cam.configured_model" class="warn"> · 已跳过型号筛选</span></dd>
          </template>
          <template v-if="cam.configured_model !== undefined">
            <dt>.env 型号</dt>
            <dd>{{ cam.configured_model || '未配置' }}
              <span v-if="cam.match === false" class="warn"> · 不匹配，请核对来源</span>
              <span v-else-if="cam.match" class="ok"> · 型号一致</span>
              <span v-else-if="cam.configured_model" class="muted"> · 待核对</span>
            </dd>
          </template>
          <template v-if="cam.expected_model && cam.expected_model !== cam.configured_model">
            <dt>预期型号</dt><dd>{{ cam.expected_model }}</dd>
          </template>
          <dt>采集</dt><dd>{{ cam.profile || '—' }}</dd>
          <template v-if="cam.state === 'releasing'">
            <dt>退场等待</dt><dd>{{ age(cam.releasing_ms ?? null) }}<template v-if="cam.close_reason"> · {{ cam.close_reason }}</template></dd>
          </template>
          <template v-if="cam.requested">
            <dt>请求格式</dt><dd>{{ cam.requested.replace(/native$/i, '驱动默认') }}</dd>
          </template>
          <dt>实际格式</dt>
          <dd v-if="cam.width || cam.format">
            <template v-if="cam.width">{{ cam.width }} × {{ cam.height }} · </template>{{ cam.format || '驱动未报告格式' }}
          </dd>
          <dd v-else>—</dd>
          <template v-if="cam.driver_fps != null">
            <dt>驱动帧率</dt><dd>{{ cam.driver_fps.toFixed(1) }} FPS</dd>
          </template>
          <dt>最新帧</dt><dd>{{ age(cam.age_ms) }}
            <template v-if="cam.fps != null"> · {{ cam.fps.toFixed(1) }} FPS</template>
          </dd>
          <dt>本次运行</dt><dd>中断 {{ cam.interruptions }} 次 · 重连 {{ cam.reconnects }} 次</dd>
        </dl>
        <div v-if="cam.timings_ms?.total != null" class="startup">
          <div>上次启动 {{ cam.timings_ms.total }} ms <small>含等待与重试</small></div>
          <template v-for="[key, label] in stages" :key="key">
            <span v-if="cam.timings_ms[key] != null">{{ label }} {{ cam.timings_ms[key] }} ms</span>
          </template>
        </div>
        <p v-if="cam.error" class="warn">{{ cam.error }}</p>
        <p v-else-if="cam.last_error" class="muted">最近中断 · {{ cam.last_error }}</p>
      </article>
      <article v-for="arm in armNames" :key="arm" :data-testid="'usb-' + arm">
        <h3><Cable />{{ arm === 'leader' ? '主臂' : '从臂' }}<small>{{ data.serial[arm].port || '未设置' }}</small>
          <strong :class="data.serial[arm].state">{{ states[data.serial[arm].state] }}</strong>
        </h3>
        <dl>
          <dt>有效通信</dt><dd>{{ age(data.serial[arm].age_ms) }}</dd>
          <dt>本次运行</dt><dd>掉线 {{ data.serial[arm].disconnects }} 次</dd>
        </dl>
        <p v-if="data.serial[arm].error" class="warn">{{ data.serial[arm].error }}</p>
      </article>
    </div>
    <p v-else-if="failed" class="warn">未获取到诊断数据，正在重试。请确认网关已更新。</p>
    <p v-else>正在读取网关记录…</p>
    <footer>
      <div>预期接线（未实测）<br /><small>2K 全局直连电脑，夹爪和两臂串口共用独立供电集线器。</small></div>
      <div class="rebind-actions">
        <button :disabled="!canBind" data-testid="usb-rebind" :title="locked ? '任务进行中，暂不能重新查找' : '按型号重新查找，无型号记录时使用保存编号'"
          @click="rebind('auto')">{{ binding ? '处理中…' : searchLabel }}</button>
        <button :disabled="!canBind" class="secondary" data-testid="usb-rebind-manual" :title="locked ? '任务进行中，暂不能手动重绑' : '按已保存的设备编号手动更换来源'"
          @click="rebind('manual')">手动按编号重绑</button>
      </div>
    </footer>
  </section>
</template>

<style scoped>
.usb-panel {
  position: absolute; z-index: 4; top: 12px; left: 12px; width: min(650px, calc(100% - 24px));
  max-height: calc(100% - 24px); background: var(--panel); border: 1px solid #424d5d;
  border-radius: 10px; box-shadow: 0 12px 32px #0007; padding: 0 16px 14px; overflow: auto;
  container-type: inline-size;
}
header, h3, footer { display: flex; gap: 8px; align-items: center; }
header { position: sticky; top: 0; background: var(--panel); padding: 10px 0; flex-wrap: wrap; }
h2, h3 { font-size: 15px; font-weight: 600; }
h3 { font-size: 14px; flex-wrap: wrap; }
header button, strong { margin-left: auto; }
strong, h3 small { font-size: 12px; font-weight: 400; color: var(--muted); }
.online { color: var(--green); }
.recovering, .releasing, .stale, .error { color: #ffbc51; }
.rebind-actions { display: flex; gap: 8px; flex-wrap: wrap; }
footer button.secondary { color: #d5dde8; background: #1e242c; border: 1px solid #3c4654; }
.grid-devices { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 10px; }
article { border: 1px solid var(--line); border-radius: 7px; background: #15191e; padding: 12px; overflow-wrap: anywhere; }
dl { display: grid; grid-template-columns: 62px minmax(0,1fr); gap: 4px 6px; margin-top: 10px; font-size: 13px; }
dt { color: var(--muted); }
dd { user-select: text; }
.startup { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 3px 8px; font-size: 12px;
  border-top: 1px solid var(--line); margin-top: 8px; padding-top: 7px; color: var(--muted); }
.startup div { grid-column: 1 / -1; color: #d5dde8; }
p { margin-top: 8px; }
footer { justify-content: space-between; flex-wrap: wrap; margin-top: 14px; }
footer button { color: #a9caff; background: #21334b; border: 1px solid #3a587d; }
@container (max-width: 520px) { .grid-devices { grid-template-columns: 1fr; } }
</style>
