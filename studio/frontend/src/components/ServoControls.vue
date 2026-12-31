<script setup lang="ts">
import { Home, Play, Power, PowerOff, RefreshCw, Square } from 'lucide-vue-next'
import type { TelemetrySnapshot, PhotoPlan } from '../types/studio'

defineProps<{
  telemetry: TelemetrySnapshot
  fresh: boolean
  canRead: boolean
  canPower: boolean
  canOperate: boolean
  canRelease: boolean
  returnPlan?: PhotoPlan
  returnExecutable?: boolean
  returnWorking?: boolean
  returnPending?: string
  returnDanger?: string
  returnMessage?: string
}>()

const emit = defineEmits<{
  (e: 'read'): void
  (e: 'torque', enable: boolean): void
  (e: 'home'): void
  (e: 'execute-return'): void
  (e: 'cancel-return'): void
}>()

</script>

<template>
  <div class="tool-forms">
    <section>
      <h3 class="flex items-center justify-between">
        从臂操作
        <span class="text-xs" :class="fresh ? 'text-emerald-400' : 'text-slate-400'">
          ● {{ fresh ? '从臂在线' : telemetry.follower_connected ? '位置未更新' : '从臂离线' }}
        </span>
      </h3>
      <div class="grid grid-cols-2 gap-1.5">
        <button class="btn-industrial" data-testid="torque-on" :disabled="!canPower" @click="emit('torque', true)">
          <Power class="w-3.5 h-3.5 text-emerald-400" /> 全部上电
        </button>
        <button class="btn-industrial" data-testid="torque-off" :disabled="!canRelease" @click="emit('torque', false)">
          <PowerOff class="w-3.5 h-3.5 text-amber-400" /> 全部掉电
        </button>
        <button class="btn-industrial" data-testid="read-position" :disabled="!canRead" @click="emit('read')">
          <RefreshCw class="w-3.5 h-3.5 text-cyan-400" /> 读取位置
        </button>
        <button
          class="btn-industrial"
          :disabled="!canOperate"
          title="规划返回已保存的待命位，保持夹爪开度"
          @click="emit('home')"
        >
          <Home class="w-3.5 h-3.5 text-sky-400" /> 全部回中
        </button>
      </div>
      <div class="text-xs text-slate-400" role="status">
        {{ telemetry.torque_requested == null
          ? telemetry.follower_connected ? '舵机实际出力未知' : '连接从臂后可操作'
          : telemetry.torque_requested ? '已请求全部上电' : '已请求全部掉电' }}
        {{ telemetry.torque_requested != null && !telemetry.torque_verified ? ' · 舵机未确认' : '' }}
      </div>
      <div
        v-if="returnPlan || returnDanger || returnMessage"
        class="col-span-2 rounded border border-slate-700/70 bg-slate-900/70 p-2 space-y-1.5 text-xs"
      >
        <template v-if="returnPlan">
          <div class="flex items-center justify-between text-slate-200 font-medium">
            <span>{{ returnPlan.state === 'planning' ? '正在规划' : '返程目标' }} · {{ returnPlan.destination_label }}</span>
            <span v-if="returnPlan.state === 'executing'" class="text-amber-300 font-mono">
              {{ Math.round(telemetry.motion_progress * 100) }}%
            </span>
          </div>
          <div v-if="returnPlan.pick_exit" class="text-amber-300">
            先垂直抬升，再返回{{ returnPlan.destination_label }}。
          </div>
          <div v-else-if="returnPlan.return_scene" class="text-slate-300">
            {{ returnPlan.return_scene }} · 保持夹爪开度
          </div>
          <div v-if="returnPlan.elbow_departure" class="text-amber-300">
            先单独抬肘，再返回{{ returnPlan.destination_label }}。
          </div>
          <div v-if="returnPlan.warnings?.length" class="text-amber-300">{{ returnPlan.warnings.join(' · ') }}</div>
          <div v-if="returnPlan.trajectory" class="text-[11px] text-slate-400 font-mono">
            {{ returnPlan.kind === 'direct' ? '直达' : '绕行' }} · {{ returnPlan.length_mm }} mm ·
            {{ returnPlan.duration_s?.toFixed(2) }} s · {{ returnPlan.elbow_departure || returnPlan.pick_exit ? '脱离后净距' : '净距' }}
            {{ returnPlan.min_clearance_mm != null ? `≥ ${returnPlan.min_clearance_mm} mm` : '未计算' }}
          </div>
          <div
            v-if="returnPlan.message"
            :class="returnPlan.state === 'completed' ? 'text-emerald-300' : 'text-amber-300'"
          >
            {{ returnPlan.message }}
          </div>
          <div v-else-if="returnPlan.reasons.length" class="text-amber-300">
            仅预演 · {{ returnPlan.reasons.join(' · ') }}
          </div>
          <div v-else-if="returnPlan.state === 'ready'" class="text-emerald-300">
            {{ returnExecutable ? '路径已规划，可执行返程' : '请确认从臂已就绪' }}
          </div>
          <button
            v-if="returnWorking"
            class="btn-industrial w-full !bg-rose-950/80 !text-rose-300 !border-rose-700/70"
            :disabled="!!returnPending"
            @click="emit('cancel-return')"
          >
            <Square class="w-3.5 h-3.5" /> {{ returnPlan.state === 'executing' ? '停止返程运动' : '取消规划' }}
          </button>
          <button
            v-else-if="returnPlan.state === 'ready'"
            class="btn-industrial w-full caution"
            :disabled="!returnExecutable"
            @click="emit('execute-return')"
          >
            <Play class="w-3.5 h-3.5" /> 执行返程 · {{ returnPlan.destination_label }}
          </button>
        </template>
        <div v-if="returnDanger" class="text-rose-400">{{ returnDanger }}</div>
        <div v-else-if="returnMessage && !returnPlan" class="text-emerald-300">{{ returnMessage }}</div>
      </div>
    </section>
  </div>
</template>
