import { ref, shallowRef, watch } from 'vue'
import { newControlId, studioApi, StudioRequestError } from './studioApi'
import { supportsLeaderPreview, v1Firmware, type FollowerFirmware, type TelemetrySnapshot } from '../types/studio'

type Mode = FollowerFirmware['mode']
type Transfer = {
  id: string
  controller: AbortController
  deadline: number
  requestedPower: boolean
  stopRequested?: boolean
}

const NO_SIGNAL = '没收到已配对主臂的信号。请返回电脑控制，检查主臂电源后重试。'

// HTTP replies identify the expected session. Only the live socket can supply
// a page-bound token for that session. Never promote an HTTP snapshot to a frame.
export function useArmSwitch(syncPreview: (ticks: number[]) => void, requestStop: () => Promise<void>) {
  const frame = shallowRef<TelemetrySnapshot>()
  const progress = ref('')
  const failure = ref('')
  // Only the window that requested this listener may start live checks.
  const previewSession = ref<number>()
  let receivedAt = 0
  let transfer: Transfer | undefined

  function receive(snap: TelemetrySnapshot) {
    if (previewSession.value !== snap.firmware?.session || snap.estop || snap.firmware?.authorized) {
      previewSession.value = undefined
    }
    receivedAt = performance.now()
    frame.value = snap
  }

  function clear() {
    previewSession.value = undefined
    frame.value = undefined
    cancel()
  }

  function cancelForStop() {
    previewSession.value = undefined
    if (transfer) transfer.stopRequested = true
    cancel()
  }

  function cancel() {
    const op = transfer
    if (!op || op.controller.signal.aborted) return
    op.controller.abort()
    void studioApi.cancelHandover(op.id).catch(() => {
      if (transfer === op && failure.value && !op.stopRequested) failure.value += ' 无法确认切换是否已停止，请检查设备并重发急停。'
    })
  }

  // A timer bounds a silent socket. A wall-clock check on every frame also
  // prevents a background tab's delayed timer from extending an approval.
  function matching(session: number, mode: Mode, authorized: boolean, freshRadio = false) {
    const snap = frame.value
    if (!snap || performance.now() - receivedAt > 550) return
    const board = v1Firmware(snap)
    if (!board || board.session !== session || board.mode !== mode || board.authorized !== authorized ||
        snap.estop || !snap.pulse_owner || !snap.pulse_token || snap.state !== 'IDLE_MONITOR') return
    if (freshRadio && (!board.fresh || snap.telemetry_stale)) return
    return snap
  }

  function requireFrame(session: number, mode: Mode, authorized: boolean, radio = false) {
    const snap = matching(session, mode, authorized, radio)
    if (!snap) throw new Error('从臂连接或状态已变化，请核对后重试。')
    return snap
  }

  function waitFor(session: number, mode: Mode, authorized = false, radio = false, op?: Transfer) {
    const until = Math.min(op?.deadline ?? Infinity, performance.now() + (radio ? 2000 : 1200))
    return new Promise<TelemetrySnapshot>((resolve, reject) => {
      const signal = op?.controller.signal
      let elapsed = false
      const timeout = window.setTimeout(() => {
        elapsed = true
        check()
      }, Math.max(1, Math.ceil(until - performance.now())))
      const stop = watch(frame, check, { flush: 'sync' })
      signal?.addEventListener('abort', check)
      function check() {
        const snap = matching(session, mode, authorized, radio)
        const expired = elapsed || performance.now() >= until
        const interrupted = signal?.aborted || !frame.value
        if (!interrupted && !expired && !snap) return
        window.clearTimeout(timeout)
        stop()
        signal?.removeEventListener('abort', check)
        if (interrupted) reject(new Error('切换已中止，请核对从臂状态。'))
        else if (expired || !snap) reject(new Error(radio ? NO_SIGNAL : '未收到从臂最新状态，请检查连接。'))
        else resolve(snap)
      }
      check()
    })
  }

  function expected(reply: TelemetrySnapshot, mode: Mode, authorized = false) {
    const board = v1Firmware(reply)
    if (!board || board.mode !== mode || board.authorized !== authorized || reply.estop) {
      throw new Error(reply.error || '从臂没有确认本次操作。')
    }
    return board.session
  }

  // Used after a deliberate connection/unlock and for "only stop following".
  // Do not run this in a reactive watcher or resurrect an old page's control.
  async function prepareComputer(session: number, mode: Mode, authorized = false) {
    if (mode === 'idle') await waitFor(session, 'idle')
    const start = requireFrame(session, mode, authorized)
    const reply = await studioApi.controlFollower('pc', session, start.pulse_token)
    const next = expected(reply, 'pc')
    await waitFor(next, 'pc')
    return next
  }

  async function previewLeader(start: FollowerFirmware, peer: string) {
    if (!supportsLeaderPreview(start) || start.authorized || !['pc', 'idle'].includes(start.mode) || transfer) return
    const first = requireFrame(start.session, start.mode, false)
    failure.value = ''
    const reply = await studioApi.controlFollower('listen', start.session, first.pulse_token, undefined, peer)
    const session = expected(reply, 'listening')
    await waitFor(session, 'listening')
    previewSession.value = session
  }

  async function checkTarget(session: number, signal: AbortSignal, handoverId?: string) {
    const snap = requireFrame(session, 'listening', false, true)
    if (!snap.pulse_token || !snap.firmware || !supportsLeaderPreview(snap.firmware)) {
      throw new Error('主臂位置不可用，请重新连接。')
    }
    const direct = snap.firmware.direct_follow === true
    const report = await studioApi.preflight(session, snap.pulse_token, signal, handoverId)
    const latest = requireFrame(session, 'listening', false, true)
    const policyMatches = direct
      ? report.direct_follow === true && report.stage === 'direct' && report.ok === true &&
        report.start_mm === null && report.target_mm === null && report.unfolding === false
      : !report.direct_follow && ['ready', 'start', 'target', 'path', 'limits'].includes(report.stage) &&
        report.ok === (report.stage === 'ready') &&
        (!report.ok || (report.start_mm !== null && report.target_mm !== null))
    const ticks = (values: number[]) => Array.isArray(values) && values.length === 6 && values.every(Number.isInteger)
    if (document.hidden || signal.aborted || report.session !== session || !Number.isFinite(report.sampled_at) ||
        Math.abs(Date.now() - report.sampled_at * 1000) >= 600 ||
        !ticks(report.start) || !ticks(report.target) || typeof report.ok !== 'boolean' ||
        typeof report.message !== 'string' || typeof report.unfolding !== 'boolean' ||
        (report.start_mm !== null && !Number.isFinite(report.start_mm)) ||
        (report.target_mm !== null && !Number.isFinite(report.target_mm)) ||
        !latest.firmware || latest.firmware.gradual_supported !== snap.firmware.gradual_supported ||
        (latest.firmware.direct_follow === true) !== direct || !policyMatches) {
      throw new Error('主臂数据过期或不完整，请等待更新。')
    }
    return report
  }

  async function switchMode(start: FollowerFirmware, peer: string | undefined) {
    if (transfer) return
    failure.value = ''
    const op: Transfer = {
      id: newControlId(), controller: new AbortController(), requestedPower: false,
      deadline: performance.now() + 3800,
    }
    transfer = op
    const { signal } = op.controller
    const timer = window.setTimeout(() => {
      failure.value = '切换超时，请检查从臂状态。'
      cancel()
    }, 3800)
    const guard = () => {
      if (signal.aborted || performance.now() >= op.deadline) throw new Error('切换已中止，请核对从臂状态。')
    }
    try {
      const first = requireFrame(start.session, start.mode, start.authorized)
      const mode = peer ? 'listening' : 'pc'
      progress.value = peer ? '正在检查主臂信号' : '正在停止跟随'
      const reply = await studioApi.controlFollower(peer ? 'listen' : 'pc', start.session,
        first.pulse_token, op.id, peer, signal)
      const session = expected(reply, mode)
      guard()
      if (!peer) {
        progress.value = '正在同步从臂位置'
        // Older boards may still be draining a position reply from the previous mode.
        await new Promise(resolve => window.setTimeout(resolve, 80))
      }
      await waitFor(session, mode, false, !!peer, op)
      guard()
      progress.value = '正在读取从臂位置'
      const sample = await studioApi.readPosition(signal)
      if (expected(sample, mode) !== session || sample.telemetry_stale || sample.follower_ticks?.length !== 6) {
        throw new Error('从臂位置未更新，本次切换已取消。')
      }
      guard()
      syncPreview(sample.follower_ticks)
      if (peer && supportsLeaderPreview(start)) {
        progress.value = start.direct_follow ? '正在读取主臂目标' : '正在预检主臂目标和接管路径'
        // This transfer never uses the monitoring panel's earlier verdict.
        const report = await checkTarget(session, signal, op.id)
        guard()
        if (!report.ok) {
          previewSession.value = session
          throw new Error('接管检查未通过 · ' + report.message)
        }
      }
      const ready = requireFrame(session, mode, false, !!peer)
      progress.value = '正在请求从臂上电'
      op.requestedPower = true
      const powered = await studioApi.setTorque(true, session, ready.pulse_token, op.id, signal)
      const active = expected(powered, mode, true)
      guard()
      await waitFor(active, mode, true, false, op)
      guard()
      if (!peer) return
      const owner = requireFrame(active, mode, true, true)
      progress.value = start.direct_follow ? '正在刷新两臂位置'
        : start.gradual_supported ? '正在检查姿态和路径' : '正在核对两臂姿态'
      const following = await studioApi.controlFollower('follow', active, owner.pulse_token, op.id, undefined, signal)
      await waitFor(expected(following, 'following', true), 'following', true, false, op)
      guard()
    } catch (err) {
      window.clearTimeout(timer)
      const interrupted = signal.aborted
      if (!interrupted) cancel()
      const detail = interrupted && !(err instanceof StudioRequestError)
        ? frame.value?.error
        : err instanceof Error ? err.message : String(err)
      failure.value = detail || failure.value || '切换中断，请检查从臂状态。'
      // The gateway cancels incomplete transfers. Once autonomous follow is
      // committed, losing the response or closing this page must not stop it.
      if (op.requestedPower && !(peer && start.autonomous_follow) && !op.stopRequested && !frame.value?.estop) {
        op.stopRequested = true
        await requestStop()
      }
      throw new Error(failure.value)
    } finally {
      window.clearTimeout(timer)
      transfer = undefined
      progress.value = ''
    }
  }
  return {
    receive, clear, cancel, cancelForStop, progress, failure, prepareComputer, requireFrame, switchMode,
    previewSession, previewLeader, checkTarget,
  }
}
