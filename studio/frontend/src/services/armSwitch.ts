import { ref, shallowRef, watch } from 'vue'
import { newControlId, studioApi, StudioRequestError } from './studioApi'
import { v1Firmware, type FollowerFirmware, type TelemetrySnapshot } from '../types/studio'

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
  let receivedAt = 0
  let transfer: Transfer | undefined

  function receive(snap: TelemetrySnapshot) {
    receivedAt = performance.now()
    frame.value = snap
  }

  function clear() {
    frame.value = undefined
    cancel()
  }

  function cancelForStop() {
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
        // Discard the last radio mode's outstanding position reply (firmware drain = 60 ms).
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
      progress.value = start.gradual_supported ? '正在检查姿态和路径' : '正在核对两臂姿态'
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
      // A timeout may abort the HTTP response after the gateway has *finished*
      // the handover. Cancelling a finished transaction alone cannot stop it.
      if (op.requestedPower && !op.stopRequested && !frame.value?.estop) {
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
  return { receive, clear, cancel, cancelForStop, progress, failure, prepareComputer, requireFrame, switchMode }
}
