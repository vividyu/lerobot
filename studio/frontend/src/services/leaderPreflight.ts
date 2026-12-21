import { onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import type { TakeoverPreflight } from '../types/studio'

// The monitor owns no control commands. Fresh data can enable a button, never a transfer.
export function useLeaderPreflight(
  activeSession: () => number | undefined,
  check: (session: number, signal: AbortSignal) => Promise<TakeoverPreflight>,
) {
  const result = shallowRef<TakeoverPreflight>()
  const issue = ref('')
  const visible = ref(!document.hidden)
  const draining = ref(false)
  let pending: Promise<void> | undefined
  let controller: AbortController | undefined

  function visibility() {
    visible.value = !document.hidden
  }
  function suspend() {
    visible.value = false
    controller?.abort()
  }
  document.addEventListener('visibilitychange', visibility)
  window.addEventListener('pagehide', suspend)
  window.addEventListener('pageshow', visibility)
  onBeforeUnmount(() => {
    suspend()
    document.removeEventListener('visibilitychange', visibility)
    window.removeEventListener('pagehide', suspend)
    window.removeEventListener('pageshow', visibility)
  })

  watch(() => visible.value && !draining.value ? activeSession() : undefined, (session, _, cleanup) => {
    if (session === undefined) return
    let closed = false
    let expiry: number | undefined
    async function sample(id: number) {
      const request = new AbortController()
      controller = request
      const timeout = window.setTimeout(() => request.abort(), 600)
      try {
        const report = await check(id, request.signal)
        if (closed || request.signal.aborted) return
        result.value = report
        issue.value = ''
        window.clearTimeout(expiry)
        expiry = window.setTimeout(() => {
          result.value = undefined
          issue.value = '位置数据已过期，正在重新采样。'
        }, Math.max(0, 600 - Math.abs(Date.now() - report.sampled_at * 1000)))
      } catch (err) {
        if (closed) return
        window.clearTimeout(expiry)
        result.value = undefined
        issue.value = request.signal.aborted ? '采样超时，正在重试。'
          : err instanceof Error ? err.message : '采样失败，请检查连接。'
      } finally {
        window.clearTimeout(timeout)
        controller = undefined
        pending = undefined
      }
    }
    const poll = () => {
      if (!closed && !pending) pending = sample(session)
    }
    const timer = window.setInterval(poll, 300)
    cleanup(() => {
      closed = true
      window.clearInterval(timer)
      window.clearTimeout(expiry)
      if (!draining.value) controller?.abort()
      result.value = undefined
      issue.value = ''
    })
    poll()
  }, { flush: 'sync' })

  // Finish the in-flight serial query before changing control mode. Aborting
  // fetch alone would still leave the gateway briefly busy on that session.
  async function drain() {
    draining.value = true
    try {
      await pending
    } finally {
      draining.value = false
    }
  }
  return { result, issue, drain }
}
