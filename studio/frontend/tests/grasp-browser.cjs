// Build the frontend first. Run with Playwright >= 1.48 available to Node.
// node tests/grasp-browser.cjs [dist] [optional-screenshot-folder]
// All HTTP and WebSocket traffic is fulfilled in memory. No gateway or USB devices.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const { chromium } = require('playwright')
const dist = path.resolve(process.argv[2] || 'dist')
const out = process.argv[3]
const errors = []
let releaseInitial
const initial = new Promise(resolve => { releaseInitial = resolve })
const defaultTask = '从灯箱里夹起白色玉石，移到灯箱外的固定垫上方，松开夹爪。'
const savedTask = 'Pick up the white jade stone from the lightbox and release it onto the fixed pad outside.'
const newTask = '把玉石放到固定的深色垫子上。'
const starts = [], stops = [], segmentsReq = [], exportsReq = [], jobs = [], cameras = []
let diagnostics = 0, rebind = 0
let failNextSegmentOnce = false
let failStatus = false
let demoStopPhase = 'discarded'

const telemetry = {
  ts: 1, state: 'IDLE_MONITOR', sync_mode: 'pc', estop: false,
  follower_connected: true, leader_connected: false, torque_requested: true,
  follower_port: 'SIM_F', leader_port: 'SIM_L', poll_hz: 40, latency_ms: 5, torque_enabled: true,
  firmware: { version: 1, session: 42, mode: 'pc', authorized: true, fault: 0, fresh: true },
  pulse_owner: true, pulse_token: 'sim', limit_status: Array(6).fill('ok'),
  follower_ticks: [900, 1800, 1601, 2066, 2100, 2400],
  commanded_ticks: [900, 1800, 1612, 2066, 2100, 2391],
  joint_limits: Array(6).fill([0, 4095]), urdf_joints: { joint1: 0 },
  tcp: { x_mm: 0, y_mm: 0, z_mm: 0, roll_deg: 0, pitch_deg: 0, yaw_deg: 0 },
  job: { running: false, kind: '', pid: null },
  error: '', motion_label: '', motion_progress: 0, record_frames: 0, record_fps: 0,
}
const health = {
  job: telemetry.job, telemetry,
  yaml: { follower_port: 'SIM_F', leader_port: 'SIM_L', front_cam: '1', wrist_cam: '2', fps: 30 },
  sorting_config: {}, policies: [],
  datasets: [
    {
      repo_id: 'local/tray',
      root: 'sim-cache/local/tray',
      pick_fps: 15,
      pick_task: savedTask,
      pick_shape: [480, 640, 3],
    },
  ],
  calibration: {
    zero_ticks: Array(6).fill(2048), sign: Array(6).fill(1), offset_deg: Array(6).fill(0),
    gripper_open_ticks: 1195, gripper_closed_ticks: 2833, jaw_max_travel_m: 25,
  },
}

let status = {
  phase: 'discarded', follow_state: 'idle', record_state: 'discarded',
  recording_id: 'previous', segment_id: '', segment_index: 0,
  repo_id: 'local/previous', task: 'Previous task', fps: 5, frames: 0, actual_fps: 0,
  episodes: 0, existing_episodes: 0, session_exported_episodes: 0, export_receipt: null,
  total_frames: 0, root: '', error: '', max_skew_ms: 0, elapsed_s: 0, message: '',
  follow_only: false, can_follow_only: false,
  record_shape: [240, 320, 3], source_shape: [480, 640, 3], suggested_repo_id: '',
  gaps: 0, missing_frames: 0, queue_depth: 0, queue_capacity: 256, dropped_samples: 0,
  storage_ok: true, storage_error: '', saving_segments: 0, sealed_count: 0,
  pending_export_count: 0, total_segments_count: 0, exporting: false,
  camera_health: { front: { ok: true, age_ms: 12, reason: '' }, wrist: { ok: true, age_ms: 14, reason: '' } },
  segments: [],
}

async function mock(route) {
  const request = route.request()
  const { hostname, pathname: url } = new URL(request.url())
  if (hostname !== 'studio.invalid') return route.abort()
  const json = (data, statusCode = 200) => route.fulfill({ status: statusCode, json: data })
  if (url === '/') {
    const html = fs.readFileSync(path.join(dist, 'index.html'), 'utf8')
    return route.fulfill({ contentType: 'text/html', body: html.replace('<head>', '<head><meta name="nexarm-gateway" content="offline-session">') })
  }
  if (url.startsWith('/assets/')) {
    return route.fulfill({ path: path.join(dist, url) })
  }
  if (url === '/urdf/nexarm.urdf') {
    return route.fulfill({ contentType: 'text/xml', body: '<robot name="sim"><link name="base_link"/></robot>' })
  }
  if (url === '/api/health' || url === '/api/pick/status') await initial
  if (url === '/api/health') return json(health)
  if (url === '/api/config/hardware') {
    const { front_cam, wrist_cam, open_gripper } = request.postDataJSON()
    health.yaml = { ...health.yaml, front_cam, wrist_cam }
    return json({ yaml: health.yaml, joint_limits: telemetry.joint_limits, open_gripper, telemetry })
  }
  if (url === '/api/photo-pose') return json({ available: false })
  if (url === '/api/follower/pairing') return json({ mac: '' })
  if (url === '/api/follower/pulse') return json({ ok: true })
  if (url === '/api/pick/status') return failStatus ? json({}, 503) : json(status)
  if (url === '/api/usb/diagnostics') {
    diagnostics++
    const info = { width: 640, height: 480, format: 'MJPG', age_ms: 56, fps: 14.9, profile: '普通预览', reconnects: 1, interruptions: 2 }
    return json({
      cameras: {
        front: { ...info, state: 'online', device: 1, index: 3, identity: '2K · 2BDF:029A', last_error: '传输超时' },
        wrist: { ...info, state: 'recovering', device: 2, identity: 'icspring · 32E6:9005', error: '恢复夹爪摄像头中' },
      },
      serial: {
        leader: { state: 'stale', port: 'SIM_L', connected: false, age_ms: 4376, disconnects: 2 },
        follower: { state: 'online', port: 'SIM_F', connected: true, age_ms: 12, disconnects: 0 },
      },
    })
  }
  if (url === '/api/usb/rebind') {
    assert.equal(request.method(), 'POST')
    assert.equal(request.headers()['x-nexarm-gateway'], 'offline-session')
    const body = request.postDataJSON()
    assert.ok(!body || body.mode === 'auto' || body.mode === 'manual')
    rebind++
    return json({ ok: true, mode: body?.mode || 'auto' })
  }
  if (url === '/api/pick/start') {
    const body = request.postDataJSON()
    starts.push({ body, headers: request.headers() })
    telemetry.state = 'TELEOP_RECORD'
    const recId = 'test-' + starts.length
    if (body.fast_mode) {
      status = { ...status, recording_id: recId, segment_id: '', phase: 'preparing', follow_state: 'preparing',
        follow_only: true, record_state: 'follow_only', elapsed_s: 0, frames: 0, error: '',
        message: '正在核对主臂并对齐，双摄仅预览' }
      return json(status)
    }
    status = {
      ...status,
      repo_id: body.repo_id, task: body.task, fps: body.fps,
      phase: 'preparing', follow_state: 'preparing',
      record_state: body.follow_only ? 'follow_only' : 'recording',
      follow_only: !!body.follow_only, can_follow_only: false,
      recording_id: recId, segment_id: recId + '-seg1', segment_index: 1,
      frames: 0, elapsed_s: 0, gaps: 0, missing_frames: 0, gap_reason: '', gap_camera: '', control_fps: null,
      storage_ok: true, storage_error: '', error: '', message: '准备中',
      saving_segments: 0, sealed_count: 0, pending_export_count: 0, total_segments_count: 0,
      segments: [], episodes: body.repo_id === 'local/existing_100ep' ? 100 : 0,
      existing_episodes: body.repo_id === 'local/existing_100ep' ? 100 : 0,
      session_exported_episodes: 0, export_receipt: null,
      total_frames: body.repo_id === 'local/existing_100ep' ? 1000 : 0,
      root: body.repo_id === 'local/existing_100ep' ? 'sim-cache/local/existing_100ep' : '',
      camera_health: { front: { ok: true, age_ms: 10, reason: '' }, wrist: { ok: true, age_ms: 12, reason: '' } },
    }
    return json(status)
  }
  if (url === '/api/pick/segment') {
    const body = request.postDataJSON()
    segmentsReq.push({ body, headers: request.headers() })
    if (failNextSegmentOnce) {
      failNextSegmentOnce = false
      return json({ detail: '临时网络波动，请重试切段' }, 503)
    }
    const prevIdx = status.segment_index || 1
    const nextIdx = prevIdx + 1
    const sealed = {
      session_id: status.recording_id,
      segment_id: body.segment_id,
      segment_index: prevIdx,
      repo_id: status.repo_id,
      task: status.task,
      fps: status.fps,
      record_shape: status.record_shape,
      status: 'committed',
      frames: status.frames || 120,
      elapsed_s: status.elapsed_s || 12.0,
      gap_count: 0,
      missing_frames: 0,
      trainable: true,
      export_state: 'pending',
      export_error: '',
      export_result: null,
      error: '',
      root: 'sim-recordings/' + body.segment_id,
      bytes_written: 123456,
    }
    const nextSegs = [sealed, ...(status.segments || [])]
    status = {
      ...status,
      segment_index: nextIdx,
      segment_id: status.recording_id + '-seg' + nextIdx,
      frames: 0, elapsed_s: 0,
      sealed_count: (status.sealed_count || 0) + 1,
      segments: nextSegs,
      pending_export_count: nextSegs.filter(s => s.status === 'committed' && s.trainable && (s.export_state === 'pending' || s.export_state === 'failed')).length,
      message: `第 ${prevIdx} 段已切出封存，正在录制第 ${nextIdx} 段`,
    }
    return json(status)
  }
  if (url === '/api/pick/stop') {
    const body = request.postDataJSON()
    stops.push(body)
    telemetry.state = 'IDLE_MONITOR'
    if (status.fast_mode) {
      assert.deepEqual(body, { recording_id: status.recording_id, save: false })
      status = { ...status, phase: demoStopPhase, follow_state: demoStopPhase === 'stopping' ? 'stopping' : 'stopped',
        message: demoStopPhase === 'stopping' ? '正在结束演示' : '演示已结束，未录制示教数据' }
      return json(status)
    }
    if (body.save) {
      const idx = status.segment_index || 1
      const finalSeg = {
        session_id: status.recording_id,
        segment_id: body.segment_id || status.segment_id,
        segment_index: idx,
        repo_id: status.repo_id,
        task: status.task,
        fps: status.fps,
        record_shape: status.record_shape,
        status: status.storage_ok === false ? 'failed' : 'committed',
        frames: status.frames || 37,
        elapsed_s: status.elapsed_s || 3.7,
        gap_count: status.gaps || 0,
        missing_frames: status.missing_frames || 0,
        trainable: status.storage_ok !== false && (status.gaps || 0) === 0,
        export_state: status.storage_ok === false ? 'needs_review' : 'pending',
        export_error: '',
        export_result: null,
        error: status.storage_ok === false ? status.storage_error : '',
        root: 'sim-recordings/' + (body.segment_id || status.segment_id),
        bytes_written: status.storage_ok === false ? 0 : 98765,
      }
      const nextSegs = [finalSeg, ...(status.segments || [])]
      status = {
        ...status,
        phase: status.storage_ok === false ? 'error' : 'saved',
        follow_state: 'idle',
        record_state: status.storage_ok === false ? 'storage_error' : 'saved',
        sealed_count: status.storage_ok === false ? status.sealed_count : (status.sealed_count || 0) + 1,
        segments: nextSegs,
        pending_export_count: nextSegs.filter(s => s.status === 'committed' && s.trainable && (s.export_state === 'pending' || s.export_state === 'failed')).length,
        message: status.storage_ok === false ? '磁盘已满，本段未保存' : '已封存本地记录，可稍后导出训练集',
      }
    } else {
      status = {
        ...status,
        phase: 'discarded', follow_state: 'idle', record_state: 'discarded',
        message: '已结束跟随并舍弃当前段，此前已封存段保持不变',
      }
    }
    return json(status)
  }
  if (url === '/api/pick/export') {
    const body = request.postDataJSON()
    exportsReq.push(body)
    let ep = status.episodes || 0
    let total = status.total_frames || 0
    const nextSegs = (status.segments || []).map(seg => {
      if (seg.status === 'committed' && seg.trainable && seg.export_state !== 'exported' &&
          (!body.segment_id || body.segment_id === seg.segment_id)) {
        ep += 1
        total += seg.frames
        return {
          ...seg,
          export_state: 'exported',
          export_result: { root: 'sim-cache/' + seg.repo_id, episodes: ep, total_frames: total },
        }
      }
      return seg
    })
    status = {
      ...status,
      phase: 'saved',
      episodes: ep,
      session_exported_episodes: (status.session_exported_episodes || 0) + 1,
      export_receipt: {
        repo_id: status.repo_id,
        task: status.task,
        fps: status.fps,
        record_shape: status.record_shape,
        segment_id: nextSegs.find(s => s.export_state === 'exported')?.segment_id || '',
        root: 'sim-cache/' + status.repo_id,
        episodes: ep,
        total_frames: total,
      },
      total_frames: total,
      root: 'sim-cache/' + status.repo_id,
      segments: nextSegs,
      pending_export_count: nextSegs.filter(s => s.status === 'committed' && s.trainable && s.export_state !== 'exported').length,
      exporting: false,
      message: `已加入训练集 · 第 ${ep} 条`,
    }
    return json(status)
  }
  if (url === '/api/jobs/start') {
    jobs.push(request.postDataJSON())
    return json(telemetry.job)
  }
  if (url !== '/favicon.ico') errors.push('Unexpected request ' + url)
  return route.abort()
}

// Supply real JPEG bytes from two in-memory sources. Split each frame mid-header
// and mid-JPEG to exercise the gateway's multipart contract, no camera or server.
function mockDemoFeeds(standard = false) {
  const state = window[standard ? 'ordinary' : 'demo'] = { channels: {}, requests: { front: [], wrist: [] } }
  const fetch = window.fetch.bind(window)
  const canvas = document.createElement('canvas')
  canvas.width = standard ? 640 : 320
  canvas.height = standard ? 480 : 240
  const ctx = canvas.getContext('2d')
  state.frame = (role, { color, generation = 1, source = role, seq } = {}) => {
    const feed = state.channels[role]
    if (!feed) return
    ctx.fillStyle = color ?? (role === 'front' ? '#e53528' : '#216fc9')
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    ctx.fillStyle = 'white'
    ctx.fillRect(100, 100, 100, 60)
    const jpg = Uint8Array.from(atob(canvas.toDataURL('image/jpeg').split(',')[1]), c => c.charCodeAt(0))
    const header = '--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + jpg.length +
      '\r\nX-Role: ' + source + '\r\nX-Generation: ' + generation + '\r\nX-Seq: ' + (seq ?? ++feed.seq) + '\r\n\r\n'
    const h = new TextEncoder().encode(header)
    feed.writer.enqueue(h.slice(0, 28))
    feed.writer.enqueue(new Uint8Array([...h.slice(28), ...jpg.slice(0, 333)]))
    feed.writer.enqueue(new Uint8Array([...jpg.slice(333), 13, 10]))
  }
  state.setColor = (role, color) => { state.channels[role].color = color }
  state.pause = role => { state.channels[role].paused = true }
  state.resume = role => { state.channels[role].paused = false }
  state.interrupt = role => { state.channels[role].writer.close() }
  window.fetch = async (input, init) => {
    const url = new URL(input, location.href)
    if (!url.pathname.startsWith('/api/cameras/') || url.searchParams.has('teach_fast') === standard) return fetch(input, init)
    const role = url.pathname.split('/')[3]
    state.requests[role].push(url.href)
    if (standard) await window.recordOrdinary(url.href)
    if (state.expired) return new Response('', { status: 410 })
    if (init.signal.aborted) throw new DOMException('Aborted', 'AbortError')
    const stream = new ReadableStream({
      start(writer) {
        const feed = state.channels[role] = { writer, seq: 0, paused: false }
        state.frame(role)
        const timer = setInterval(() => {
          if (!feed.paused) state.frame(role, { color: feed.color })
        }, 110)
        init.signal.addEventListener('abort', () => {
          clearInterval(timer)
          if (feed === state.channels[role]) delete state.channels[role]
          if (writer.desiredSize != null && writer.desiredSize > 0) writer.error(new DOMException('Aborted', 'AbortError'))
        }, { once: true })
      },
    })
    return new Response(stream, { headers: { 'Content-Type': 'multipart/x-mixed-replace; boundary=frame' } })
  }
}

async function checkDemo({ page, id, click, shot, expectDisabled }) {
  const previous = [starts.length, stops.length, segmentsReq.length, exportsReq.length]
  const streams = {}
  for (const role of ['front', 'wrist']) {
    streams[role] = { fps: 15, age_ms: 31, state: 'live', generation: 1, seq: 1, index: role === 'wrist' ? 0 : 6, width: 320, height: 240, format: 'MJPG', error: '' }
  }
  await click('nav-control')
  await page.evaluate(mockDemoFeeds)
  // Clear notices from the preceding normal-mode fault injections.
  await page.getByTitle('清空日志').click()
  await page.locator('.notice').waitFor({ state: 'hidden' })
  await page.setViewportSize({ width: 1280, height: 720 })
  Object.assign(status, { phase: 'idle', fast_mode: true, demo_streams: streams, elapsed_s: 0, recording_id: '',
    repo_id: '', task: '', fps: 10, record_shape: [240, 320, 3], control_fps: null, message: '',
    streams: undefined, camera_health: undefined, record_state: 'idle', queue_depth: 0, queue_capacity: 0 })
  await click('nav-pick')
  await id('pick-demo-mode').filter({ hasText: '比赛快速模式 · 模拟采集，不保存' }).waitFor()
  const simulated = page.locator('.log-body p').filter({ hasText: '[模拟采集]' })
  assert.equal(await simulated.count(), 0)
  // Fast teaching keeps preview off by default until explicitly opened.
  assert.equal(await page.locator('.demo-feed canvas').count(), 0)
  assert.equal(await page.locator('.pick-cameras .pick-empty').count(), 2)
  await page.locator('.pick-joints').getByText('1612').waitFor()
  await page.locator('.pick-joints').getByText('1601').waitFor()
  await id('pick-start').filter({ hasText: '开始采集' }).waitFor()
  await id('pick-repo').fill('local/demo_only')
  await id('pick-task').fill('把绿色玉石放到一号盘。')
  await id('pick-fps').selectOption('10')
  await shot('demo-idle')
  assert.deepEqual(await page.evaluate(() => window.demo.requests), { front: [], wrist: [] })
  await click('pick-preview')
  await id('pick-cam-rate-front').filter({ hasText: '15.0 FPS' }).waitFor()
  await page.locator('.demo-grid').getByText('设备 6').waitFor()
  await page.locator('.demo-grid').getByText('设备 0').waitFor()
  const normalLayout = async () => {
    for (const key of ['repo', 'task', 'fps', 'record-badge', 'resolution']) {
      assert.equal(await id('pick-' + key).count(), 1, key)
    }
    for (const key of ['export-all', 'train']) {
      assert.equal(await id('pick-' + key).count(), 0, key)
    }
  }
  const streamsOk = () => page.waitForFunction(() => {
    const images = Array.from(document.querySelectorAll('.demo-feed canvas'))
    if (images.length !== 2 || images.some(img => getComputedStyle(img).visibility !== 'visible')) return false
    const [a,b] = images.map(img => img.getContext('2d').getImageData(0,0,1,1).data)
    return a[0] > a[2] && b[2] > b[0]
  })
  const requests = () => page.evaluate(() => window.demo.requests)
  const waiting = role => id('pick-cam-health-' + role).filter({ hasText: '正在恢复' }).waitFor()
  await normalLayout()
  await streamsOk()
  const first = await requests()
  for (const role of ['front', 'wrist']) {
    assert.equal(first[role].length, 1)
    assert.equal(new URL(first[role][0]).searchParams.get('device'), health.yaml[role + '_cam'])
    assert.equal(new URL(first[role][0]).searchParams.get('gateway_id'), 'offline-session')
  }
  // Previews alone may never initiate control. Keep all existing arm/session checks.
  telemetry.estop = true
  await expectDisabled('pick-start', true)
  telemetry.estop = false
  await expectDisabled('pick-start', false)
  await click('pick-start')
  assert.match(await page.getByRole('dialog').innerText(), /不保存训练数据/)
  await click('cancel-action')
  assert.equal(starts.length, previous[0])
  await click('pick-start')
  await click('confirm-action')
  await id('pick-discard').waitFor()
  const body = starts.at(-1).body
  assert.deepEqual(body, { fast_mode: true, session: 42, pulse_token: 'sim', page_id: starts.at(-1).headers['x-nexarm-page'], confirmed: true })
  assert.equal(await simulated.count(), 0, 'alignment must not start demo progress')
  Object.assign(status, { phase: 'recording', follow_state: 'following', elapsed_s: 125.7, message: '主从跟随中，双摄仅预览' })
  await id('pick-elapsed').filter({ hasText: '02:05' }).waitFor()
  await id('pick-demo-frames').filter({ hasText: '1257 帧' }).waitFor()
  assert.match(await simulated.first().textContent(), /02:05 · 1257 帧 · 10 Hz · 第 1 段/)
  await id('pick-pair-rate').filter({ hasText: '10.0 / 10 Hz' }).waitFor()
  await id('pick-control-rate').filter({ hasText: '遥测 40.0 Hz' }).waitFor()
  for (const name of ['repo', 'task', 'fps']) await expectDisabled('pick-' + name, true)
  assert.equal(status.frames, 0)
  status.elapsed_s = 129.5
  await id('pick-demo-frames').filter({ hasText: '1295 帧' }).waitFor()
  assert.equal(await simulated.count(), 1, 'no duplicate progress events within five seconds')
  await id('pick-discard').filter({ hasText: '结束并舍弃本段' }).waitFor()
  await expectDisabled('pick-save', false)
  await expectDisabled('pick-segment', false)
  await normalLayout()
  await shot('demo-follow')
  for (const selector of ['.pick-stage', '.pick-joints', '.pick-panel']) {
    assert.ok(await page.locator(selector).evaluate(el => el.scrollWidth <= el.clientWidth + 1), selector)
  }
  telemetry.demo_following = true
  await page.getByRole('button', { name: '六轴示波器' }).click()
  await id('demo-chart').filter({ hasText: '模拟曲线' }).waitFor()
  telemetry.demo_following = false
  await id('demo-chart').waitFor({ state: 'detached' })
  await page.getByRole('button', { name: /^日志/ }).click()

  failStatus = true
  await page.getByRole('alert').filter({ hasText: '示教状态未更新' }).waitFor()
  await streamsOk()
  await expectDisabled('pick-segment', true)
  await expectDisabled('pick-discard', false)
  failStatus = false
  await id('pick-follow-badge').filter({ hasText: '跟随中' }).waitFor()

  streams.wrist.state = 'recovering'
  await page.evaluate(() => demo.pause('wrist'))
  await waiting('wrist')
  assert.equal(await page.getByRole('img', { name: '全局摄像头' }).isVisible(), true)
  await shot('demo-wrist-recovering')
  // A stale "recovering" status must not keep hiding a healthy stream after status polling fails.
  failStatus = true
  await page.evaluate(() => demo.resume('wrist'))
  await page.getByRole('alert').filter({ hasText: '示教状态未更新' }).waitFor()
  await streamsOk()
  failStatus = false
  await page.evaluate(() => demo.pause('wrist'))
  await waiting('wrist')
  streams.front.state = 'recovering'
  await page.evaluate(() => demo.pause('front'))
  await waiting('front')
  await page.waitForTimeout(1850)
  assert.deepEqual(await requests(), first, 'capture recovery must not be interrupted by frontend')
  status.elapsed_s = 140
  await id('pick-demo-frames').filter({ hasText: '1400 帧' }).waitFor()
  assert.equal(await simulated.count(), 2, 'no catch-up bursts when both previews are down')
  assert.equal(status.frames, 0)
  streams.front.state = 'live'
  await page.evaluate(() => demo.resume('front'))
  await page.getByRole('img', { name: '全局摄像头' }).waitFor()
  await waiting('wrist')
  streams.wrist.state = 'live'
  await page.evaluate(() => demo.resume('wrist'))
  await streamsOk()
  assert.deepEqual(await requests(), first)

  await page.evaluate(() => demo.interrupt('wrist'))
  await waiting('wrist')
  await streamsOk()
  const retry = await requests()
  assert.deepEqual(retry.front, first.front)
  assert.equal(retry.wrist.length, 2)
  assert.notEqual(retry.wrist[0], retry.wrist[1])

  // Generation jump while live must keep stale canvas obscured until the new generation draws.
  streams.wrist.state = 'recovering'
  await page.evaluate(() => demo.pause('wrist'))
  await waiting('wrist')
  streams.wrist.state = 'live'
  streams.wrist.generation = 2
  await id('pick-cam-health-wrist').filter({ hasText: '正在等待新画面' }).waitFor()
  assert.equal(await page.locator('.demo-feed canvas').nth(1).evaluate(el => getComputedStyle(el).visibility), 'hidden')
  await page.evaluate(() => {
    demo.frame('wrist', { color: '#00ff00', generation: 1, seq: 99 })
  })
  await page.waitForTimeout(150)
  assert.equal(await page.locator('.demo-feed canvas').nth(1).evaluate(el => getComputedStyle(el).visibility), 'hidden')
  await page.evaluate(() => {
    demo.frame('wrist', { color: '#00ff00', generation: 2, seq: 33 })
    demo.frame('wrist', { color: '#ff0000', generation: 1, seq: 100 })
    demo.frame('wrist', { color: '#ff0000', generation: 2, seq: 32 })
  })
  await page.waitForFunction(() => {
    const el = document.querySelectorAll('.demo-feed canvas')[1]
    return getComputedStyle(el).visibility === 'visible' && el.getContext('2d').getImageData(0,0,1,1).data[1] > 230
  })
  streams.wrist.generation = 1
  await page.evaluate(() => demo.frame('wrist', { source: 'front' }))
  await id('pick-cam-health-wrist').filter({ hasText: '画面来源与窗口不符' }).waitFor()
  await streamsOk()
  // No draw events while the gateway reports live require a local retry, unlike a device outage.
  await page.evaluate(() => demo.pause('wrist'))
  await page.waitForFunction(() => demo.requests.wrist.length === 4)
  await streamsOk()
  assert.deepEqual((await requests()).front, first.front)
  await page.evaluate(async () => {
    for (const role of ['front', 'wrist']) demo.pause(role)
    for (const color of ['#666a59', '#593159', '#ff1a00', '#aad113']) {
      for (const role of ['front', 'wrist']) demo.frame(role, { color })
      await new Promise(resolve => setTimeout(resolve, 110))
    }
  })
  await page.getByText('双摄画面重复 · 来源待核实').first().waitFor()
  await page.evaluate(() => { demo.resume('front'); demo.resume('wrist') })
  await streamsOk()
  assert.equal(starts.length, previous[0] + 1)
  assert.equal(stops.length, previous[1])

  await click('nav-control')
  await page.locator('.pick-task').getByText('结束并保存').waitFor()
  await page.locator('.pick-task').getByText('保存本段并继续').click()
  await page.locator('.pick-task').getByText(/模拟录制中 · 第 2 段/).waitFor()
  await page.waitForFunction(() => !Object.keys(demo.channels).length)
  await click('nav-pick')
  await id('pick-segments').getByText(/第 1 段.*1400 帧/).first().waitFor()
  await expectDisabled('pick-segment', true)
  status.elapsed_s = 143.3
  await id('pick-demo-frames').filter({ hasText: '33 帧' }).waitFor()
  assert.equal(await page.locator('.demo-feed canvas').count(), 0)
  await click('pick-preview')
  await streamsOk()
  await page.evaluate(() => demo.interrupt('front'))
  await waiting('front')
  await click('pick-discard')
  await page.waitForFunction(() => !Object.keys(demo.channels).length)
  const stopped = await requests()
  await page.waitForTimeout(850)
  assert.deepEqual(await requests(), stopped)
  assert.deepEqual(stops.at(-1), { recording_id: status.recording_id, save: false })
  assert.match(await simulated.last().textContent(), /演示结束.*未保存任何示教数据/)
  assert.equal(await page.locator('.seg-row').count(), 1, 'discard only the active segment')
  assert.equal(await id('pick-train').count(), 0)
  assert.deepEqual([starts.length, stops.length, segmentsReq.length, exportsReq.length],
    [previous[0] + 1, previous[1] + 1, previous[2], previous[3]])
  await click('pick-start')
  await click('confirm-action')
  assert.equal(await page.locator('.demo-feed canvas').count(), 0)
  await click('pick-preview')
  await streamsOk()
  Object.assign(status, { phase: 'error', follow_state: 'error', error: '控制心跳失联' })
  await page.getByRole('alert').filter({ hasText: '控制心跳失联' }).waitFor()
  assert.equal(await simulated.count(), 4, 'a control fault is never a simulated success')
  assert.equal(await id('pick-segments').count(), 0)
  await page.waitForFunction(() => !Object.keys(demo.channels).length)
  await page.waitForTimeout(800)
  assert.equal(starts.length, previous[0] + 2)
  assert.equal(await page.locator('.demo-feed canvas').count(), 0)
  // Save, export and ACT handoff look like the normal workflow, but have no data-plane effects.
  await expectDisabled('pick-start', true)
  telemetry.state = 'IDLE_MONITOR'
  await expectDisabled('pick-start', false)
  await page.locator('.notice').waitFor({ state: 'hidden' })
  const jobCount = jobs.length
  await id('pick-fps').selectOption('15')
  await click('pick-start')
  await click('confirm-action')
  await id('pick-discard').waitFor()
  Object.assign(status, { phase: 'recording', follow_state: 'following', elapsed_s: 3.2, message: '主从跟随中，双摄仅预览' })
  await id('pick-demo-frames').filter({ hasText: '48 帧' }).waitFor()
  await click('pick-segment')
  await id('pick-record-badge').filter({ hasText: '第 2 段' }).waitFor()
  assert.equal(stops.length, previous[1] + 1, 'cut must not interrupt following')
  status.elapsed_s = 5.2
  await id('pick-demo-frames').filter({ hasText: '30 帧' }).waitFor()
  demoStopPhase = 'stopping'
  await click('pick-save')
  await id('pick-follow-badge').filter({ hasText: '正在结束' }).waitFor()
  assert.equal(await page.locator('.seg-row').count(), 1)
  Object.assign(status, { phase: 'discarded', follow_state: 'stopped', message: '演示已结束，未录制示教数据' })
  await id('pick-export-all').filter({ hasText: '2 段' }).waitFor()
  assert.equal(await page.locator('.seg-row').count(), 2)
  await page.locator('.seg-row .seg-btn').first().click()
  await id('pick-export-all').filter({ hasText: '1 段' }).waitFor()
  await click('pick-export-all')
  await page.getByText('模拟导出 · 2 条').waitFor()
  await shot('demo-saved')
  await click('pick-train')
  await id('pick-train-preview').waitFor()
  assert.equal(await page.locator('input[list="datasets"]').inputValue(), 'local/demo_only')
  assert.equal(await page.getByText('启动 GPU 训练').count(), 0)
  await id('pick-train-options').filter({ hasText: '15 Hz' }).waitFor()
  await click('pick-end-preview')
  assert.equal(await page.locator('input[list="datasets"]').inputValue(), 'local/another')
  await click('nav-pick')
  assert.equal(await page.locator('#datasets option[value="local/demo_only"]').count(), 0)
  await click('pick-start')
  await click('confirm-action')
  await id('pick-discard').waitFor()
  Object.assign(status, { phase: 'recording', follow_state: 'following', elapsed_s: 2 })
  await id('pick-save').waitFor()
  await click('pick-save')
  await id('pick-follow-badge').filter({ hasText: '正在结束' }).waitFor()
  Object.assign(status, { phase: 'error', follow_state: 'error', error: '急停、失联或控制中断' })
  await page.getByRole('alert').filter({ hasText: '控制中断' }).waitFor()
  assert.equal(await id('pick-segments').count(), 0, 'failed stop cannot simulate a save')
  assert.equal(await id('pick-train').count(), 0)
  assert.deepEqual([starts.length, stops.length, segmentsReq.length, exportsReq.length, jobs.length],
    [previous[0] + 4, previous[1] + 3, previous[2], previous[3], jobCount])
  for (const { body } of starts.slice(previous[0])) {
    assert.equal(body.fast_mode, true)
    for (const key of ['repo_id', 'fps', 'task', 'segment_id']) assert.ok(!(key in body))
  }
  console.log('PASS fast teaching UI: shared controls, dual preview recovery, in-memory segments, simulated export, isolated ACT preview, real stop/fault handling')
}

async function run() {
  const browser = await chromium.launch({
    executablePath: process.env.NEXARM_CHROMIUM || undefined,
    args: ['--enable-unsafe-swiftshader'],
  })
  let timer, page
  try {
    const context = await browser.newContext({ viewport: { width: 1366, height: 768 }, serviceWorkers: 'block' })
    await context.route('**/*', mock)
    await context.routeWebSocket('**/*', ws => {
      if (ws.url().includes('/ws/telemetry')) {
        timer = setInterval(() => ws.send(JSON.stringify(telemetry)), 100)
      }
    })
    page = await context.newPage()
    page.setDefaultTimeout(6500)
    page.on('pageerror', err => errors.push(err.message))
    const id = name => page.getByTestId(name)
    const click = name => id(name).click()
    const shot = async name => { if (out) await page.screenshot({ path: path.join(out, name + '.png') }) }
    const expectDisabled = async (name, disabled) =>
      page.locator('[data-testid="' + name + '"]:' + (disabled ? 'disabled' : 'enabled')).waitFor()

    await page.goto('https://studio.invalid/')
    await page.exposeFunction('recordOrdinary', href => {
      const request = new URL(href)
      cameras.push(request)
      const role = request.pathname.split('/')[3]
      if (request.searchParams.get('device') !== health.yaml[role + '_cam'] ||
          request.searchParams.get('framed') !== 'true' || request.searchParams.get('gateway_id') !== 'offline-session') {
        errors.push('Preview does not match saved device, framing or gateway: ' + href)
      }
    })
    await page.evaluate(mockDemoFeeds, true)
    assert.equal(await id('nav-trajectory').count(), 0)
    await click('nav-pick')
    assert.equal(await id('pick-task').inputValue(), defaultTask)
    await id('pick-resolution').filter({ hasText: '源 640 × 480 · 录制 320 × 240' }).waitFor()

    // Legacy 640x480 dataset match & suggested 320x240 new ID
    await id('pick-repo').fill('local/tray')
    await id('pick-task').fill(newTask)
    releaseInitial()
    await page.getByText('设备 2').waitFor()
    await page.getByText(/已找到同名数据集/).waitFor()
    await id('pick-suggest-repo').filter({ hasText: 'local/tray_320x240_v1' }).waitFor()
    assert.equal(await id('pick-repo').inputValue(), 'local/tray')
    assert.equal(await id('pick-task').inputValue(), newTask)
    await expectDisabled('pick-start', true)
    await id('pick-suggest-repo').getByRole('button').click()
    assert.equal(await id('pick-repo').inputValue(), 'local/tray_320x240_v1')
    await expectDisabled('pick-start', false)

    await id('pick-repo').fill('local/tray')
    await expectDisabled('pick-fps', true)
    assert.equal(await id('pick-task').isEditable(), false)
    assert.equal(await id('pick-task').inputValue(), defaultTask)
    assert.equal(await id('pick-fps').inputValue(), '15')
    await id('pick-resolution').filter({ hasText: '录制 640 × 480' }).waitFor()

    await id('pick-repo').fill('local/tray2')
    await expectDisabled('pick-fps', false)
    assert.equal(await id('pick-task').inputValue(), newTask)
    assert.equal(await id('pick-fps').inputValue(), '10')
    await id('pick-resolution').filter({ hasText: '录制 320 × 240' }).waitFor()

    // Idle preview reports live source rates by device. An interrupted feed is masked until recovery,
    // without reopening the MJPEG request or covering the healthy sibling.
    assert.deepEqual(cameras, [])
    const streams = {
      '1': { fps: 29.8, format: 'MJPG', age_ms: 12, error: '' },
      '2': { fps: 15, format: 'YUY2', age_ms: 34, error: '' },
    }
    Object.assign(status, { phase: 'idle', streams })
    await click('pick-preview')
    await page.locator('.pick-cameras').getByText('640 × 480').nth(1).waitFor()
    assert.deepEqual(cameras.map(stream => stream.pathname).sort(), ['/api/cameras/front/stream', '/api/cameras/wrist/stream'])
    await id('pick-cam-rate-front').filter({ hasText: '源 29.8 Hz · MJPG' }).waitFor()
    await id('pick-cam-rate-wrist').filter({ hasText: '源 15.0 Hz · YUY2' }).waitFor()
    const wristPreview = page.locator('.pick-feed [aria-label="夹爪摄像头"]')
    status.streams = { ...streams, '2': { fps: 0, format: 'YUY2', age_ms: 956, error: '取帧超时' } }
    await id('pick-cam-health-wrist').filter({ hasText: /取帧超时.*956 ms/ }).waitFor()
    assert.equal(await wristPreview.count(), 1)
    assert.equal(await wristPreview.isVisible(), false)
    assert.equal(await page.locator('.pick-feed [aria-label="全局摄像头"]').isVisible(), true)
    status.streams = { '1': streams['1'] }
    await id('pick-cam-health-wrist').filter({ hasText: '预览已中断' }).waitFor()
    assert.equal(await wristPreview.isVisible(), false)
    status.streams = streams
    await wristPreview.waitFor()
    assert.equal(cameras.length, 2)
    assert.equal(diagnostics, 0)
    await click('usb-toggle')
    await id('usb-leader').filter({ hasText: /反馈过期.*4.4 秒前/ }).waitFor()
    await id('usb-front').filter({ hasText: /配置 1.*实际 3.*2K.*MJPG.*14.9 FPS.*传输超时/ }).waitFor()
    await id('usb-wrist').filter({ hasText: /恢复夹爪摄像头中/ }).waitFor()
    await shot('usb-live')
    await click('usb-toggle')
    const before = diagnostics
    await page.evaluate(() => ordinary.interrupt('wrist'))
    await wristPreview.getByText(/正在恢复/).waitFor()
    await wristPreview.locator('canvas').waitFor()
    assert.equal(cameras.length, 3)
    assert.equal(cameras.at(-1).pathname, '/api/cameras/wrist/stream')
    await page.evaluate(() => ordinary.frame('wrist', { source: 'front' }))
    await wristPreview.getByText(/画面来源与窗口不符/).waitFor()
    await wristPreview.locator('canvas').waitFor()
    assert.equal(cameras.length, 4)
    await page.evaluate(() => ordinary.pause('wrist'))
    await wristPreview.getByText(/正在等待新画面/).waitFor()
    await wristPreview.locator('canvas').waitFor({ timeout: 14500 })
    assert.equal(cameras.length, 5)
    assert.equal(cameras.filter(url => url.pathname.includes('front')).length, 1)
    assert.equal(diagnostics, before)
    await page.locator('.pick-joints').getByText('1612').waitFor()
    await page.locator('.pick-joints').getByText('1601').waitFor()
    await shot('setup')

    // Validation guards
    await id('pick-repo').fill('local/../bad')
    await expectDisabled('pick-start', true)
    await id('pick-repo').fill('local/test_set')
    for (const key of ['torque_requested', 'pulse_owner', 'leader_port', 'estop']) {
      const old = telemetry[key]
      telemetry[key] = key === 'estop' ? true : key === 'leader_port' ? '' : false
      await expectDisabled('pick-start', true)
      telemetry[key] = old
      await expectDisabled('pick-start', false)
    }
    telemetry.firmware.mode = 'following'
    await expectDisabled('pick-start', true)
    telemetry.firmware.mode = 'pc'
    await expectDisabled('pick-start', false)

    // Confirmation dialog has NO 60s limit/discard copy
    await click('pick-start')
    const dialogText = await page.getByRole('dialog').innerText()
    assert.match(dialogText, /不限时长/)
    assert.match(dialogText, /保存本段并继续/)
    assert.doesNotMatch(dialogText, /60\s*秒.*舍弃/)
    await click('cancel-action')
    assert.equal(starts.length, 0)

    // Start -> cancel during preparing
    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    assert.equal(await id('pick-save').count(), 0)
    assert.equal(starts.length, 1)
    const { body, headers } = starts[0]
    assert.equal(body.repo_id, 'local/test_set')
    assert.equal(body.task, newTask)
    assert.equal(body.fps, 10)
    assert.equal(body.confirmed, true)
    assert.equal(body.session, 42)
    assert.equal(body.pulse_token, 'sim')
    assert.equal(headers['x-nexarm-session'], '42')
    assert.equal(headers['x-nexarm-page'], body.page_id)
    assert.ok(body.page_id)
    await click('pick-discard')
    await expectDisabled('pick-start', false)
    assert.equal(stops[0].recording_id, 'test-1')
    assert.equal(stops[0].save, false)

    // Multi-segment unlimited recording past 65s + network retry idempotency + floating banner cut & stop
    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    Object.assign(status, {
      phase: 'recording', follow_state: 'following', record_state: 'recording',
      frames: 654, actual_fps: 10.0, control_fps: 59.7, max_skew_ms: 17, elapsed_s: 65.4,
    })
    await id('pick-segment').waitFor()
    await id('pick-save').waitFor()
    await id('pick-follow-badge').filter({ hasText: '跟随中' }).waitFor()
    await id('pick-record-badge').filter({ hasText: '录制中 · 第 1 段' }).waitFor()
    await expectDisabled('header-home', true)
    await page.locator('.pick-metrics').getByText('65.4 s').waitFor()
    await id('pick-control-rate').filter({ hasText: '控制 59.7 Hz' }).waitFor()
    await id('pick-pair-rate').filter({ hasText: '配对 10.0 / 10 Hz' }).waitFor()
    // Ensure NO 60s countdown or discard warning exists anywhere
    assert.equal(await page.locator('.pick-panel').getByText(/60\s*秒内保存|达到\s*60\s*秒/).count(), 0)
    await shot('recording-over-60s')

    const clipping = await page.locator('.pick-stage, .pick-joints, .pick-panel, nav').evaluateAll(
      els => els.filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.className))
    assert.deepEqual(clipping, [])

    // Transient network failure on segment cut -> retry sends IDENTICAL request_id and succeeds
    failNextSegmentOnce = true
    await click('pick-segment')
    await page.getByRole('alert').filter({ hasText: /临时网络波动/ }).waitFor()
    // Stop and segment buttons stay enabled after error
    await expectDisabled('pick-save', false)
    await expectDisabled('pick-discard', false)
    await click('pick-segment')
    await id('pick-record-badge').filter({ hasText: '录制中 · 第 2 段' }).waitFor()
    assert.equal(segmentsReq.length, 2)
    assert.equal(segmentsReq[0].body.segment_id, 'test-2-seg1')
    assert.equal(segmentsReq[1].body.segment_id, 'test-2-seg1')
    assert.equal(segmentsReq[0].body.request_id, segmentsReq[1].body.request_id)
    assert.equal(segmentsReq[1].headers['x-nexarm-session'], '42')

    // Switch page (nav-control) & verify floating banner has consistent Save-and-Continue + End-and-Save
    Object.assign(status, { frames: 85, elapsed_s: 8.5 })
    await click('nav-control')
    delete status.streams
    await page.locator('.pick-task').getByText('保存本段并继续').click()
    assert.equal(segmentsReq.length, 3)
    assert.equal(segmentsReq[2].body.segment_id, 'test-2-seg2')
    Object.assign(status, { frames: 42, elapsed_s: 4.2 })
    await page.locator('.pick-task').getByText('结束并保存').click()
    await click('nav-pick')
    assert.equal(stops[1].recording_id, 'test-2')
    assert.equal(stops[1].save, true)
    await id('pick-segments').getByText('本段已保存').first().waitFor()
    // Before deferred export, pick-train MUST NOT appear (unexported records cannot enter ACT)
    assert.equal(await id('pick-train').count(), 0)
    await click('pick-export-all')
    assert.equal(exportsReq.length, 1)
    await id('pick-train').waitFor()
    await shot('saved')

    // Transfer exported dataset into ACT training page
    await click('pick-train')
    assert.deepEqual(jobs, [])
    await id('pick-train-options').waitFor()
    await page.getByText('启动 GPU 训练').click()
    await page.getByRole('status').filter({ hasText: '已启动训练' }).waitFor()
    assert.equal(jobs[0].params.repo_id, 'local/test_set')
    assert.equal(jobs[0].params.policy, 'act')
    assert.equal(jobs[0].params.pick_fps, 10)
    assert.equal(jobs[0].params.batch_size, 2)
    assert.equal(jobs[0].params.steps, 100)
    await page.locator('input[list="datasets"]').fill('local/another')
    assert.equal(await id('pick-train-options').count(), 0)
    await Promise.all([
      page.waitForResponse('**/api/jobs/start'),
      page.getByText('启动 GPU 训练').click(),
    ])
    assert.equal(jobs.length, 2)
    assert.equal('pick_fps' in jobs[1].params, false)

    // Degraded recording ("跟随中 · 录制不完整") + camera_health role & queue backlog + Disk full ("仅跟随 · 未写入") + Stop stays clickable, no fake success
    await click('nav-pick')
    // R6: Pre-existing 100-episode repo with pending new segments MUST NOT show fake "已保存共 100 条" or pick-train!
    await id('pick-repo').fill('local/existing_100ep')
    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    Object.assign(status, {
      phase: 'recording', follow_state: 'following', record_state: 'recording',
      frames: 14, elapsed_s: 1.4,
    })
    await id('pick-save').waitFor()
    await click('pick-save')
    // Still pending export -> pick-train MUST NOT appear even though status.episodes === 100!
    assert.equal(await id('pick-train').count(), 0)
    await id('pick-segments').getByText('待导出').first().waitFor()

    await id('pick-repo').fill('local/test_set')
    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    Object.assign(status, {
      phase: 'recording', follow_state: 'following', record_state: 'degraded',
      gaps: 2, missing_frames: 5, elapsed_s: 71.2, frames: 707,
      gap_reason: 'stale_frame', gap_camera: 'wrist',
      queue_depth: 12, queue_capacity: 256,
      camera_health: {
        front: { ok: true, fps: 29.4, age_ms: 14, reason: '' },
        wrist: { ok: false, fps: 0, age_ms: 210.5, reason: 'camera_stopped' },
      },
    })
    await id('pick-follow-badge').filter({ hasText: '跟随中' }).waitFor()
    await id('pick-record-badge').filter({ hasText: '跟随中 · 录制不完整' }).waitFor()
    await id('pick-cam-health-wrist').filter({ hasText: /相机已停止.*210\.5 ms/ }).waitFor()
    await id('pick-cam-rate-front').filter({ hasText: '源 29.4 Hz' }).waitFor()
    await id('pick-gap-reason').filter({ hasText: '夹爪摄像头 · 画面已过期' }).waitFor()
    await id('pick-queue').filter({ hasText: '12 / 256' }).waitFor()
    Object.assign(status, {
      record_state: 'storage_error', storage_ok: false,
      gap_reason: 'control_latency', gap_camera: 'control',
      storage_error: '磁盘剩余空间不足，已降级为仅跟随，已写分片保留',
    })
    await id('pick-record-badge').filter({ hasText: '仅跟随 · 未写入' }).waitFor()
    await page.getByRole('alert').filter({ hasText: /磁盘剩余空间不足/ }).waitFor()
    await expectDisabled('pick-save', false)
    await expectDisabled('pick-discard', false)
    await click('pick-save')
    // Must report failure, NEVER fake "本段已保存" or show pick-train
    await id('pick-segments').getByText('保存失败').waitFor()
    await id('pick-gap-reason').filter({ hasText: '控制指令延迟过高' }).waitFor()
    assert.equal(await id('pick-train').count(), 0)

    // Explicit "仅跟随开始" offered when backend reports can_follow_only
    Object.assign(status, {
      phase: 'error', follow_state: 'idle', record_state: 'error',
      can_follow_only: true, error: '夹爪摄像头当前离线，可改用「仅跟随开始」',
    })
    await id('pick-follow-only').waitFor()
    await click('pick-follow-only')
    await page.getByRole('dialog').getByRole('heading', { name: '以仅跟随模式开始？' }).waitFor()
    await click('confirm-action')
    assert.equal(starts.at(-1).body.follow_only, true)
    Object.assign(status, { phase: 'recording', follow_state: 'following', record_state: 'follow_only', follow_only: true })
    await id('pick-record-badge').filter({ hasText: '仅跟随 · 未写入' }).waitFor()
    assert.equal(await id('pick-segment').count(), 0)
    assert.equal(await id('pick-pair-rate').count(), 0)
    await click('pick-discard')

    // Offline follower still allows stopping/discarding
    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    Object.assign(status, { phase: 'recording', follow_state: 'following', record_state: 'recording' })
    await id('pick-save').waitFor()
    telemetry.follower_connected = false
    await page.locator('.links span').filter({ hasText: /从臂\s*SIM_F\s*离线/ }).waitFor()
    await click('pick-discard')
    await id('pick-start').waitFor()
    assert.equal(stops.at(-1).recording_id, 'test-6')
    assert.equal(stops.at(-1).save, false)
    await expectDisabled('pick-start', true)

    // Reopening the same preview must not reuse a previous MJPEG request.
    await click('nav-vision')
    const frontToggle = page.getByRole('button', { name: '全局摄像头开关' })
    const frontImage = page.locator('.vision-stage .usb-feed[aria-label="全局摄像头"]')
    const openFront = async () => {
      const count = cameras.length
      await frontToggle.click()
      await page.locator('.vision-stage').getByText('640 × 480').waitFor()
      assert.equal(cameras.length, count + 1)
      const stream = cameras[count]
      assert.equal(stream.pathname, '/api/cameras/front/stream')
      await frontImage.locator('canvas').waitFor()
      assert.equal(await page.evaluate(() => ordinary.requests.front.at(-1)), stream.href)
      return stream
    }
    const first = await openFront()
    await frontToggle.click()
    await frontImage.waitFor({ state: 'detached' })
    await page.waitForFunction(() => !ordinary.channels.front)
    const reopened = await openFront()
    assert.notEqual(reopened.href, first.href)
    assert.equal(reopened.searchParams.get('device'), '1')
    await page.evaluate(() => { ordinary.expired = true; ordinary.interrupt('front') })
    await frontImage.getByText('网关已重启，请刷新此页面').waitFor()
    const staleCount = cameras.length
    await page.waitForTimeout(1300)
    assert.equal(cameras.length, staleCount)
    await page.evaluate(() => { ordinary.expired = false })

    // Swap the two physical cameras without a page reload or a gateway restart.
    await click('nav-settings')
    await click('open-usb-diagnostics')
    await id('usb-follower').filter({ hasText: /SIM_F.*正常/ }).waitFor()
    await click('usb-rebind')
    assert.equal(rebind, 0)
    await click('confirm-action')
    await page.getByRole('status').filter({ hasText: /双摄绑定已更新/ }).waitFor()
    assert.equal(rebind, 1)
    await page.getByTitle('关闭 USB 诊断').click()
    const save = page.getByRole('button', { name: '保存并同步硬件配置' })
    await page.getByLabel('全局摄像头', { exact: true }).fill('02')
    assert.equal(await save.isDisabled(), true)
    await page.getByRole('alert').filter({ hasText: /不能使用同一编号/ }).waitFor()
    console.log('PASS USB diagnostics, ID validation, explicit rebind, per-feed retries, stale gateway and source checks')
    await page.getByLabel('全局摄像头', { exact: true }).fill('2')
    await page.getByLabel('夹爪摄像头', { exact: true }).fill('1')
    await Promise.all([page.waitForResponse('**/api/config/hardware'), save.click()])
    await page.getByRole('status').filter({ hasText: /已保存.*硬件配置/ }).waitFor()
    assert.equal(health.yaml.front_cam, '2')
    assert.equal(health.yaml.wrist_cam, '1')
    await click('nav-vision')
    assert.equal((await openFront()).searchParams.get('device'), '2')
    await page.getByRole('button', { name: '夹爪摄像头开关' }).click()
    await page.locator('.vision-stage').getByText('640 × 480').nth(1).waitFor()
    assert.equal(cameras.at(-1).pathname, '/api/cameras/wrist/stream')
    assert.equal(cameras.at(-1).searchParams.get('device'), '1')
    await click('nav-pick')
    const beforePick = cameras.length
    status.streams = streams
    await click('pick-preview')
    await page.locator('.pick-cameras').getByText('640 × 480').nth(1).waitFor()
    await id('pick-cam-rate-front').filter({ hasText: '源 15.0 Hz · YUY2' }).waitFor()
    await id('pick-cam-rate-wrist').filter({ hasText: '源 29.8 Hz · MJPG' }).waitFor()
    assert.deepEqual(
      cameras.slice(beforePick).map(s => [s.pathname, s.searchParams.get('device')]).sort(),
      [['/api/cameras/front/stream', '2'], ['/api/cameras/wrist/stream', '1']],
    )
    // The translated label must not change the task identity of an existing dataset.
    telemetry.follower_connected = true
    await id('pick-repo').fill('local/tray')
    await expectDisabled('pick-start', false)
    assert.equal(await id('pick-task').inputValue(), defaultTask)
    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    assert.equal(starts.at(-1).body.task, savedTask)
    await click('pick-discard')
    assert.deepEqual(errors, [])
    console.log('PASS grasp UI (O8): unlimited >60s, save-and-continue + retry idempotency, floating banner, degraded/disk-full/follow-only, deferred export, 640x480 legacy suggest, camera reload')
    await checkDemo({ page, id, click, shot, expectDisabled })
    assert.deepEqual(errors, [])
  } catch (e) {
    if (out && page) await page.screenshot({ path: path.join(out, 'failed.png') })
    console.error(errors)
    throw e
  } finally {
    clearInterval(timer)
    await browser.close()
  }
}

run().catch(e => { console.error(e); process.exitCode = 1 })
