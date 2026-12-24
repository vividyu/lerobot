// Build the frontend first. Run with Playwright >= 1.48 available to Node.
// node tests/grasp-browser.cjs [dist] [optional-screenshot-folder]
// All HTTP and WebSocket traffic is fulfilled in memory. No gateway or USB devices.
const assert = require('node:assert/strict')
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
const starts = [], stops = [], jobs = [], cameras = []
const telemetry = {
  ts: 1, state: 'IDLE_MONITOR', sync_mode: 'pc', estop: false,
  follower_connected: true, leader_connected: false, torque_requested: true,
  follower_port: 'SIM_F', leader_port: 'SIM_L', poll_hz: 40, latency_ms: 5, torque_enabled: true,
  firmware: { version: 1, session: 42, mode: 'pc', authorized: true, fault: 0, fresh: true },
  pulse_owner: true, pulse_token: 'sim', limit_status: Array(6).fill('ok'),
  follower_ticks: [900, 1800, 1601, 2066, 2100, 2400],
  commanded_ticks: [900, 1800, 1612, 2066, 2100, 2391],
  joint_limits: Array(6).fill([0,4095]), urdf_joints: { joint1: 0 },
  tcp: { x_mm: 0, y_mm: 0, z_mm: 0, roll_deg: 0, pitch_deg: 0, yaw_deg: 0 },
  job: { running: false, kind: '', pid: null },
  error: '', motion_label: '', motion_progress: 0, record_frames: 0, record_fps: 0,
}
const health = {
  job: telemetry.job, telemetry,
  yaml: { follower_port: 'SIM_F', leader_port: 'SIM_L', front_cam: '1', wrist_cam: '2', fps: 30 },
  sorting_config: {}, policies: [],
  datasets: [{ repo_id: 'local/tray', root: 'sim-cache/local/tray', pick_fps: 15, pick_task: savedTask }],
  calibration: {
    zero_ticks: Array(6).fill(2048), sign: Array(6).fill(1), offset_deg: Array(6).fill(0),
    gripper_open_ticks: 1195, gripper_closed_ticks: 2833, jaw_max_travel_m: 25,
  },
}
let status = {
  phase: 'discarded', recording_id: 'previous', repo_id: 'local/previous', task: 'Previous task', fps: 5, frames: 0, actual_fps: 0,
  episodes: 0, total_frames: 0, root: '', error: '', max_skew_ms: 0, elapsed_s: 0, message: '',
}

async function mock(route) {
  const request = route.request()
  const { hostname, pathname: url } = new URL(request.url())
  if (hostname !== 'studio.invalid') return route.abort()
  const json = data => route.fulfill({ json: data })
  if (url === '/' || url.startsWith('/assets/')) {
    return route.fulfill({ path: path.join(dist, url === '/' ? 'index.html' : url) })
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
  if (url === '/api/pick/status') return json(status)
  if (url.startsWith('/api/cameras/')) {
    const stream = new URL(request.url())
    cameras.push(stream)
    const role = url.split('/')[3]
    if (stream.searchParams.get('device') !== health.yaml[role + '_cam']) {
      errors.push('Preview does not match saved device: ' + stream.href)
    }
    return route.fulfill({ contentType: 'image/svg+xml',
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480"><rect width="640" height="480" fill="#264159"/><text x="58" y="226" font-size="22" fill="white">' + url + '</text></svg>' })
  }
  if (url === '/api/pick/start') {
    const body = request.postDataJSON()
    starts.push({ body, headers: request.headers() })
    telemetry.state = 'TELEOP_RECORD'
    status = { ...status, repo_id: body.repo_id, task: body.task, fps: body.fps, phase: 'preparing',
      recording_id: 'test-' + starts.length }
    return json(status)
  }
  if (url === '/api/pick/stop') {
    const body = request.postDataJSON()
    stops.push(body)
    telemetry.state = 'IDLE_MONITOR'
    status.phase = body.save ? 'saving' : 'discarded'
    return json(status)
  }
  if (url === '/api/jobs/start') {
    jobs.push(request.postDataJSON())
    return json(telemetry.job)
  }
  if (url !== '/favicon.ico') errors.push('Unexpected request ' + url)
  return route.abort()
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
    assert.equal(await id('nav-trajectory').count(), 0)
    await click('nav-pick')
    assert.equal(await id('pick-task').inputValue(), defaultTask)
    await id('pick-repo').fill('local/tray')
    await id('pick-task').fill(newTask)
    releaseInitial()
    await page.getByText('设备 2').waitFor()
    await page.getByText(/已找到同名数据集/).waitFor()
    assert.equal(await id('pick-repo').inputValue(), 'local/tray')
    assert.equal(await id('pick-task').inputValue(), newTask)
    await expectDisabled('pick-start', true)
    await id('pick-repo').fill('local/tray2')
    await expectDisabled('pick-start', false)
    await id('pick-repo').fill('local/tray')
    await expectDisabled('pick-fps', true)
    assert.equal(await id('pick-task').isEditable(), false)
    assert.equal(await id('pick-task').inputValue(), defaultTask)
    assert.equal(await id('pick-fps').inputValue(), '15')
    await id('pick-repo').fill('local/tray2')
    await expectDisabled('pick-fps', false)
    assert.equal(await id('pick-task').inputValue(), newTask)
    assert.equal(await id('pick-fps').inputValue(), '10')
    assert.deepEqual(cameras, [])
    await click('pick-preview')
    await page.getByText('640 × 480').nth(1).waitFor()
    assert.deepEqual(cameras.map(stream => stream.pathname).sort(), ['/api/cameras/front/stream', '/api/cameras/wrist/stream'])
    await page.locator('.pick-joints').getByText('1612').waitFor()
    await page.locator('.pick-joints').getByText('1601').waitFor()
    await shot('setup')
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
    await click('pick-start')
    await page.getByRole('dialog').getByText(/60 秒.*舍弃/).waitFor()
    await click('cancel-action')
    assert.equal(starts.length, 0)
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
    assert.deepEqual(stops, [{ recording_id: 'test-1', save: false }])
    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    Object.assign(status, { phase: 'recording', frames: 37, actual_fps: 9.98, max_skew_ms: 17, elapsed_s: 3.7 })
    await id('pick-save').waitFor()
    await shot('recording')
    const clipping = await page.locator('.pick-stage, .pick-joints, .pick-panel, nav').evaluateAll(
      els => els.filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.className))
    assert.deepEqual(clipping, [])
    await click('nav-control')
    await page.locator('.pick-task').getByText('停止并保存').click()
    await click('nav-pick')
    await page.getByRole('status').filter({ hasText: '正在保存' }).waitFor()
    assert.deepEqual(stops[1], { recording_id: 'test-2', save: true })
    Object.assign(status, { phase: 'saved', episodes: 1, total_frames: 37, root: 'sim-cache/local/test_set' })
    await id('pick-train').waitFor()
    await shot('saved')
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

    await click('nav-pick')
    await expectDisabled('pick-fps', true)
    assert.equal(await id('pick-task').isEditable(), false)
    assert.equal(await id('pick-task').inputValue(), newTask)
    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    Object.assign(status, { phase: 'recording', elapsed_s: 55 })
    await id('pick-save').waitFor()
    await page.locator('.pick-panel .warn').filter({ hasText: /60 秒内保存/ }).waitFor()
    Object.assign(status, { phase: 'error', elapsed_s: 60, error: '达到 60 秒上限，本次示教已舍弃' })
    telemetry.state = 'IDLE_MONITOR'
    await page.getByRole('alert').filter({ hasText: /本次示教已舍弃/ }).waitFor()
    assert.equal(await id('pick-train').count(), 0)
    assert.equal(stops.length, 2)

    await click('pick-start')
    await click('confirm-action')
    await id('pick-discard').waitFor()
    status.phase = 'recording'
    await id('pick-save').waitFor()
    telemetry.follower_connected = false
    await page.locator('.links span').filter({ hasText: /从臂\s*SIM_F\s*离线/ }).waitFor()
    await click('pick-discard')
    await id('pick-start').waitFor()
    assert.deepEqual(stops[2], { recording_id: 'test-4', save: false })
    await expectDisabled('pick-start', true)

    // Reopening the same preview must not reuse a previous MJPEG request.
    await click('nav-vision')
    const frontToggle = page.getByRole('button', { name: '全局摄像头开关' })
    const frontImage = page.getByAltText('全局摄像头')
    const openFront = async () => {
      const count = cameras.length
      await frontToggle.click()
      await page.locator('.vision-stage').getByText('640 × 480').waitFor()
      assert.equal(cameras.length, count + 1)
      const stream = cameras[count]
      assert.equal(stream.pathname, '/api/cameras/front/stream')
      assert.equal(await frontImage.evaluate(img => img.src), stream.href)
      return stream
    }
    const first = await openFront()
    const oldImage = await frontImage.elementHandle()
    await frontToggle.click()
    await frontImage.waitFor({ state: 'detached' })
    assert.notEqual(await oldImage.evaluate(img => img.src), first.href)
    await oldImage.dispose()
    const reopened = await openFront()
    assert.notEqual(reopened.href, first.href)
    assert.equal(reopened.searchParams.get('device'), '1')

    // Swap the two physical cameras without a page reload or a gateway restart.
    await click('nav-settings')
    await page.getByLabel('全局摄像头', { exact: true }).fill('2')
    await page.getByLabel('夹爪摄像头', { exact: true }).fill('1')
    const save = page.getByRole('button', { name: '保存并同步硬件配置' })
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
    await click('pick-preview')
    await page.locator('.pick-cameras').getByText('640 × 480').nth(1).waitFor()
    assert.deepEqual(cameras.slice(beforePick).map(s => [s.pathname, s.searchParams.get('device')]).sort(),
      [['/api/cameras/front/stream', '2'], ['/api/cameras/wrist/stream', '1']])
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
    console.log('PASS grasp UI, offline HTTP + WS, 1366x768, start/cancel/save/discard/training, camera reload')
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
