// node tests/mechanical-browser.cjs [dist] [optional-screenshot-folder]
// All network, sockets, jog receipts and measurements are simulated in this process.
const assert = require('node:assert/strict')
const path = require('node:path')
const { chromium } = require('playwright')
const dist = path.resolve(process.argv[2] || 'dist')
const out = process.argv[3]
const root = '/api/calibration/mechanical'
const errors = [], writes = [], runs = []
const returns = [], executions = [], cancellations = []
let plan, allowReturn = false
let releaseVision
const visionCheck = new Promise(resolve => { releaseVision = resolve })
const ticks = [900, 1800, 1601, 2066, 2100, 2400]
const telemetry = {
  ts: 1, state: 'IDLE_MONITOR', sync_mode: 'pc', estop: false,
  follower_connected: true, leader_connected: false, torque_requested: true,
  follower_port: 'SIM_F', leader_port: 'SIM_L', poll_hz: 40, latency_ms: 5, torque_enabled: true,
  firmware: { version: 1, session: 42, mode: 'pc', authorized: true, fault: 0, fresh: true },
  pulse_owner: true, pulse_token: 'sim', limit_status: Array(6).fill('ok'),
  follower_ticks: ticks, commanded_ticks: ticks,
  joint_limits: Array(6).fill([0,4095]), urdf_joints: { joint1: 0 },
  tcp: { x_mm: 0, y_mm: 0, z_mm: 0, roll_deg: 0, pitch_deg: 0, yaw_deg: 0 },
  job: { running: false, kind: '', pid: null },
  error: '', motion_label: '', motion_progress: 0, record_frames: 0, record_fps: 0,
}
const health = {
  job: telemetry.job, telemetry, yaml: {}, sorting_config: {}, policies: [], datasets: [],
  scene_type: 'open_table',
  sort_table: {
    surveyed: true, board_model: 'u_r1', board_bounds: [-219.7, -540, 580.3, 60],
    corner: {width_mm: 248, depth_mm: 120, surface_z_mm: 0}, obstacles: [],
    pick_bounds: [130.3, -185, 240.3, -70], place_bounds: [-72.7, -287, 49.3, -169],
    marker_size_mm: 46, fixed_drop: {xy: [46.3, -234]},
    destinations: [
      {id: 1, color: 'green', xy: [46.3, -234]}, {id: 2, color: 'red', xy: [-63.7, -172]},
      {id: 3, color: 'brown', xy: [-69.7, -284]},
    ],
  },
  calibration: {
    zero_ticks: Array(6).fill(2048), sign: Array(6).fill(1), offset_deg: Array(6).fill(0),
    gripper_open_ticks: 1195, gripper_closed_ticks: 2833, jaw_max_travel_m: 0.025,
  },
}
let arrival, settling, rejectSample
function simulateJog(id, axis = 3) {
  const target = ticks.slice()
  target[axis - 1] += 100
  arrival = { id, start: ticks, target, actual: target, warning: '' }
}

async function mock(route) {
  const request = route.request()
  const { hostname, pathname: url, searchParams } = new URL(request.url())
  if (hostname !== 'studio.invalid') return route.abort()
  const json = data => route.fulfill({ json: data })
  if (url === '/' || url.startsWith('/assets/')) return route.fulfill({ path: path.join(dist, url === '/' ? 'index.html' : url) })
  if (url === '/urdf/nexarm.urdf') return route.fulfill({ contentType: 'text/xml', body: '<robot name="sim"><link name="base_link"/></robot>' })
  if (url === '/api/health') return json(health)
  if (url === '/api/photo-pose') return json({ available: true })
  if (url === '/api/vision/health') {
    await visionCheck
    return json({ available: true, loaded: true, device: 'mock' })
  }
  if (url === '/api/photo-pose/plan-return') {
    returns.push(request.postDataJSON())
    const { destination } = returns.at(-1)
    // No trajectory means a preview-complete event can never unlock these plans.
    plan = {
      plan_id: 'return-' + returns.length, destination,
      destination_label: destination === 'home' ? '待命位' : '高位待命',
      return_scene: 'R1 实体板', target_ticks: ticks, pick_exit: allowReturn,
      state: 'ready', reasons: allowReturn ? [] : ['模拟预演'], executable: allowReturn,
      warnings: allowReturn ? ['模拟工位复核提醒'] : [],
    }
    return json(plan)
  }
  if (url === '/api/photo-pose/plan') {
    return json({ plan_id: 'photo-test', destination: 'photo', destination_label: '拍照位',
      state: 'ready', target_ticks: ticks, reasons: [], executable: true })
  }
  if (url === '/api/photo-pose/execute' || url === '/api/photo-pose/cancel') {
    const execute = url.endsWith('/execute')
    if (execute) executions.push(request.postDataJSON())
    else cancellations.push(request.postDataJSON())
    plan = { ...plan, state: execute ? 'executing' : 'cancelled', executable: false }
    return json(plan)
  }
  if (url.startsWith('/api/photo-pose/plan/')) return json(plan)
  if (url === '/api/follower/pairing') return json({ mac: '' })
  if (url === '/api/follower/pulse') return json({ ok: true })
  if (url === '/api/pick/status') return json({ phase: 'idle' })
  if (!url.startsWith(root)) {
    if (url !== '/favicon.ico') errors.push('Unexpected request ' + url)
    return route.abort()
  }
  const body = request.postDataJSON() || {}
  if (request.method() === 'POST') writes.push({ url, body, headers: request.headers() })
  const id = searchParams.get('run_id') || body.run_id
  let run = id ? runs.find(r => r.id === id) : runs[0]
  if (url === root + '/runs') {
    run = { ...body, id: 'run-' + runs.length, samples: [], created_at: '2026-12-23T10:00:00.000Z' }
    runs.unshift(run)
  } else if (url === root + '/sample') {
    if (rejectSample) return route.fulfill({ status: 409, json: { detail: '回读波动过大，请重试' } })
    const j = run.axis - 1
    const direction = arrival.target[j] > arrival.start[j] ? 'increasing' : 'decreasing'
    run.samples.push({ ...body, ...arrival, direction, ticks: arrival.actual, spread: Array(6).fill(1), tcp_mm: [210, 0, 60], created_at: run.created_at })
    arrival = null
  } else if (url === root + '/external') {
    run.samples.find(s => s.id === body.sample_id).external_mm = body.external_mm
  } else if (url === root + '/undo') run.samples.pop()
  else if (url !== root) errors.push('Unexpected request ' + url)
  if (run) {
    run.count = run.samples.length
    run.target = run.samples[0]?.target
    run.summary = {
      ready: false, notes: ['仅用于比较，实测需另行填写。'],
      external_count: run.samples.filter(s => s.external_mm).length,
      metrics: run.count ? [
        { label: '关节极差', value: 1, unit: 'ticks', source: 'encoder' },
        { label: '高度', value: 60, unit: 'mm', source: 'model' },
      ] : [],
      curve: run.kind === 'gripper' && run.count ? [{ direction: 'increasing', target_tick: 2500, tick: 2500, width_mm: 4, count: 1, spread_mm: 0 }] : [],
    }
  }
  if (settling) {
    settling = false
    return json({ run, runs, arrival: null, reason: '正在等待点动稳定，请稍后采样。' })
  }
  return json({ run: run || null, runs, arrival, reason: arrival ? '' : '请在控制页完成一次实机点动。' })
}

async function run() {
  const browser = await chromium.launch({ executablePath: process.env.NEXARM_CHROMIUM, args: ['--enable-unsafe-swiftshader'] })
  let timer, page
  try {
    const context = await browser.newContext({ viewport: { width: 1366, height: 768 }, serviceWorkers: 'block' })
    await context.route('**/*', mock)
    await context.routeWebSocket('**/*', ws => {
      if (ws.url().includes('/ws/telemetry')) timer = setInterval(() => ws.send(JSON.stringify(telemetry)), 100)
    })
    page = await context.newPage()
    page.setDefaultTimeout(5000)
    page.on('pageerror', err => errors.push(err.message))
    const id = name => page.getByTestId(name)
    const btn = name => page.getByRole('button', { name, exact: typeof name === 'string' })
    const click = name => btn(name).click()
    const shot = async name => { if (out) await page.screenshot({ path: path.join(out, name + '.png') }) }
    const input = async (field, value) => page.getByLabel('实测 ' + field, { exact: true }).fill(value)
    const ready = () => page.locator('button:enabled').filter({ hasText: '采集关节回读' }).waitFor()
    await page.goto('https://studio.invalid/')
    const home = id('header-home')
    await page.locator('[data-testid="header-home"]:enabled').waitFor()
    assert.equal(await page.locator('.joint-editor .axis').count(), 6)
    const order = await page.locator('.panel-scroll .control-choice, .panel-scroll [data-testid="read-position"], .panel-scroll details.quick, .panel-scroll .joint-editor')
      .evaluateAll(items => items.map(el => el.dataset.testid || el.classList[0]))
    assert.deepEqual(order, ['control-choice', 'read-position', 'quick', 'joint-editor'])
    await shot('control-shortcuts')
    await id('joint-6').scrollIntoViewIfNeeded()
    await shot('control-joints')
    await id('nav-calibration').click()
    await page.getByTitle('收起面板').click()
    await home.click()
    await page.getByText('返程目标 · 待命位').waitFor()
    await page.getByText(/R1 实体板 · 保持夹爪开度/).first().waitFor()
    await page.getByText(/开放桌面 · R1 U 型卡口 · 已标定/).waitFor()
    assert.deepEqual(returns, [{ destination: 'home' }])
    assert.equal(await btn('执行返程 · 待命位').isDisabled(), true)
    assert.equal(await id('preview-mode').getAttribute('aria-pressed'), 'true')
    await shot('home-preview')
    telemetry.telemetry_stale = true
    await page.locator('[data-testid="header-home"]:disabled').waitFor()
    telemetry.telemetry_stale = false
    await page.locator('[data-testid="header-home"]:enabled').waitFor()
    allowReturn = true
    await click('高位待命')
    await click('执行返程 · 高位待命')
    await page.locator('#operation-prompt').filter({ hasText: '模拟工位复核提醒' }).waitFor()
    await id('cancel-action').click()
    assert.deepEqual(executions, [])
    await click('执行返程 · 高位待命')
    await id('confirm-action').waitFor()
    telemetry.estop = true
    await id('confirm-action').waitFor({ state: 'hidden' })
    assert.equal(await home.isDisabled(), true)
    assert.deepEqual(executions, [])
    telemetry.estop = false
    await page.locator('[data-testid="header-home"]:enabled').waitFor()
    telemetry.torque_enabled = false
    await page.locator('[data-testid="header-home"]:disabled').waitFor()
    assert.equal(await btn('高位待命').isDisabled(), true)
    assert.equal(await btn('执行返程 · 高位待命').isDisabled(), true)
    telemetry.torque_enabled = true
    await click('执行返程 · 高位待命')
    await click('确认返程')
    await click('停止返程运动')
    await page.locator('[data-testid="header-home"]:enabled').waitFor()
    assert.deepEqual(executions, [{ plan_id: 'return-2' }])
    assert.deepEqual(cancellations, executions)
    await id('nav-vision').click()
    await click('计算拍照轨迹')
    assert.equal(await btn('移动到拍照位').isDisabled(), true)
    await click('检测后端')
    await btn('检测中').waitFor()
    await page.locator('.return-actions').getByRole('button', { name: '回待命位' }).click()
    await click('执行返程 · 待命位')
    await click('确认返程')
    await click('停止运动')
    await page.locator('[data-testid="header-home"]:enabled').waitFor()
    releaseVision()
    await btn('检测后端').waitFor()
    assert.deepEqual(executions, [{ plan_id: 'return-2' }, { plan_id: 'return-3' }])
    assert.deepEqual(cancellations, executions)
    assert.deepEqual(returns.map(p => p.destination), ['home', 'high_home', 'home'])
    await id('nav-calibration').click()
    const old = page.getByText('URDF 零位校准', { exact: true })
    await old.waitFor()
    await click('机械误差测量')
    await old.waitFor({ state: 'hidden' })
    await btn('创建测量组').waitFor()
    await shot('measurement-new')
    await page.getByLabel('测量组名称').fill('重复 01')
    await click('创建测量组')
    await btn('采集关节回读').waitFor()
    assert.equal(await btn('采集关节回读').isDisabled(), true)
    await click('去控制')
    settling = true
    simulateJog('a')
    await id('nav-calibration').click()
    await ready()
    await shot('measurement-ready')
    await input('X', '0')
    assert.equal(await btn('采样并保存实测值').isDisabled(), true)
    await input('X', '')
    rejectSample = true
    await click('采集关节回读')
    await id('measurement').getByText('回读波动过大，请重试', { exact: true }).waitFor()
    rejectSample = false
    await click('采集关节回读')
    await btn('补录').waitFor()
    const post = writes.at(-1)
    assert.equal(post.headers['x-nexarm-session'], '42')
    assert.equal(post.headers['x-nexarm-page'].length, 32)
    assert.deepEqual(post.body, { run_id: 'run-0', arrival_id: 'a', load_g: 0, external_mm: null })
    assert.equal(await btn('采集关节回读').isDisabled(), true)
    await click('补录')
    await input('X', '1.2')
    await input('Y', '-15')
    await input('Z', '0')
    await click('保存实测值')
    await btn('更正').waitFor()
    assert.deepEqual(writes.at(-1).body.external_mm, [1.2, -15, 0])
    await click('更正')
    await input('Z', '60')
    await click('保存实测值')
    await btn('更正').waitFor()
    assert.deepEqual(writes.at(-1).body.external_mm, [1.2, -15, 60])
    await shot('measurement-repeat')
    assert.equal(await page.getByText('CSV', { exact: true }).getAttribute('href'), root + '/export/run-0.csv')
    assert.equal(await page.getByText('JSON', { exact: true }).getAttribute('href'), root + '/export/run-0')
    await click('载入基准到 3D')
    await id('joint-3').waitFor()
    assert.equal(await id('joint-3').inputValue(), '1701')
    assert.equal(await id('preview-mode').getAttribute('aria-pressed'), 'true')
    const writeCount = writes.length
    simulateJog('other-joint')
    arrival.target[4] += 17
    await id('nav-calibration').click()
    await page.getByText(/J5 目标与基准不同/).waitFor()
    assert.equal(await btn('采集关节回读').isDisabled(), true)
    simulateJog('reverse')
    arrival.start = [...ticks]
    arrival.start[2] = arrival.target[2] + 50
    await click('刷新')
    await page.getByText(/接近方向与首条相反/).waitFor()
    assert.equal(await btn('采集关节回读').isDisabled(), true)
    arrival.start[2] = arrival.target[2] - 3
    await click('刷新')
    await page.getByText(/接近行程只有 3 ticks/).waitFor()
    assert.equal(await btn('采集关节回读').isDisabled(), true)
    simulateJog('repeat')
    await click('刷新')
    await ready()
    assert.equal(writes.length, writeCount)
    arrival = null
    await btn('撤销末条').waitFor()
    await click('撤销末条')
    await id('cancel-action').click()
    assert.equal(runs[0].samples.length, 1)
    await click('撤销末条')
    await id('confirm-action').click()
    await btn('撤销末条').waitFor({ state: 'hidden' })
    assert.equal(runs[0].samples.length, 0)

    for (const [key, label, axis] of [['backlash', '回程间隙', 2], ['gravity', '重力偏差', 2], ['gripper', '夹爪实际开度', 6]]) {
      await click('新建测量组')
      await click(new RegExp('^' + label))
      await page.getByLabel('测量组名称').fill(label)
      if (axis !== 6) await page.getByLabel('从哪个关节接近目标').selectOption(String(axis))
      simulateJog(key, axis)
      await click('创建测量组')
      await ready()
      assert.equal(runs[0].axis, axis)
      assert.equal(runs[0].kind, key)
      if (axis === 6) {
        telemetry.telemetry_stale = true
        await page.locator('button:disabled').filter({ hasText: '采集关节回读' }).waitFor()
        telemetry.telemetry_stale = false
        await ready()
        await input('两爪内距', '-1')
        assert.equal(await btn('采样并保存实测值').isDisabled(), true)
        await input('两爪内距', '4')
        await click('采样并保存实测值')
        await page.getByRole('table', { name: '夹爪开度对照表' }).waitFor()
        await page.setViewportSize({ width: 1920, height: 1080 })
        await shot('measurement-jaws')
      } else if (key === 'gravity') {
        await input('Z 高度', '40')
        await page.getByLabel(/载荷/).fill('25')
        await click('采样并保存实测值')
        await btn('更正').waitFor()
        assert.equal(writes.at(-1).body.load_g, 25)
      }
    }
    await page.getByLabel('选择测量组').selectOption('run-0')
    await page.getByText(/重复定位精度 · J3/).waitFor()
    await click('零位与灯箱')
    await old.waitFor()
    assert.deepEqual(errors, [])
    console.log('PASS mechanical UI: offline HTTP + WS, home/high_home confirmation + stop, photo preview gate, four groups, gated read-only sampling, edit, undo, export links')
  } catch (e) {
    if (out && page) await page.screenshot({ path: path.join(out, 'failed.png') })
    console.error(errors)
    throw e
  } finally {
    releaseVision()
    clearInterval(timer)
    await browser.close()
  }
}
run().catch(e => { console.error(e); process.exitCode = 1 })
