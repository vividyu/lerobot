// Invoked by nexarm_browser.py only. The server is a fresh, isolated simulation.
const { chromium } = require('playwright')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const [name, rawPort, out, check] = process.argv.slice(2)
const port = Number(rawPort)
assert(Number.isInteger(port) && port > 1024 && port <= 65535 && ![8765, 18765].includes(port))
const origin = 'http://127.0.0.1:' + port
const mac = '02:03:04:05:06:07'
const wait = ms => new Promise(resolve => setTimeout(resolve, ms))
const actions = []
const timeline = []
const errors = []
const pulses = []
const allowed = new Set([
  '/api/follower/pairing', '/api/connect', '/api/disconnect', '/api/follower/control', '/api/follower/pulse',
  '/api/follower/cancel-handover', '/api/motion/read-position', '/api/motion/torque', '/api/motion/estop',
  '/api/motion/jog', '/api/follower/preflight',
])
let owner, current, observer, active, peer, muted = false, reconnects = 0, phase = 'initial'
let page, pauseTorque, resumeTorque, releaseReply
const record = data => timeline.push({ time: Date.now(), phase, ...data })
const summarize = s => s?.firmware?.mode ? s.firmware.mode + (s.firmware.authorized ? ' authorized' : '') : s?.state
async function until(condition, label, timeout = 6600) {
  const deadline = Date.now() + timeout
  while (!await condition()) {
    if (Date.now() > deadline) throw Error(phase + ': timeout ' + label + ' in ' + summarize(current))
    await wait(30)
  }
}
const mode = state => until(() => summarize(current) === state, state)
const button = id => page.getByTestId(id)
const click = id => button(id).click()
const shot = id => page.screenshot({ path: path.join(out, id + '.png') })
const title = text => until(async () => await button('control-title').innerText() === text, text)
const start = label => { phase = label; record({ phase }); return actions.length }
const expect = (index, ...expected) => assert.deepEqual(actions.slice(index), expected, phase)

async function routeHttp(route) {
  const request = route.request(), url = new URL(request.url()), endpoint = url.pathname
  if (url.origin !== origin || endpoint.startsWith('/api/cameras/') ||
      !(request.method() === 'GET' || (request.method() === 'POST' && allowed.has(endpoint)))) {
    errors.push('Blocked ' + request.method() + ' ' + endpoint)
    return route.abort()
  }
  if (request.method() === 'POST') {
    const data = request.postDataJSON() || {}
    const action = data.enable === false ? 'release' : data.action || endpoint.split('/').at(-1)
    if (action === 'pulse') {
      if (data.page_id === owner) pulses.push(Date.now())
      return route.continue()
    }
    actions.push(action)
    record({ action })
    if (action === 'preflight') {
      assert(data.page_id === owner && data.pulse_token && data.session)
      assert.equal(data.session, current.firmware.session)
      assert.equal(summarize(current), 'listening')
      if (phase === 'monitor only') assert.equal(data.handover_id, undefined)
      else if (!['over limit', 'changed target'].includes(phase)) assert.match(data.handover_id, /^[a-f0-9]{32}$/)
    }
    if (action === 'connect') {
      assert.equal(data.follower_port, 'SIM')
      assert(!data.connect_leader && data.firmware_v1)
    }
    if (action === 'pairing') assert.equal(data.mac.toLowerCase(), mac)
    if (action === 'jog') {
      assert.equal(phase, 'slider')
      assert.equal(request.headers()['x-nexarm-page'], owner)
      assert.equal(request.headers()['x-nexarm-session'], String(current.firmware.session))
      assert.equal(data.ticks.length, 6)
      assert(data.ticks[2] > 1160 && data.ticks[2] < 1240)
      record({ sliderTarget: data.ticks })
    }
    if (action === 'torque' || action === 'follow') {
      assert(data.page_id === owner && data.pulse_token && data.session)
      if (action === 'torque') {
        assert.equal(data.enable, true)
        if (pauseTorque) await new Promise(resolve => { resumeTorque = resolve })
      }
      if (action === 'follow' && phase === 'lost follow response') {
        // Let the gateway and C++ controller finish E4. Hold only the successful
        // HTTP reply. The real page must time out despite receiving healthy WS frames.
        const reply = await route.fetch({ maxRedirects: 0 })
        assert.equal(reply.status(), 200)
        assert.equal(summarize(await reply.json()), 'following authorized')
        record({ delayedFollowStatus: reply.status() })
        await new Promise(resolve => { releaseReply = resolve })
        await route.fulfill({ response: reply }).catch(() => {}) // The page aborted this request.
        return
      }
    }
  }
  return route.continue()
}

function routeSocket(socket) {
  const url = new URL(socket.url())
  if (url.protocol !== 'ws:' || url.host !== '127.0.0.1:' + port ||
      !['/ws/telemetry', '/ws/logs'].includes(url.pathname)) {
    errors.push('Blocked WebSocket ' + url.pathname)
    return socket.close()
  }
  const server = socket.connectToServer()
  if (url.pathname === '/ws/logs') return
  const id = url.searchParams.get('page_id')
  assert.match(id, /^[a-f0-9]{32}$/)
  owner ??= id
  if (id === owner) {
    active = socket
    peer = server
    reconnects++
  }
  server.onMessage(raw => {
    const s = JSON.parse(raw)
    assert.equal(s.follower_port, 'SIM')
    if (id !== owner) observer = s
    else {
      if (active !== socket || muted) return
      if (summarize(current) !== summarize(s)) record({ state: summarize(s) })
      current = s
    }
    // Simulate stale feedback only in the browser, before the first power request.
    socket.send(phase === 'stale pose' ? JSON.stringify({ ...s, telemetry_stale: true }) : raw)
  })
}

async function confirm(id, choice = 'confirm-action') {
  const index = actions.length
  await click(id)
  await button('confirm-action').waitFor({ state: 'visible' })
  expect(index)
  if (choice === 'Escape') {
    await shot('confirm-power-down')
    await wait(1400) // exceed the page lease with the confirmation dialog open
    await page.keyboard.press('Escape')
  } else {
    await click(choice)
  }
  await button('confirm-action').waitFor({ state: 'hidden' })
  if (['cancel-action', 'Escape', 'close-action'].includes(choice)) {
    await wait(160)
    expect(index)
  }
}

async function switchMode(id, doubleClick = false) {
  const index = actions.length
  if (doubleClick) await button(id).dblclick()
  else await click(id)
  await until(async () => {
    assert.equal(await button('confirm-action').isVisible(), false, phase + ': unexpected mode confirmation')
    return actions.length > index
  }, 'direct handover request')
  assert.equal(actions[index], id === 'mode-follow' ? 'listen' : 'pc', phase)
}

const shortcut = name => page.locator('details.quick').getByRole('button', { name, exact: true })

async function checkCameraLabels() {
  await click('nav-vision')
  const source = page.locator('#vision-tools select')
  const labels = { wrist: '夹爪摄像头', front: '全局摄像头' }
  const classifyUrl = origin + '/api/vision/classify'
  await page.route(classifyUrl, route => route.fulfill({ json: {
    camera: route.request().postDataJSON().camera, captured_at: '2026-01-01T12:00:00', model_name: 'SIM',
    snapshot_url: 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg"/>',
    top1_class: '模拟样本', confidence: 1, threshold: 0.8, recommended_bin: { number: '1', label: '测试' },
    top5: [], inspection_ms: 12, review_required: false,
  } }))
  assert.deepEqual(await source.locator('option').allTextContents(), Object.values(labels))
  for (const [id, label] of Object.entries(labels)) {
    await source.selectOption(id)
    const header = page.locator('.tile-head').filter({ hasText: label })
    assert(await header.getByRole('button', { name: label + '开关' }).isVisible())
    assert.equal(await header.locator('.tag').innerText(), '拍照源')
    await page.getByRole('button', { name: '单次拍照判类' }).click()
    await page.locator('.result > small').filter({ hasText: label }).waitFor()
  }
  await page.unroute(classifyUrl)
  await shot('vision-cameras')
  await source.selectOption('wrist')
  await click('nav-control')
}

async function checkShortcuts() {
  // Intercept these requests in the page. Never start a real plan or self-test.
  const plans = [], tests = []
  const planUrl = origin + '/api/photo-pose/plan-return'
  const testUrl = origin + '/api/motion/test-arm'
  await page.route(planUrl, route => {
    const body = route.request().postDataJSON()
    plans.push(body)
    return route.fulfill({ json: { ...body, state: 'cancelled', reasons: [], plan_id: 'mock' } })
  })
  await page.route(testUrl, route => {
    tests.push(route.request().postDataJSON())
    return route.fulfill({ json: {} })
  })
  try {
    for (const [name, id] of [['回待命位', 'home'], ['高位待命', 'high_home']]) {
      await shortcut(name).click()
      await until(() => plans.length, name)
      assert.deepEqual(plans.shift(), { destination: id })
    }
    await shortcut('完整自检（5 轴）').click()
    await shortcut('开始自检').click()
    await page.locator('details.quick').getByRole('checkbox').check()
    await shortcut('开始自检').scrollIntoViewIfNeeded()
    await shot('quick-actions')
    await shortcut('开始自检').click()
    await shortcut('两轴自检').click()
    await shortcut('开始自检').click()
    await until(() => tests.length === 3, 'self-test profiles')
    assert.deepEqual(tests, [
      { target: 'follower', profile: 'full', include_base: false },
      { target: 'follower', profile: 'full', include_base: true },
      { target: 'follower', profile: 'two_axis', include_base: false },
    ])
  } finally {
    await page.unroute(planUrl)
    await page.unroute(testUrl)
  }
}

async function run(ctx) {
  page = await ctx.newPage()
  page.setDefaultTimeout(5600)
  page.on('response', r => {
    if (r.status() >= 400 && r.request().method() === 'POST') {
      const endpoint = new URL(r.url()).pathname
      record({ rejected: endpoint, status: r.status() })
      if (!['interrupt', 'over limit'].includes(phase) || endpoint !== '/api/motion/torque') errors.push(endpoint + ' ' + r.status())
    }
  })
  await page.goto(origin, { waitUntil: 'domcontentloaded' })
  await mode('DISCONNECTED')
  await wait(400)
  const source = page.locator('.statusbar .pose-source')
  await source.waitFor()
  assert.equal(await source.innerText(), '示例姿态')
  assert.equal(await page.locator('.pose-frozen-overlay').count(), 0)
  await shot('offline')
  assert(await shortcut('回待命位').isDisabled() && await shortcut('开始自检').isDisabled())
  expect(0)
  if (check) return

  await checkCameraLabels()
  let i = start('pair')
  await click('nav-settings')
  assert.equal(await page.getByText('从臂自检', { exact: true }).count(), 0)
  await button('pairing-mac').fill(mac)
  await click('pairing-save')
  await button('pairing-edit').waitFor()
  expect(i, 'pairing')
  await shot('pairing')
  i = start('cancel pairing replacement')
  await click('pairing-edit')
  await button('pairing-mac').fill('02:03:04:05:06:08')
  await click('pairing-save')
  await button('pairing-confirm').waitFor()
  await click('pairing-cancel')
  await button('pairing-edit').waitFor()
  expect(i)
  await click('nav-control')
  i = start('read-only connection')
  await click('header-connect')
  await mode('locked')
  const independent = current.firmware.autonomous_follow
  await title(independent ? '原厂控制 · 工控台未接管' : '从臂已锁定')
  await shot('locked')
  expect(i, 'connect')
  assert.equal(current.estop, !independent)
  const direct = current.firmware.direct_follow
  const gradual = current.firmware.gradual_supported
  assert.equal(typeof direct, 'boolean')
  assert.equal(typeof gradual, 'boolean')
  if (direct) {
    const warning = await button('direct-warning').innerText()
    assert.match(warning, /无几何防碰撞.*跟随不额外限速/)
    if (!gradual) {
      assert.match(warning, /突然动作/)
      assert.doesNotMatch(warning, /渐进对齐|平滑对齐/)
      if (independent) assert.match(warning, /断开串口不会停止跟随/)
    }
  } else assert.equal(await button('direct-warning').count(), 0)
  i = start('unlock')
  await confirm('unlock', 'cancel-action')
  await confirm('unlock')
  await mode('pc')
  await title('电脑控制 · 待上电')
  expect(i, 'unlock', 'pc')
  assert(!current.estop && !current.firmware.authorized)
  i = start('stale pose')
  await title('从臂位置未更新')
  assert.equal(await source.innerText(), '历史位置')
  assert.equal(await page.locator('.pose-frozen-overlay').count(), 0)
  assert(await button('mode-follow').isDisabled() && await button('live-mode').isDisabled())
  await page.getByTitle('适应视窗').click()
  const originalSize = page.viewportSize()
  for (const [width, height] of [[1366, 768], [1920, 1080]]) {
    await page.setViewportSize({ width, height })
    const tag = await source.boundingBox()
    const tools = await page.locator('.view-tools').boundingBox()
    assert(tag && tools && tag.y >= tools.y + tools.height, 'pose status must be below the viewport tools')
    assert(await page.locator('.statusbar').evaluate(bar => bar.scrollWidth <= bar.clientWidth))
  }
  await page.setViewportSize(originalSize)
  await shot('stale-pose')
  expect(i)
  i = start('power')
  await title('电脑控制 · 待上电')
  await source.waitFor({ state: 'hidden' })
  await confirm('torque-on', 'cancel-action')
  await confirm('torque-on')
  await mode('pc authorized')
  await title('电脑控制 · 已请求上电')
  await checkShortcuts()
  expect(i, 'torque')
  i = start('preview')
  await click('preview-mode')
  const joint = button('joint-3')
  const atRest = await joint.inputValue()
  await joint.press('ArrowRight')
  assert.notEqual(await joint.inputValue(), atRest)
  await click('live-mode')
  await until(async () => await joint.inputValue() === atRest, 'preview reset')
  assert.equal(await button('live-mode').getAttribute('aria-pressed'), 'true')
  expect(i)
  i = start('slider')
  await joint.scrollIntoViewIfNeeded()
  const [x, y, dx] = await joint.evaluate(el => {
    const box = el.getBoundingClientRect(), track = box.width - 13
    const ratio = (el.valueAsNumber - Number(el.min)) / (Number(el.max) - Number(el.min))
    const rtl = getComputedStyle(el).direction === 'rtl'
    return [box.left + 6.5 + track * (rtl ? 1 - ratio : ratio), box.top + box.height / 2,
      track * (rtl ? -35 : 35) / (el.max - el.min)]
  })
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + dx, y)
  await page.mouse.up()
  await until(() => current.state === 'JOG_CONTROL', 'jog running')
  await until(() => current.state === 'IDLE_MONITOR' && current.follower_ticks[2] > 1160, 'jog feedback')
  assert.equal(Number(await joint.inputValue()), current.follower_ticks[2])
  expect(i, 'jog')
  i = start('read')
  await click('preview-mode')
  await click('read-position')
  await until(() => actions.at(-1) === 'read-position', 'position read')
  expect(i, 'read-position')
  await shot('pc')
  i = start('cancel power down while powered')
  const beforeCancel = pulses.length
  for (const choice of ['Escape', 'close-action', 'cancel-action']) {
    await confirm('torque-off', choice)
    assert.equal(summarize(current), 'pc authorized')
    record({ cancelledBy: choice, state: summarize(current) })
  }
  assert(pulses.length >= beforeCancel + 5)
  record({ pulsesDuringCancellation: pulses.length - beforeCancel })
  expect(i)
  i = start('power down')
  await confirm('torque-off')
  await mode('idle')
  await title('电脑控制 · 待上电')
  expect(i, 'release')
  i = start('no signal')
  await switchMode('mode-follow')
  await mode('listening')
  await button('return-pc').waitFor()
  await title('未开始跟随')
  assert.match(await button('control-note').innerText(), /主臂.*信号/)
  await shot('no-signal')
  expect(i, 'listen', 'cancel-handover')
  await click('return-pc')
  await mode('pc')
  await title('电脑控制 · 待上电')
  expect(i, 'listen', 'cancel-handover', 'pc', 'read-position')

  async function follow(label, doubleClick = false) {
    const index = start(label)
    await switchMode('mode-follow', doubleClick)
    await mode('following authorized')
    if (doubleClick && gradual) {
      await title('正在平滑对齐')
      assert(current.firmware.gradual_supported && current.firmware.aligning)
      await shot('aligning')
    }
    await title('正在跟随主臂')
    assert(!current.firmware.aligning)
    assert.equal(await page.locator('.notice.ok').count(), 0, 'no outdated success message during follow')
    expect(index, 'listen', 'read-position', 'preflight', 'torque', 'follow')
  }

  await follow('radio restored, double click', true)
  await shot('following')
  i = start('controlled handoff')
  await switchMode('mode-pc')
  await mode('pc authorized')
  await title('电脑控制 · 已请求上电')
  assert.equal(await button('preview-mode').getAttribute('aria-pressed'), 'true')
  expect(i, 'pc', 'read-position', 'torque')
  await follow('follow again')
  i = start('stop only')
  await click('stop-follow')
  await mode('pc')
  await title('电脑控制 · 待上电')
  await wait(300)
  expect(i, 'pc', 'read-position')

  i = start('interrupt')
  pauseTorque = true
  await switchMode('mode-follow')
  await until(() => resumeTorque, 'pending torque')
  await click('estop')
  await mode('locked')
  await title('从臂已锁定')
  pauseTorque = false
  resumeTorque()
  await wait(420)
  assert(!actions.slice(i).includes('follow') && current.estop && !current.firmware.authorized)
  await shot('interrupted')
  await confirm('unlock')
  await mode('pc')
  await title('电脑控制 · 待上电')

  i = start('lost stop response')
  await click('estop')
  await mode('unknown')
  await title('急停未确认')
  assert(current.estop && !await button('unlock').isVisible())
  assert.equal(await button('estop').innerText(), '重发急停')
  await shot('stop-unconfirmed')
  await click('estop')
  await mode('locked')
  expect(i, 'estop', 'estop')
  await confirm('unlock')
  await mode('pc')
  await title('电脑控制 · 待上电')

  i = start('lost follow response')
  await switchMode('mode-follow')
  await until(() => releaseReply, 'successful E4 response')
  await mode('following authorized')
  if (independent) {
    // The HTTP response is unavailable, but E4 is complete. No automatic E1.
    await wait(4250)
    releaseReply()
    await wait(300)
    await mode('following authorized')
    assert.deepEqual(actions.slice(i, i + 5), ['listen', 'read-position', 'preflight', 'torque', 'follow'])
    assert(actions.slice(i + 5).every(x => x === 'cancel-handover'))
    await exerciseIndependentFollow(ctx, follow)
    return
  }
  const pulseStart = pulses.length
  const started = timeline.find(event => event.phase === phase && event.action === 'listen').time
  await mode('locked')
  const elapsed = Date.now() - started
  assert(elapsed >= 3500 && elapsed < 5100 && pulses.length - pulseStart >= 8)
  record({ elapsed, pulsesWhileWaiting: pulses.length - pulseStart })
  releaseReply()
  await wait(280)
  assert(current.estop && !current.firmware.authorized)
  expect(i, 'listen', 'read-position', 'preflight', 'torque', 'follow', 'cancel-handover', 'estop')
  await title('从臂已锁定')
  await shot('late-follow-locked')
  await confirm('unlock')
  await mode('pc')
  await title('电脑控制 · 待上电')
  await follow('resume explicitly')

  i = start('observer')
  // Playwright 1.62 forces focus on its own CDP session. A separate session
  // cannot undo that override. Restore normal focus and verify actual visibility.
  const cdp = page._connection.toImpl(page).delegate._mainFrameSession._client
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: false })
  const other = await ctx.newPage()
  await other.goto(origin)
  await other.bringToFront()
  await until(() => observer?.pulse_owner === false, 'observer cannot renew')
  assert.equal(await page.evaluate(() => document.visibilityState), 'hidden')
  const before = reconnects, old = peer, offset = pulses.length
  await wait(1200)
  await active.close({ code: 1000 })
  await old.close({ code: 1000 }).catch(() => {})
  await until(() => reconnects > before && current.pulse_owner, 'owner WS reconnected')
  await wait(1500)
  await mode('following authorized')
  const gaps = pulses.slice(offset + 1).map((t, j) => t - pulses[offset + j])
  assert(gaps.length >= 4 && Math.max(...gaps) < 1200)
  const visibility = await page.evaluate(() => document.visibilityState)
  assert.equal(visibility, 'hidden')
  record({ maxGapMs: Math.max(...gaps), visibility })
  start('lost telemetry')
  muted = true
  await until(() => observer?.estop && observer?.firmware?.mode === 'locked', 'board latch')
  muted = false
  await mode('locked')
  const atLoss = pulses.length
  await wait(520)
  assert(current.estop && !current.firmware.authorized && pulses.length === atLoss)
  expect(i)
  await page.bringToFront()
  await title('从臂已锁定')
  assert.match(current.error, /控制页面已失去响应/)
  await shot('latched')

  await confirm('unlock')
  await mode('pc')
  await title('电脑控制 · 待上电')
  if (direct) {
    await follow('large gap')
    await until(() => current.follower_ticks[2] === 1963, 'J3 completed a +513 transition')
    await shot('large-gap')
    await click('stop-follow')
  } else {
    i = start('over limit')
    await switchMode('mode-follow')
    await mode('listening')
    await title('主臂预检 · 调整姿态')
    await until(async () => /J3 偏差 \+513 ticks，允许 ±512 ticks/.test(
      await button('control-note').innerText()), 'joint detail and allowed range')
    assert.deepEqual(actions.slice(i, i + 4), ['listen', 'read-position', 'preflight', 'cancel-handover'])
    assert(actions.slice(i + 4).every(x => x === 'preflight'))
    assert(!current.firmware.authorized && await button('mode-follow').isDisabled())
    const note = await button('control-note').innerText()
    assert.equal(note.split('J3 偏差').length, 2)
    assert.equal(await button('preflight-result').getAttribute('data-stage'), 'limits')
    await shot('over-limit')
    await click('return-pc')
  }
  await mode('pc')
  await title('电脑控制 · 待上电')

  i = start('monitor only')
  assert.equal(await button('preview-leader').innerText(), direct ? '主臂预览' : '主臂预检')
  await click('preview-leader')
  await mode('listening')
  await until(async () => await button('preflight-result').getAttribute('data-stage') === (direct ? 'direct' : 'target'),
    'show actual firmware preview policy')
  await title(direct ? '主臂位置预览' : '主臂目标需调整')
  assert.match(await button('preflight-start').innerText(), direct ? /1963/ : /1450/)
  assert.match(await button('preflight-target').innerText(), /1004/)
  assert.equal(await button('mode-follow').isEnabled(), direct)
  if (direct) assert.doesNotMatch(await button('preflight-result').innerText(), /净距|预检通过/)
  assert.equal(await page.locator('.notice.ok').count(), 0)
  const details = button('preflight-result').locator('details')
  await details.locator('summary').click()
  assert.match(await details.innerText(), /978 · 3144 · 1004 · 2048 · 2120 · 2597/)
  await shot(direct ? 'direct-preview' : 'target-blocked')
  await until(async () => /1450/.test(await button('preflight-target').innerText()), 'radio target update')
  await title(direct ? '主臂位置预览' : '主臂预检通过')
  assert.equal(await button('preflight-result').getAttribute('data-stage'), direct ? 'direct' : 'ready')
  assert.match(await button('preflight-target').innerText(), /1450/)
  assert(await button('mode-follow').isEnabled())
  await wait(650)
  await mode('listening')
  assert.equal(actions[i], 'listen')
  assert(actions.length - i > 6 && actions.slice(i + 1).every(x => x === 'preflight'))
  await shot(direct ? 'direct-updated' : 'preview-ready')

  i = start('changed target')
  await click('mode-follow')
  await title(direct ? (gradual ? '正在平滑对齐' : '正在跟随主臂') : '主臂目标需调整')
  const listen = actions.indexOf('listen', i)
  assert(listen >= i && actions.slice(i, listen).every(x => x === 'preflight'))
  if (direct) {
    expect(listen, 'listen', 'read-position', 'preflight', 'torque', 'follow')
    assert(current.firmware.authorized)
    assert.equal(current.firmware.aligning, gradual)
    if (!gradual) await until(() => current.follower_ticks[2] === 1004, 'latest absolute leader target')
    await click('estop')
    await mode('locked')
    await title('从臂已锁定')
    await button('preflight-result').waitFor({ state: 'hidden' })
    await wait(650)
    assert.equal(actions.at(-1), 'estop')
    return
  }
  assert.deepEqual(actions.slice(listen, listen + 4), ['listen', 'read-position', 'preflight', 'cancel-handover'])
  assert(actions.slice(listen + 4).every(x => x === 'preflight'))
  assert(!current.firmware.authorized && await button('mode-follow').isDisabled())
  await click('return-pc')
  await mode('pc')
  await title('电脑控制 · 待上电')
  await button('preflight-result').waitFor({ state: 'hidden' })
  i = start('monitor closed')
  await wait(650)
  expect(i)
  await click('estop')
  await mode('locked')
  await title('从臂已锁定')
  expect(i, 'estop')
}

async function exerciseIndependentFollow(ctx, follow) {
  const i = start('independent background')
  const pulseCount = pulses.length
  const cdp = page._connection.toImpl(page).delegate._mainFrameSession._client
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: false })
  const other = await ctx.newPage()
  await other.goto(origin)
  await other.bringToFront()
  await until(() => summarize(observer) === 'following authorized', 'observer following')
  assert.equal(await page.evaluate(() => document.visibilityState), 'hidden')
  muted = true
  await wait(2300) // No owner telemetry for longer than the page lease.
  assert.equal(summarize(observer), 'following authorized')
  assert.equal(pulses.length, pulseCount)
  muted = false
  await other.close()
  await page.close()
  await wait(2400) // All UI connections are gone, not just hidden.
  owner = current = undefined
  page = await ctx.newPage()
  page.setDefaultTimeout(5600)
  await page.goto(origin)
  await mode('following authorized')
  await title('正在跟随主臂')
  assert.equal(pulses.length, pulseCount)
  expect(i)
  await shot('independent-reopened')

  const released = start('independent disconnect')
  await click('nav-settings')
  await click('disconnect')
  await button('confirm-action').waitFor()
  assert.match(await page.locator('body').innerText(), /断开串口不会停止跟随/)
  await click('confirm-action')
  await mode('DISCONNECTED')
  await wait(2150)
  expect(released, 'disconnect')
  await click('header-connect')
  await mode('following authorized')
  await title('正在跟随主臂')
  await until(() => current.follower_ticks[2] === 1860, 'leader changed with USB disconnected')
  await shot('independent-reconnected')
  expect(released, 'disconnect', 'connect')
  await click('stop-follow')
  await mode('pc')
  await title('电脑控制 · 待上电')
  expect(released, 'disconnect', 'connect', 'pc', 'read-position')

  await follow('independent explicit restart')
  const stop = start('independent explicit stop')
  await click('estop')
  await mode('locked')
  await title('从臂已锁定')
  expect(stop, 'estop')
  assert(current.estop && !current.firmware.authorized)
}

async function main() {
  const browser = await chromium.launch({
    channel: name === 'edge' ? 'msedge' : 'chrome',
    headless: true,
    ignoreDefaultArgs: ['--disable-background-timer-throttling', '--disable-backgrounding-occluded-windows',
      '--disable-renderer-backgrounding'],
    args: ['--disable-extensions', '--disable-background-networking', '--disable-sync', '--enable-unsafe-swiftshader',
      '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1', '--no-proxy-server'],
  })
  try {
    const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 }, serviceWorkers: 'block' })
    ctx.on('page', p => p.on('pageerror', e => errors.push(String(e))))
    await ctx.route('**/*', routeHttp)
    await ctx.routeWebSocket(/.*/, routeSocket)
    await run(ctx)
    assert.deepEqual(errors, [])
    console.log('PASS', name, browser.version(), actions)
  } catch (error) {
    await shot('failure').catch(() => {})
    throw error
  } finally {
    resumeTorque?.()
    releaseReply?.()
    const result = { browser: name, version: browser.version(), timeline, errors, pulses: pulses.length, reconnects }
    fs.writeFileSync(path.join(out, 'browser.json'), JSON.stringify(result, null, 2))
    if (page) {
      await Promise.all(page.context().pages().map(p => p.close()))
      await page.context().close()
    }
    await browser.close()
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
