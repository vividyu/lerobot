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
  '/api/follower/pairing', '/api/connect', '/api/follower/control', '/api/follower/pulse',
  '/api/follower/cancel-handover', '/api/motion/read-position', '/api/motion/torque', '/api/motion/estop',
  '/api/motion/jog',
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
  expect(0)
  if (check) return

  let i = start('pair')
  await click('nav-settings')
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
  await title('从臂已锁定')
  await shot('locked')
  expect(i, 'connect')
  assert(current.estop)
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
    if (doubleClick) {
      await title('正在平滑对齐')
      assert(current.firmware.gradual_supported && current.firmware.aligning)
      await shot('aligning')
    }
    await title('正在跟随主臂')
    assert(!current.firmware.aligning)
    assert.equal(await page.locator('.notice.ok').count(), 0, 'no outdated success message during follow')
    expect(index, 'listen', 'read-position', 'torque', 'follow')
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
  const pulseStart = pulses.length
  const started = timeline.find(event => event.phase === phase && event.action === 'listen').time
  await mode('locked')
  const elapsed = Date.now() - started
  assert(elapsed >= 3500 && elapsed < 5100 && pulses.length - pulseStart >= 8)
  record({ elapsed, pulsesWhileWaiting: pulses.length - pulseStart })
  releaseReply()
  await wait(280)
  assert(current.estop && !current.firmware.authorized)
  expect(i, 'listen', 'read-position', 'torque', 'follow', 'cancel-handover', 'estop')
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
  i = start('over limit')
  await switchMode('mode-follow')
  await mode('locked')
  await title('从臂已锁定')
  await until(async () => /J3 偏差 \+513 ticks，允许 ±512 ticks/.test(
    await button('control-note').innerText()), 'joint detail and allowed range')
  assert(!actions.slice(i).includes('follow') && !current.firmware.authorized)
  const note = await button('control-note').innerText()
  assert.equal(note.split('J3 偏差').length, 2)
  assert.match(note, /接管检查未通过/)
  await shot('over-limit')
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
