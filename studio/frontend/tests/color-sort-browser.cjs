// node tests/color-sort-browser.cjs [dist] [optional-screenshot-folder]
// All network, sockets, frames and arm responses are simulated in this process.
const assert = require('node:assert/strict')
const path = require('node:path')
const { chromium } = require('playwright')
const dist = path.resolve(process.argv[2] || 'dist')
const out = process.argv[3]
const root = '/api/color-sort'
const errors = [], writes = []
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
  job: telemetry.job, telemetry, yaml: { front_cam: '0', wrist_cam: '1' }, sorting_config: {}, policies: [], datasets: [],
  calibration: {
    zero_ticks: Array(6).fill(2048), sign: Array(6).fill(1), offset_deg: Array(6).fill(0),
    gripper_open_ticks: 1195, gripper_closed_ticks: 2833, jaw_max_travel_m: 0.025,
  },
}

const config = {
  pick: [[15,30,100,-70], [280,30,250,-70], [280,442,250,70], [15,442,100,70], [147.5,236,175,0]],
  place: [[350,30,100,80], [600,30,250,80], [600,442,250,220], [350,442,100,220], [475,236,175,150]],
  wrist: { center:[320,240], hold_box:[280,205,80,70], matrix:[[0.1,0],[0,0.15]], yaw_deg:12 },
  pick_z: 18, place_z: 45, transit_z: 110, hover_mm: 35, open_tick: 1450, close_tick: 2400, roll_tick: 2048,
}
const state = {
  phase:'idle', config:null, message:'请先完成双摄标定。', scene:null, scan_id:'', plan_id:'', image:'', wrist_image:'',
  steps:['张开夹爪','接近玉石','移至预抓高度','夹爪视觉纠偏','下降抓取','合爪','提起核验','搬运至同色盘','下降至释放高度','松爪','垂直撤离','复核落点'],
  corrections:[], color:'green', step:'',
}
const stone = { kind:'stone', color:'green', uv:[154,221], xy:[183,-14], radius_mm:15, box:[137,204,34,34] }
const tray = { kind:'tray', color:'green', uv:[480,200], xy:[186,139], radius_mm:42, box:[420,140,120,120] }
const items = [stone, {...stone, color:'red', uv:[90,95], box:[73,78,34,34]}, {...stone, color:'white', uv:[228,356], box:[211,339,34,34]}, tray,
  {...tray, color:'blue', uv:[410,88], box:[366,44,88,88]}, {...tray, color:'yellow', uv:[522,354], box:[467,299,110,110]}]
let image, wrist, holdPlan = false
async function mock(route) {
  const request = route.request()
  const { hostname, pathname: url } = new URL(request.url())
  if (hostname !== 'studio.invalid') return route.abort()
  const json = data => route.fulfill({ json: data })
  if (url === '/' || url.startsWith('/assets/')) return route.fulfill({ path: path.join(dist, url === '/' ? 'index.html' : url) })
  if (url === '/urdf/nexarm.urdf') return route.fulfill({ contentType:'text/xml', body:'<robot name="sim"><link name="base_link"/></robot>' })
  if (url === '/api/health') return json(health)
  if (url === '/api/photo-pose') return json({available:false})
  if (url === '/api/follower/pairing') return json({mac:''})
  if (url === '/api/follower/pulse') return json({ok:true})
  if (url === '/api/pick/status') return json({phase:'idle'})
  if (url === root + '/status') {
    if (state.phase === 'planning' && !holdPlan) Object.assign(state, { phase:'ready', plan_id:'b'.repeat(32), message:'预检通过，请在 60 秒内确认。' })
    return json(state)
  }
  if (request.method() !== 'POST' || !url.startsWith(root)) {
    if (url !== '/favicon.ico') errors.push('Unexpected request ' + url)
    return route.abort()
  }
  const body = request.postDataJSON()
  const action = url.slice(root.length + 1)
  writes.push({action, body, headers:request.headers()})
  if (action === 'snapshot') return json({image:body.camera === 'front' ? image : wrist})
  if (action === 'calibrate') Object.assign(state, {config:body.config,message:'已保存标定'})
  else if (action === 'scan') {
    const valid = body.color === 'green'
    Object.assign(state, {phase:'scanned', image, color:body.color, scan_id: valid ? 'a'.repeat(32) : '', plan_id:'', message:'请核对识别结果。', scene:{
      stone:valid ? stone : null, tray:valid ? tray : null, items, reason:valid ? '' : '未找到同色盘子',
    }})
  } else if (action === 'plan') Object.assign(state, {phase:'planning',message:'正在预检'})
  else if (action === 'start') {
    Object.assign(state, {phase:'running', plan_id:'', scan_id:'', wrist_image:wrist, step:'夹爪视觉纠偏', message:'夹爪视觉纠偏',corrections:[[2.3,-1.4]]})
    Object.assign(telemetry, {state:'JOG_CONTROL',motion_label:'按颜色分拣'})
  } else if (action === 'stop') {
    Object.assign(state, {phase:'stopped', message:'停止分拣，不自动回位。', plan_id:'', scan_id:''})
    Object.assign(telemetry, {state:'IDLE_MONITOR',motion_label:''})
  } else errors.push('Unexpected request ' + url)
  return json(state)
}
async function run() {
  const browser = await chromium.launch({ executablePath:process.env.NEXARM_CHROMIUM, args:['--enable-unsafe-swiftshader'] })
  let timer, page
  try {
    const context = await browser.newContext({ viewport:{width:1366,height:768}, serviceWorkers:'block' })
    await context.route('**/*', mock)
    await context.routeWebSocket('**/*', ws => {
      if (ws.url().includes('/ws/telemetry')) timer = setInterval(() => ws.send(JSON.stringify(telemetry)), 70)
    })
    page = await context.newPage()
    page.setDefaultTimeout(5500)
    page.on('pageerror', err => errors.push(err.message))
    const id = name => page.getByTestId(name)
    const btn = name => page.getByRole('button',{name,exact:true})
    const click = name => btn(name).click()
    const shot = async name => { if (out) await page.screenshot({path:path.join(out, name + '.png')}) }
    await page.goto('https://studio.invalid/')
    ;[image,wrist] = await page.evaluate(() => {
      const canvas = document.createElement('canvas')
      canvas.width=640
      canvas.height=480
      const c=canvas.getContext('2d')
      function circle(x,y,r,color) {
        c.fillStyle = color
        c.beginPath()
        c.arc(x,y,r,0,2*Math.PI)
        c.fill()
      }
      c.fillStyle='#494e59'
      c.fillRect(0,0,640,480)
      c.fillStyle='#c5c5c5'
      c.fillRect(15,30,265,412)
      circle(154,221,17,'#137542')
      circle(90,95,17,'#bb1919')
      circle(228,356,17,'#ffffff')
      circle(480,200,60,'#137542')
      circle(480,200,52,'#30a16a')
      circle(410,88,44,'#134a95')
      circle(410,88,38,'#3276d8')
      circle(522,354,55,'#ab7615')
      circle(522,354,48,'#ecc64c')
      const front=canvas.toDataURL('image/jpeg')
      c.fillRect(0,0,640,480)
      c.fillStyle='#c5c5c5'
      c.fillRect(0,0,640,480)
      circle(322,238,62,'#137542')
      c.fillStyle='#141821'
      c.fillRect(0,196,226,88)
      c.fillRect(418,196,222,88)
      return [front,canvas.toDataURL('image/jpeg')]
    })
    await id('nav-sorting').click()
    await id('sort-setup').click()
    assert.equal(writes.length,0)
    await id('sort-snapshot').click()
    await id('sort-mark').click({position:{x:20,y:20}})
    assert.ok(Number(await page.getByLabel('玉石平面第1点U').inputValue()) > 0)
    await page.locator('#sorting-tools input[type=file]').setInputFiles({
      name:'test.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(config)),
    })
    await page.getByText(/已导入草稿/).waitFor()
    await shot('sort-setup')
    await click('下一步')
    await click('下一步')
    await id('sort-snapshot').click()
    await page.getByText('用两个标记点计算矩阵').click()
    for (const [key, values] of [['A',[420,240,10,0]], ['B',[520,240,20,0]]]) {
      for (const [idx,name] of ['U','V','X','Y'].entries()) await page.getByLabel('标记点'+key+name).fill(String(values[idx]))
    }
    await click('计算并填入')
    await page.getByText(/不能与钳口中心共线/).waitFor()
    for (const [idx,name] of ['U','V','X','Y'].entries()) await page.getByLabel('标记点B'+name).fill(String([320,340,0,15][idx]))
    await click('计算并填入')
    await page.getByText(/已填入纠偏矩阵/).waitFor()
    await click('下一步')
    await click('保存标定')
    await id('cancel-action').click()
    assert.equal(writes.length,2)
    await click('保存标定')
    await id('confirm-action').click()
    await id('sort-scan').waitFor()
    assert.deepEqual(writes.at(-1).body,{config,confirmed:true})
    await click('红色')
    await id('sort-scan').click()
    await page.getByText('未找到同色盘子').waitFor()
    assert.equal(await id('sort-plan').isDisabled(),true)
    await click('绿色')
    await id('sort-scan').click()
    await page.locator('svg[aria-label="全局识别框"] g.chosen').first().waitFor()
    assert.equal(await page.locator('svg[aria-label="全局识别框"] g.chosen').count(),2)
    telemetry.telemetry_stale = true
    await page.locator('[data-testid=sort-plan]:disabled').waitFor()
    telemetry.telemetry_stale = false
    holdPlan = true
    await id('sort-plan').click()
    await id('sort-stop').click()
    holdPlan = false
    await id('sort-scan').click()
    await id('sort-plan').click()
    await id('sort-start').waitFor()
    assert.deepEqual(writes.at(-1).body,{scan_id:'a'.repeat(32)})
    if (await page.locator('button.notice').count()) await page.locator('button.notice').click()
    assert.equal(await page.locator('svg[aria-label="全局识别框"] g').count(), 6)
    if (out) await page.locator('button.notice').waitFor({state:'hidden'})
    await shot('sort-ready')
    await id('sort-start').click()
    await id('cancel-action').click()
    assert.equal(writes.filter(w=>w.action==='start').length,0)
    await id('sort-start').click()
    await id('confirm-action').waitFor()
    telemetry.firmware.session++
    await id('confirm-action').waitFor({state:'hidden'})
    assert.equal(writes.filter(w=>w.action==='start').length,0)
    await id('sort-scan').click()
    await id('sort-plan').click()
    await id('sort-start').click()
    await id('confirm-action').click()
    await page.getByText('2.3 / -1.4').waitFor()
    const start = writes.at(-1)
    assert.deepEqual(start.body,{plan_id:'b'.repeat(32),confirmed:true})
    assert.equal(start.headers['x-nexarm-session'],'43')
    assert.equal(start.headers['x-nexarm-page'].length,32)
    assert.equal(await id('sort-scan').count(),0)
    assert.equal(await id('estop').isEnabled(),true)
    await page.setViewportSize({width:1920,height:1080})
    await shot('sort-running')
    await id('nav-control').click()
    await id('sort-stop').click()
    assert.equal(writes.at(-1).action,'stop')
    assert.equal(writes.filter(w=>w.action==='start').length,1)
    assert.deepEqual(errors,[])
    console.log('PASS color sorting UI: offline calibration, two-point map, color matching, gated arm, review, session change and stop')
  } catch(e) {
    if (out && page) await page.screenshot({path:path.join(out,'failed.png')})
    console.error(errors)
    throw e
  } finally {
    clearInterval(timer)
    await browser.close()
  }
}
run().catch(e=>{console.error(e);process.exitCode=1})
