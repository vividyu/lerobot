// node tests/jade-browser.cjs [dist] [optional-screenshot-folder]
// Every HTTP request and WebSocket is intercepted. This suite cannot contact a gateway.
const assert = require('node:assert/strict')
const path = require('node:path')
const { chromium } = require('playwright')
const dist = path.resolve(process.argv[2] || 'dist')
const out = process.argv[3] || path.resolve(__dirname, '../../../outputs/jade-browser')
const errors = [], writes = [], samples = [], versions = []
const date = '2026-05-02T01:12:00Z'
const image = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', 'base64')
const idle = { running: false, kind: '', pid: null }
const telemetry = {
  ts: 1, state: 'DISCONNECTED', sync_mode: 'unknown', estop: false,
  follower_connected: false, leader_connected: false, torque_enabled: false,
  follower_port: '', leader_port: '', poll_hz: 0, latency_ms: 0, limit_status: Array(6).fill('ok'),
  follower_ticks: [900,1800,1601,2066,2100,2400], joint_limits: Array(6).fill([0,4095]),
  urdf_joints: {}, tcp: { x_mm:0,y_mm:0,z_mm:0,roll_deg:0,pitch_deg:0,yaw_deg:0 },
  job: idle, error: '', motion_label: '', motion_progress: 0, record_frames: 0, record_fps: 0,
}
const status = {
  available:false, reason:'本机缺少训练依赖', weights:['yolo26n-seg.yaml'], devices:[],
  active:'opencv', previous:'opencv', models:[], runs:[],
}
const polygon = { color:'green', points:[[100,100],[340,100],[340,280],[100,280]] }
const sample = (name,session,split) => ({
  id:(samples.length+1).toString().padStart(32,'0'), width:640,height:480,
  name,session,split,meta:{},polygons:[],revision:0,reviewed:false,
})
const health = {
  telemetry, job:idle, yaml:{front_cam:'0',wrist_cam:'1',fps:30}, sorting_config:{}, policies:[], datasets:[],
  calibration:{zero_ticks:Array(6).fill(2048),sign:Array(6).fill(1),offset_deg:Array(6).fill(0),
    gripper_open_ticks:1195,gripper_closed_ticks:2833,jaw_max_travel_m:0.025},
}
async function mock(route) {
  const request = route.request()
  const {hostname, pathname:url} = new URL(request.url())
  const json = data => route.fulfill({json:data})
  if (hostname !== 'studio.invalid') return route.abort()
  if (url==='/' || url.startsWith('/assets/')) return route.fulfill({path:path.join(dist,url==='/'?'index.html':url)})
  if (url==='/urdf/nexarm.urdf') return route.fulfill({contentType:'text/xml',body:'<robot name="sim"><link name="base_link"/></robot>'})
  if (url==='/api/health') return json(health)
  if (url==='/api/follower/pairing') return json({mac:''})
  if (url==='/api/pick/status') return json({phase:'idle'})
  if (url==='/api/photo-pose') return json({available:false})
  if (url==='/api/jobs/status') return json(telemetry.job)
  if (url==='/api/seg/status') return json(status)
  if (url==='/api/seg/samples') return json({samples,versions})
  if (url.endsWith('/image')) return route.fulfill({body:image,contentType:'image/png'})
  if (request.method()==='POST') {
    const body = request.postDataJSON() ?? {}
    writes.push({url,body})
    if (url==='/api/seg/samples/import') {
      samples.unshift(sample(body.name,body.session,body.split))
      return json({imported:1,skipped:0})
    }
    if (url==='/api/seg/capture') {
      samples.unshift(sample('capture.png',body.session,body.split))
      return json(samples[0])
    }
    const s = samples.find(item=>url.includes(item.id))
    if (s && url.endsWith('/save')) {
      if (s.revision!==body.revision) return route.fulfill({status:409,json:{detail:'标注版本冲突'}})
      Object.assign(s,{reviewed:body.reviewed,polygons:body.polygons,revision:s.revision+1})
      return json(s)
    }
    if (s && url.endsWith('/suggest')) {
      return json({polygons:[polygon],elapsed_ms:13.7,comparison:{expected:1,found:1,missing:0,extra:0,
        wrong_color:0,mean_iou:0.93,center_error_px:2.95,center_error_mm:null}})
    }
    if (url==='/api/seg/sessions/split') {
      for (const item of samples) if (item.session===body.session) item.split=body.split
      return json({ok:true})
    }
    if (url==='/api/seg/versions') {
      const counts = Object.fromEntries(['train','val','test'].map(key=>[key,samples.filter(s=>s.reviewed&&s.split===key).length]))
      versions.unshift({...body,id:'a'.repeat(32),created:date,counts})
      return json(versions[0])
    }
    if (url==='/api/jobs/start') {
      status.runs.unshift({...body.params,id:'b'.repeat(32),created:date,status:'running',message:'测试中',
        history:[{epoch:1,loss:2.1,map:0.3,map50:0.52},{epoch:2,loss:1.8,map:0.34,map50:0.54}]})
      telemetry.job={running:true,pid:1234,kind:body.kind}
      return json(telemetry.job)
    }
    if (url==='/api/jobs/stop') {
      status.runs[0].status='stopped'
      telemetry.job=idle
      return json(idle)
    }
    if (url==='/api/seg/activate') {
      status.previous=status.active
      status.active=body.model_id
      return json({ok:true})
    }
  }
  if (url!=='/favicon.ico') errors.push('Unexpected request '+url)
  return route.abort()
}

async function run() {
  const browser = await chromium.launch({executablePath:process.env.NEXARM_CHROMIUM,args:['--enable-unsafe-swiftshader']})
  let timer, page
  try {
    const context = await browser.newContext({viewport:{width:1366,height:768}, serviceWorkers:'block'})
    await context.route('**/*',mock)
    await context.routeWebSocket('**/*', ws=>{
      if (ws.url().includes('/ws/telemetry')) timer=setInterval(()=>ws.send(JSON.stringify(telemetry)),100)
    })
    page = await context.newPage()
    page.setDefaultTimeout(6000)
    page.on('pageerror',err=>errors.push(err.message))
    const id = name => page.getByTestId(name)
    const click = name => id(name).click()
    const shot = name => page.screenshot({path:path.join(out,'jade-'+name+'.png')})
    const refresh = () => page.getByTitle('刷新样本与任务状态').click()
    const waitReady = async () => page.locator('button[title="刷新样本与任务状态"]:enabled').waitFor()
    const workspace = id('jade-workspace')
    const noOverflow = async () => {
      const regions = workspace.locator('.jade-side:visible, .dashboard:visible')
      const excess = el => Math.max(el.scrollWidth - el.clientWidth,el.scrollHeight - el.clientHeight)
      assert.equal(await workspace.evaluate(excess),0)
      for (const region of await regions.all()) assert.equal(await region.evaluate(excess),0,await region.getAttribute('class'))
    }
    await page.goto('https://studio.invalid/')
    await click('nav-training')
    assert.ok(await id('training-policy').getAttribute('aria-pressed')==='true')
    await click('training-jade')
    await waitReady()
    await noOverflow()
    await shot('empty')
    assert.ok(await id('jade-capture').isDisabled())
    await id('jade-session').fill('A')
    await id('jade-import').setInputFiles({name:'train.png',mimeType:'image/png',buffer:image})
    await id('jade-to-annotate').waitFor()
    assert.equal(writes.at(-1).body.data,image.toString('base64'))
    await click('jade-to-annotate')
    await click('jade-draw')
    const canvas = id('jade-canvas').filter({visible:true})
    const bounds = await canvas.locator('image').boundingBox()
    const point = (x,y) => [bounds.x+x*bounds.width/640,bounds.y+y*bounds.height/480]
    for (const p of polygon.points) await page.mouse.click(...point(...p))
    await click('nav-control')
    await click('nav-training')
    await waitReady()
    await click('jade-close')
    assert.equal(await canvas.locator('polygon').count(),1)
    await click('jade-cut')
    await page.mouse.click(...point(220,55))
    await page.mouse.click(...point(220,370))
    await click('jade-color-red')
    assert.equal(await canvas.locator('polygon').count(),2)
    await click('jade-remove')
    assert.equal(await canvas.locator('polygon').count(),1)
    await click('jade-undo')
    const handle = canvas.locator('[data-vertex="1"]')
    await handle.hover()
    await page.mouse.down()
    await page.mouse.move(...point(360,110))
    await page.mouse.up()
    await canvas.hover()
    await page.mouse.wheel(0,-140)
    await page.getByText('120%',{exact:true}).waitFor()
    await page.getByTitle('适应窗口').click()
    await shot('annotate')
    await noOverflow()
    await click('jade-save')
    await waitReady()
    assert.deepEqual(samples[0].polygons.map(m=>m.color),['green','red'])
    assert.ok(Math.abs(samples[0].polygons[1].points[1][0]-360)<2)
    assert.equal(samples[0].reviewed,false)
    await click('jade-review')
    await waitReady()
    assert.equal(samples[0].reviewed,true)
    await click('jade-collect')
    await click('jade-capture')
    await waitReady()
    await click('jade-to-annotate')
    assert.ok(await id('jade-review').isDisabled())
    await id('jade-empty').check()
    await click('jade-review')
    await waitReady()
    assert.ok(writes.at(-1).body.empty)
    await click('jade-train')
    assert.ok(await id('jade-freeze').isDisabled())
    for (const [name,split] of [['B','val'],['C','test']]) {
      await click('jade-collect')
      await id('jade-session').fill(name)
      await id('jade-split').selectOption(split)
      await click('jade-capture')
      await waitReady()
      await click('jade-to-annotate')
      await click('jade-suggest')
      await click('jade-review')
      await waitReady()
    }
    await click('jade-collect')
    await page.getByLabel('C 数据划分').selectOption('val')
    await waitReady()
    assert.equal(samples[0].split,'val')
    await page.getByLabel('C 数据划分').selectOption('test')
    await waitReady()
    await shot('collect')
    await click('jade-train')
    await click('jade-freeze')
    await id('jade-export').waitFor()
    assert.deepEqual(versions[0].counts,{train:2,val:1,test:1})
    assert.ok(await id('jade-start').isDisabled())
    Object.assign(status,{available:true,devices:['cpu'],reason:''})
    await refresh()
    await id('jade-device').selectOption('cpu')
    await id('jade-imgsz').fill('129')
    assert.ok(await id('jade-start').isDisabled())
    await id('jade-imgsz').fill('128')
    await id('jade-epochs').fill('5')
    await click('jade-start')
    await id('jade-stop').waitFor()
    await workspace.getByText('1.800',{exact:true}).waitFor()
    assert.equal(writes.at(-1).body.kind,'yolo_train')
    await noOverflow()
    await shot('running')
    await click('training-policy')
    assert.ok(await page.getByText('启动 GPU 训练').isDisabled())
    await click('training-jade')
    await click('jade-stop')
    await click('cancel-action')
    assert.ok(telemetry.job.running)
    await click('jade-stop')
    await click('confirm-action')
    await waitReady()
    assert.equal(telemetry.job.running,false)
    status.models=[0,0.27].map((test_map,i)=>({id:(i?'d':'c').repeat(32),version:versions[0].id,created:date,
      single_class:false,verified:true,metrics:{map:0.38,map50:0.6,test_map}}))
    await click('jade-deploy')
    await workspace.getByText('cccccccccc',{exact:true}).waitFor()
    assert.ok(await id('jade-activate').isDisabled())
    await click('jade-validate')
    await id('jade-compare-model').selectOption(status.models[1].id)
    await click('jade-compare')
    await click('jade-layer-yolo')
    await shot('verify')
    await noOverflow()
    const last = writes.slice(-2)
    assert.equal(last[0].url,last[1].url)
    assert.deepEqual(last.map(w=>w.body.model_id).sort(),[status.models[1].id,'opencv'])
    await click('jade-deploy')
    await shot('deploy')
    await click('jade-activate')
    await click('cancel-action')
    assert.equal(status.active,'opencv')
    await click('jade-activate')
    await click('confirm-action')
    await waitReady()
    assert.equal(status.active,status.models[1].id)
    await click('jade-rollback')
    await click('confirm-action')
    await waitReady()
    assert.equal(status.active,'opencv')
    assert.deepEqual(errors,[])
    console.log('PASS jade UI: offline import, resume drawing, edit, split, undo, save, review, sessions, freeze, job interlocks, comparison, activation and rollback')
  } catch(err) {
    console.error(errors, await page?.locator('body').innerText())
    throw err
  } finally {
    clearInterval(timer)
    await browser.close()
  }
}
run().catch(err=>{console.error(err);process.exitCode=1})
