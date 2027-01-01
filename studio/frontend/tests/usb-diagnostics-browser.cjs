// node tests/usb-diagnostics-browser.cjs with Playwright available. All assets and USB data stay in memory.
const assert = require('node:assert/strict')
const path = require('node:path')
const { chromium } = require('playwright')

async function run() {
  const { build, normalizePath } = await import('vite')
  const { default: vue } = await import('@vitejs/plugin-vue')
  const root = path.resolve(__dirname, '..')
  const input = normalizePath(path.join(root, 'src/main.ts'))
  const { output } = await build({
    root, configFile: false, publicDir: false, logLevel: 'error',
    plugins: [vue(), {
      name: 'usb-diagnostics-only',
      load(id) {
        if (id === input) return `
          import { createApp } from 'vue'
          import './style.css'
          import UsbDiagnostics from './components/UsbDiagnostics.vue'
          createApp(UsbDiagnostics, {
            yaml: { front_cam: '1', wrist_cam: '2' }, locked: false,
            confirmControl: async message => { window.confirmation = message; return false },
          }).mount('#app')
        `
      },
    }],
    build: { write: false, rollupOptions: { input } },
  })
  const script = output.find(f => f.type === 'chunk' && f.isEntry).code
  const css = output.find(f => f.fileName.endsWith('.css')).source
  const arm = { state: 'offline', port: '', disconnects: 0, age_ms: null }
  const front = {
    profile: '快速示教', state: 'online', device: 1, index: 1, identity: '2BDF:029A · 3d724877',
    binding_mode: 'manual', configured_model: '2BDF:029A', model_match: true,
    requested: '640x480@15 MJPG', width: 640, height: 480, format: 'MJPG', driver_fps: 15,
    age_ms: 51, fps: 14.8, interruptions: 1, reconnects: 1, last_error: '上次取帧超时',
    timings_ms: { enumerate: 312, open: 122, negotiate: 0, warmup: 263, total: 817 },
  }
  const wrist = {
    ...front, device: 2, index: 2, configured_model: '32E6:9005', identity: '1234:5678 · 66494358',
    model_match: false, requested: '320x240@10 native', format: '', driver_fps: null,
  }
  const snapshot = { cameras: { front, wrist }, serial: { leader: arm, follower: arm } }
  const browser = await chromium.launch({ executablePath: process.env.NEXARM_CHROMIUM || undefined })
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 } })
    page.setDefaultTimeout(4000)
    const errors = []
    page.on('pageerror', e => errors.push(e.message))
    await page.route('**/*', route => {
      const url = route.request().url()
      if (url === 'http://studio.test/') return route.fulfill({
        contentType: 'text/html',
        body: '<div id="app" class="station"></div><link rel="stylesheet" href="/app.css"><script type="module" src="/app.js"></script>',
      })
      if (url === 'http://studio.test/app.js') return route.fulfill({ contentType: 'text/javascript', body: script })
      if (url === 'http://studio.test/app.css') return route.fulfill({ contentType: 'text/css', body: css })
      if (url === 'http://studio.test/api/usb/diagnostics' && route.request().method() === 'GET') {
        return route.fulfill({ json: snapshot })
      }
      errors.push(url)
      return route.abort()
    })
    await page.goto('http://studio.test/')
    const frontCard = page.getByTestId('usb-front')
    const wristCard = page.getByTestId('usb-wrist')
    const panel = page.getByTestId('usb-diagnostics')
    const rebind = page.getByTestId('usb-rebind')
    assert.match(await frontCard.textContent(), /手动按编号.*已跳过型号筛选.*2BDF:029A.*型号一致/)
    assert.match(await frontCard.textContent(), /驱动帧率.*15.0 FPS.*14.8 FPS.*817 ms.*312 ms.*122 ms.*0 ms.*263 ms/)
    assert.match(await wristCard.textContent(), /32E6:9005.*不匹配.*320x240@10 驱动默认.*640 × 480.*驱动未报告格式/)
    assert.doesNotMatch(await wristCard.textContent(), /驱动帧率/)
    assert.equal(await panel.evaluate(el => el.scrollWidth <= el.clientWidth), true)
    await page.setViewportSize({ width: 375, height: 540 })
    assert.equal(await panel.evaluate(el => el.scrollWidth <= el.clientWidth && el.scrollHeight > el.clientHeight), true)
    Object.assign(front, { binding_mode: 'model', identity: '', expected_model: '2BDF:029A', model_match: null })
    Object.assign(wrist, { binding_mode: 'index', configured_model: '', model_match: null, timings_ms: {} })
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')))
    await frontCard.getByText('按 USB 型号自动匹配').waitFor()
    assert.match(await frontCard.textContent(), /尚未核实.*2BDF:029A.*待核对/)
    assert.match(await wristCard.textContent(), /按保存编号.*未配置/)
    assert.doesNotMatch(await panel.textContent(), /不匹配|型号一致|已跳过型号筛选/)
    assert.doesNotMatch(await wristCard.textContent(), /上次启动/)
    assert.equal(await rebind.textContent(), '重新查找双摄')
    await rebind.click()
    assert.match(await page.evaluate(() => window.confirmation), /没有型号记录的摄像头将按保存编号查找/)
    assert.deepEqual(errors, [])
    console.log('PASS USB diagnostic model matching, format reporting, startup timing and narrow layout')
  } finally {
    await browser.close()
  }
}

run().catch(error => { console.error(error); process.exitCode = 1 })
