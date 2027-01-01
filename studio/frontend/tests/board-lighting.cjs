// NEXARM_TEST_BOARD_LIGHTING_UI=1 node tests/color-sort-browser.cjs [dist] [screenshot-folder]
// Reuse the offline gateway and WebSocket from color-sort-browser.cjs. Repeat
// board inspection after a valid preview to verify that stale approvals expire.
const assert = require('node:assert/strict')

module.exports = async ({page, id, click, shot, health, state, surveys, r1, r2, board, quality, writes}) => {
  const [raw, corrected] = await page.evaluate(() => ['#ababab', '#606060'].map(color => {
    const c = document.createElement('canvas')
    c.width = 640
    c.height = 480
    const brush = c.getContext('2d')
    brush.fillStyle = color
    brush.fillRect(0, 0, 640, 480)
    brush.fillStyle = '#323232'
    brush.fillRect(116, 110, 8, 16)
    return c.toDataURL()
  }))
  const issue = '全景取料 · 底板空白区不均匀或被遮挡'
  const missing = '缺少独立复核码 [7]'
  const region = (x, ok) => ({
    quad_uv: [[x,110], [x+16,110], [x+16,126], [x,126]], ok, reason: ok ? '' : '不均匀',
  })
  const reading = {
    ...quality, ok:false, reason:issue, reference_source:'unavailable', gain_bgr:[1,1,1],
    gray_valid_count:2, gray_total_count:19, // Only three of the regions are drawn.
    gray_regions:[region(108,false), region(312,true), region(420,true)],
  }
  let failGeometry, wrongSource = false
  await page.route('https://studio.invalid/api/color-sort/lighting/check', route => {
    const body = route.request().postDataJSON()
    writes.push({action:'lighting/check', body})
    return route.fulfill({json:{simulated:body.simulate, raw_image:raw, image:corrected, quality:reading,
      lighting_ok:false, lighting_warnings:[issue]}})
  })
  await page.route('https://studio.invalid/api/color-sort/board/check', route => {
    const body = route.request().postDataJSON()
    writes.push({action:'board/check', body})
    const response = {simulated:wrongSource || body.simulate, raw_image:raw, geometry_ok:!failGeometry}
    return route.fulfill({json:failGeometry
      ? {...response, image:raw, geometry_error:missing}
      : {...response, image:corrected, board:{...board, preview:{origin:[176,48],scale:.8}},
         lighting_ok:false, lighting_warnings:[issue], quality:{front_pick:reading}}})
  })

  for (const station of [r1, r2]) for (const guide of [true, false]) {
    const label = station === r1 ? 'R1' : 'R2'
    const test = label + (guide ? '-guide' : '-table')
    const before = writes.length
    surveys.clear()
    Object.assign(health, {scene_type:'open_table', sort_table:null, scene_preview:station.table})
    Object.assign(state, {scene_type:'open_table', config:null, calibration_id:'', collision_only_mode:false})
    await page.goto('https://studio.invalid/')
    await id('nav-sorting').click()
    await id('sort-guide-open').click()
    assert.ok((await id('guide-sheet').innerText()).includes(label))
    failGeometry = false
    if (guide) {
      await id('guide-snapshots').click()
      await id('guide-checked').check()
      await id('guide-next').click()
      await id('guide-next').click()
    } else {
      await click('调整底板、标记与夹爪参数')
      await click('照明校色')
      // The template omits board_neutral as a previously saved R1/R2 survey would.
      assert.ok(await id('auto-neutral').isChecked())
      await id('auto-neutral').uncheck()
      await page.getByLabel('照明工位').selectOption('front_place')
      assert.ok(await id('auto-neutral').isChecked())
      await page.getByLabel('照明工位').selectOption('front_pick')
      assert.ok(!await id('auto-neutral').isChecked())
      await id('auto-neutral').check()
      await click('实拍核对')
      await id('table-check').click()
      await id('gray-region-alert').waitFor()
      assert.ok(await id('table-save').isDisabled(), test)
      await click('底板与区域')
      await id('table-check').click()
    }
    const confirm = guide ? id('guide-confirm') : page.getByLabel(/已实测底板/)
    const save = id(guide ? 'guide-next' : 'table-save')
    const retry = () => guide ? click('重新拍摄') : id('table-check').click()
    const frame = id(guide ? 'sort-guide' : 'table-calibration').locator('svg image[width="640"]')
    const toggle = id('calibration-toggle-raw')
    const bad = id('gray-region-alert')
    await id('calibration-lighting-warning').filter({hasText:issue}).waitFor()
    await id('neutral-counts').filter({hasText:'全景取料 · 有效采样 2 / 19'}).waitFor()
    await bad.waitFor()
    assert.equal(await frame.getAttribute('href'), raw, test)
    assert.equal(await id('gray-projection').count(), 2, test)
    assert.equal(await bad.getAttribute('points'), '108,110 124,110 124,126 108,126', test)
    const [red, green, blue] = await bad.evaluate(el => getComputedStyle(el).stroke.match(/\d+/g).map(Number))
    assert.ok(red > green && red > blue, test)
    await shot(test + '-lighting')
    await toggle.click()
    assert.equal(await frame.getAttribute('href'), corrected, test)
    assert.equal(await bad.count(), 0, test)
    assert.equal(await id('camera-drop').count(), 3, test)
    await confirm.check()
    assert.ok(await save.isEnabled(), test)

    // A failed recheck must invalidate the previous approval and remove its overlays.
    failGeometry = true
    await retry()
    await id('calibration-geometry-error').filter({hasText:missing}).waitFor()
    assert.equal(await frame.getAttribute('href'), raw, test)
    assert.equal(await id('camera-drop').count(), 0, test)
    assert.equal(await bad.count(), 0, test)
    assert.ok(!await confirm.isChecked() && await save.isDisabled(), test)
    if (await confirm.isEnabled()) {
      await confirm.check()
      assert.ok(await save.isDisabled(), test)
    }
    await shot(test + '-geometry')

    // A simulated frame returned to a live-image request cannot approve geometry.
    failGeometry = false
    wrongSource = true
    await retry()
    await page.getByText(guide ? /未取得实拍底板/ : /图像来源与所选模式不符/).waitFor()
    assert.ok(await save.isDisabled(), test)
    wrongSource = false
    await retry()
    await bad.waitFor()
    assert.equal(await id('calibration-geometry-error').count(), 0, test)
    assert.ok(!await confirm.isChecked() && await save.isDisabled(), test)
    await confirm.check()
    await save.click()
    await id('confirm-action').click()
    await id('contest').waitFor()
    const calls = writes.slice(before)
    assert.deepEqual(calls.map(c => c.action), [
      ...(guide ? ['snapshot','snapshot'] : ['lighting/check']), ...Array(4).fill('board/check'), 'calibrate',
    ], test)
    assert.ok(calls.filter(c => c.action === 'board/check').every(c => c.body.simulate === false), test)
    const table = calls.at(-1).body.config.table
    assert.equal(table.board_model, station.table.board_model, test)
    assert.equal(table.surveyed, true, test)
    assert.notEqual(table.profiles.front_pick.board_neutral, false, test)
  }
}
