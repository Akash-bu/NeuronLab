import { test, expect } from '@playwright/test'
test('responsive layout', async ({ page }, info) => {
  page.on('pageerror', (err) => {
    throw err
  })
  page.on('console', (msg) => {
    if (['warning', 'error'].includes(msg.type())) console.log(msg.text())
  })
  await page.goto('/')
  await expect(page.getByText('Weighted sum', { exact: true })).toBeVisible()
  await page.evaluate(() => document.fonts.ready)
  for (const [width, height] of [
    [1440, 900],
    [1280, 800],
    [390, 844],
    [1024, 768],
    [768, 1024],
    [1100, 680],
    [1920, 1080],
  ]) {
    await page.setViewportSize({ width, height })
    await page.reload()
    await page.locator('.network').waitFor()
    await page.waitForTimeout(500)
    await page.screenshot({ path: info.outputPath(width + '.png') })
    const overflow = await page
      .locator('.app-header,.phase-bar,.visual,.panel-scroll,.dashboard-bar')
      .evaluateAll((nodes) => nodes.filter((n) => n.scrollWidth > n.clientWidth + 1).map((n) => n.className))
    expect.soft(overflow).toEqual([])
  }
})
