import { expect, test, type Locator } from '@playwright/test'

import type { CameraListResponse, ClipListResponse } from '../api/generated/types'

const cameras: CameraListResponse = ['front_door', 'garage'].map((name) => ({
  name,
  enabled: true,
  healthy: true,
  last_heartbeat: null,
  source_backend: 'rtsp',
  source_config: {},
}))

function bounds(locator: Locator) {
  return locator.evaluate((element) => {
    const { left, right, top, bottom } = element.getBoundingClientRect()
    return { left, right, top, bottom }
  })
}

test.beforeEach(async ({ page, baseURL }) => {
  // Keep the production bundle local and isolate all API calls, including media requests.
  await page.route('**/*', (route) => {
    const url = new URL(route.request().url())
    if (url.origin !== baseURL || url.pathname.startsWith('/api/')) {
      return route.abort()
    }
    return route.continue()
  })
  await page.route('/api/v1/health', (route) => route.fulfill({
    json: {
      status: 'healthy', pipeline: 'running', postgres: 'connected',
      cameras_online: cameras.length, bootstrap_mode: false,
    },
  }))
  await page.route('/api/v1/setup/status', (route) => route.fulfill({
    json: { state: 'complete', has_cameras: true, pipeline_running: true, auth_configured: false },
  }))
  await page.route('/api/v1/cameras', (route) => route.fulfill({ json: cameras }))
  for (const { name } of cameras) {
    await page.route(`/api/v1/talk/cameras/${name}`, (route) => route.fulfill({
      json: {
        camera_name: name, enabled: true, policy_enabled: true, capability: 'supported', state: 'idle',
      },
    }))
    const preview = `/api/v1/preview/cameras/${name}`
    let started = false
    await page.route(preview, (route) => {
      if (route.request().method() === 'POST') {
        started = true
        return route.fulfill({
          json: {
            camera_name: name, state: 'starting', transport: 'webrtc',
            signaling_url: `${preview}/sessions`, idle_timeout_s: 30,
          },
        })
      }
      return route.fulfill({
        json: { camera_name: name, state: started ? 'starting' : 'idle', enabled: true, viewer_count: 0 },
      })
    })
  }
})

test('Live works while external stylesheets are unreachable', async ({ page, baseURL }) => {
  // Given: The local console is reachable but external stylesheet requests stall.
  let release!: () => void
  const stalled = new Promise<void>((resolve) => { release = resolve })
  await page.route((url) => url.origin !== baseURL, async (route) => {
    if (route.request().resourceType() === 'stylesheet') {
      await stalled
    }
    await route.abort()
  })

  try {
    // When: The operator opens Live without waiting for network idle.
    await page.goto('/live?camera=garage', { waitUntil: 'commit' })

    // Then: Camera controls work before any external request completes.
    await expect(page.getByRole('button', { name: 'Start live view' })).toBeEnabled()
  } finally {
    release()
  }
})

for (const width of [981, 1024]) {
  test(`focused video and fullscreen control fit at ${width}px`, async ({ page }) => {
    // Given: Two cameras share the desktop layout near the two-column breakpoint.
    await page.setViewportSize({ width, height: 900 })
    await page.goto('/live')
    const front = page.getByRole('article').filter({ hasText: 'front_door' })

    // When: The first camera enters live view.
    await front.getByRole('button', { name: /start live view/i }).click()

    // Then: The whole video fits inside the card and fullscreen is fully reachable.
    const video = front.locator('video')
    await expect(video).toBeVisible()
    const frame = await bounds(video)
    const card = await bounds(front)
    expect(frame.left).toBeGreaterThanOrEqual(card.left)
    expect(frame.right).toBeLessThanOrEqual(card.right)
    await expect(front.getByRole('button', { name: /enter fullscreen/i })).toBeInViewport({ ratio: 1 })
  })
}

test('a single camera leaves room for fullscreen on a laptop', async ({ page }) => {
  // Given: A landscape screen with a link to one camera.
  await page.setViewportSize({ width: 1366, height: 768 })
  await page.goto('/live?camera=garage')

  // When: The operator starts the selected preview.
  await page.getByRole('button', { name: /start live view/i }).click()

  // Then: The full frame and fullscreen control fit without scrolling.
  const video = page.locator('video')
  await expect(video).toBeVisible()
  const frame = await bounds(video)
  expect(frame.top).toBeGreaterThanOrEqual(0)
  expect(frame.bottom).toBeLessThanOrEqual(768)
  await expect(page.getByRole('button', { name: /enter fullscreen/i })).toBeInViewport({ ratio: 1 })
})

test('expanded event details fit just above the phone breakpoint', async ({ page }) => {
  // Given: A populated event at the narrowest width with top navigation.
  await page.setViewportSize({ width: 621, height: 800 })
  const events: ClipListResponse = {
    clips: [{
      id: 'event-1', camera: 'front_door', status: 'completed', created_at: '2026-12-15T16:00:00Z',
      activity_type: 'person', risk_level: 'high', alerted: true, detected_objects: ['person'],
      summary: 'A person approached the front door and rang the bell.',
    }],
    limit: 25, next_cursor: null, has_more: false,
  }
  await page.route((url) => url.pathname === '/api/v1/clips', (route) => route.fulfill({ json: events }))
  await page.goto('/events')

  // When: The operator expands the event metadata.
  const event = page.getByRole('article')
  await event.getByRole('button', { name: /^details$/i }).click()
  await expect(event.getByRole('region', { name: 'Event details' })).toBeVisible()

  // Then: Both the event card and the page fit without horizontal scrolling.
  for (const element of [event, page.locator('html')]) {
    await expect(element).toHaveJSProperty('scrollWidth', await element.evaluate((el) => el.clientWidth))
  }
})

test('phone users can see all event filters without scrolling sideways', async ({ page }) => {
  // Given: A narrow phone with no matching events.
  await page.setViewportSize({ width: 320, height: 568 })
  await page.route((url) => url.pathname === '/api/v1/clips', (route) => route.fulfill({
    json: { clips: [], limit: 25, next_cursor: null, has_more: false },
  }))

  // When: The operator opens Events.
  await page.goto('/events')

  // Then: Even the last two filters are visible without a horizontal swipe.
  await expect(page.getByRole('button', { name: 'High risk' })).toBeInViewport({ ratio: 1 })
  await expect(page.getByRole('button', { name: 'More filters' })).toBeInViewport({ ratio: 1 })
})

test('start live view is reachable above the mobile navigation without scrolling', async ({ page }) => {
  // Given: A phone with two configured cameras and push-to-talk support.
  await page.setViewportSize({ width: 390, height: 844 })

  // When: The operator opens Live.
  await page.goto('/live')
  const start = page.getByRole('button', { name: /start live view/i })
  await expect(start).toBeEnabled()

  // Then: The entire button is visible above the fixed navigation.
  const nav = page.getByRole('navigation', { name: 'Mobile primary' })
  await expect(start).toBeInViewport({ ratio: 1 })
  expect((await bounds(start)).bottom).toBeLessThanOrEqual((await bounds(nav)).top)
})

test('mobile navigation labels fit at 200% text size', async ({ page }) => {
  // Given: The smallest supported phone with text enlarged to 200%.
  await page.setViewportSize({ width: 320, height: 568 })
  await page.goto('/live')
  await page.addStyleTag({ content: 'html { font-size: 32px }' })

  // When: The fixed mobile navigation renders.
  const nav = page.getByRole('navigation', { name: 'Mobile primary' })
  await expect(nav).toBeVisible()
  await page.evaluate(() => document.fonts.ready)

  // Then: Every label fits inside its tab and the entire bar fits on screen.
  for (const name of ['Live', 'Events', 'Settings']) {
    const tab = nav.getByRole('link', { name })
    await expect(tab).toBeInViewport({ ratio: 1 })
    expect(await tab.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true)
  }
})

test('filtering cameras fits at 320px without starting a stream', async ({ page }) => {
  // Given: A narrow phone with two cameras and no active streams.
  await page.setViewportSize({ width: 320, height: 568 })
  const starts: string[] = []
  page.on('request', (request) => {
    const path = new URL(request.url()).pathname
    if (request.method() === 'POST' && path.startsWith('/api/v1/preview/')) {
      starts.push(path)
    }
  })
  await page.goto('/live')

  // When: The operator chooses the second camera.
  await page.getByRole('combobox', { name: 'Filter cameras' }).selectOption('garage')

  // Then: The selected camera fits and waits for an explicit start.
  const card = page.getByRole('article')
  await expect(card.getByRole('heading', { name: 'garage' })).toBeVisible()
  const start = card.getByRole('button', { name: /start live view/i })
  await expect(start).toBeEnabled()
  const nav = page.getByRole('navigation', { name: 'Mobile primary' })
  expect((await bounds(start)).bottom).toBeLessThanOrEqual((await bounds(nav)).top)
  await expect(page.locator('html')).toHaveJSProperty('scrollWidth', 320)
  expect(starts).toEqual([])
})

test('Back keeps the preview selected through mobile history', async ({ page }) => {
  // Given: The phone returns to Garage through history and starts its preview.
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/live')
  const filter = page.getByRole('combobox', { name: 'Filter cameras' })
  await filter.selectOption('garage')
  await filter.selectOption('front_door')
  await expect(page).toHaveURL(/camera=front_door$/)
  await page.goBack()
  await expect(filter).toHaveValue('garage')
  await page.getByRole('button', { name: /start live view/i }).click()
  await expect(page.locator('video')).toBeVisible()

  // When: The user navigates back to All cameras.
  await page.goBack()

  // Then: The selected camera still owns the only video in the grid.
  await expect(page.getByRole('article')).toHaveCount(2)
  const garage = page.getByRole('article').filter({ hasText: 'garage' })
  await expect(garage.locator('video')).toBeVisible()
  await expect(page.locator('video')).toHaveCount(1)
})

test('filtering away and back cannot re-enable Stop for a detached WebRTC viewer', async ({ page }) => {
  // Given: Another viewer keeps Garage ready after this viewer stops locally.
  await page.route('/api/v1/preview/cameras/garage', (route) => {
    if (route.request().method() !== 'GET') {
      return route.fallback()
    }
    return route.fulfill({
      json: { camera_name: 'garage', state: 'ready', enabled: true, viewer_count: 1 },
    })
  })
  await page.goto('/live?camera=garage')
  await page.getByRole('button', { name: 'Show live view' }).click()
  await expect(page.locator('video')).toBeVisible()
  const stop = page.getByRole('button', { name: 'Stop live view' })
  await stop.click()
  await expect(stop).toBeDisabled()

  // When: The user filters away and back, remounting the preview controls.
  const filter = page.getByRole('combobox', { name: 'Filter cameras' })
  await filter.selectOption('front_door')
  await expect(page.getByRole('heading', { name: 'front_door' })).toBeVisible()
  await filter.selectOption('garage')

  // Then: The other viewer is still reported and no camera-wide stop is offered.
  await expect(page.getByText('1 viewer')).toBeVisible()
  await expect(page.locator('video')).toHaveCount(0)
  await expect(stop).toBeDisabled()
})

test('preview actions fit their labels with enlarged text on a small phone', async ({ page }) => {
  // Given: A narrow phone with the default text size increased to 150%.
  await page.setViewportSize({ width: 320, height: 568 })
  await page.goto('/live')
  await page.addStyleTag({ content: 'html { font-size: 24px }' })

  // When: A preview exposes the playback and talk controls.
  await page.getByRole('button', { name: 'Start live view' }).click()
  await expect(page.getByRole('button', { name: 'Reconnect' })).toBeVisible()
  await page.evaluate(() => document.fonts.ready)

  // Then: Labels fit within their own buttons, even when the controls wrap.
  for (const name of ['Reconnect', 'Stop live view', 'Hold to talk', 'Refresh talk status']) {
    const button = page.getByRole('button', { name })
    expect(await button.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true)
  }
})
