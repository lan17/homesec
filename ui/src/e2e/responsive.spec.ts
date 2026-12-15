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

test('returning to the mobile grid with Back keeps the selected preview', async ({ page }) => {
  // Given: A phone has explicitly started the second camera from the filtered view.
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/live')
  await page.getByRole('combobox', { name: 'Filter cameras' }).selectOption('garage')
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
