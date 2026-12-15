import { defineConfig } from '@playwright/test'

const baseURL = 'http://127.0.0.1:4193'

export default defineConfig({
  testDir: './src/e2e',
  outputDir: './node_modules/.cache/playwright-results',
  use: { baseURL },
  webServer: {
    command: 'pnpm exec vite preview --host 127.0.0.1 --port 4193 --strictPort',
    url: baseURL,
  },
})
