// @vitest-environment happy-dom

import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

import { ThemeProvider } from './ThemeProvider'
import { useTheme } from './theme-context'

function ThemeConsumer() {
  const { theme, setTheme, toggleTheme } = useTheme()
  return (
    <>
      <output aria-label="Current theme">{theme}</output>
      <button onClick={() => setTheme('light')}>Request light</button>
      <button onClick={toggleTheme}>Toggle</button>
    </>
  )
}

describe('dark-only application theme', () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    window.localStorage.clear()
    delete document.documentElement.dataset.theme
    document.documentElement.style.colorScheme = ''
  })

  it('ignores a previously saved light preference on startup', () => {
    // Given: An existing user previously selected the light theme
    window.localStorage.setItem('homesec.ui.theme', 'light')

    // When: The actual application theme provider starts
    render(<ThemeProvider><ThemeConsumer /></ThemeProvider>)

    // Then: The UI and persisted preference are dark from this startup onward
    expect(screen.getByLabelText('Current theme').textContent).toBe('dark')
    expect(document.documentElement.dataset.theme).toBe('dark')
    expect(document.documentElement.style.colorScheme).toBe('dark')
    expect(window.localStorage.getItem('homesec.ui.theme')).toBe('dark')
  })

  it('stays dark if a legacy context consumer requests a theme change', () => {
    // Given: A component still uses the existing theme context contract
    render(<ThemeProvider><ThemeConsumer /></ThemeProvider>)

    // When: It requests light mode or toggles the theme
    fireEvent.click(screen.getByRole('button', { name: 'Request light' }))
    fireEvent.click(screen.getByRole('button', { name: 'Toggle' }))

    // Then: Neither action can re-enable light mode
    expect(screen.getByLabelText('Current theme').textContent).toBe('dark')
    expect(document.documentElement.dataset.theme).toBe('dark')
  })

  it('renders dark mode even when browser storage is unavailable', () => {
    // Given: The browser refuses storage writes
    vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
      throw new Error('Storage unavailable')
    })

    // When: The application starts
    render(<ThemeProvider><ThemeConsumer /></ThemeProvider>)

    // Then: The theme remains available without depending on storage
    expect(screen.getByLabelText('Current theme').textContent).toBe('dark')
    expect(document.documentElement.dataset.theme).toBe('dark')
  })
})
