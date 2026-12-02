import type { PropsWithChildren } from 'react'
import { useEffect } from 'react'
import { ThemeContext, type ThemeContextValue } from './theme-context'

const THEME_STORAGE_KEY = 'homesec.ui.theme'

// Retain the context contract for existing consumers, but never select light mode.
const DARK_THEME: ThemeContextValue = {
  theme: 'dark',
  setTheme: () => {},
  toggleTheme: () => {},
}

export function ThemeProvider({ children }: PropsWithChildren) {
  useEffect(() => {
    document.documentElement.dataset.theme = 'dark'
    document.documentElement.style.colorScheme = 'dark'
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, 'dark')
    } catch {
      // Storage can be unavailable in private browsing; the UI stays dark.
    }
  }, [])

  return <ThemeContext.Provider value={DARK_THEME}>{children}</ThemeContext.Provider>
}
