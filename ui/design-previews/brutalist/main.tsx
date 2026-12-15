import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { Brutalist } from './Brutalist'

const root = document.getElementById('root')
if (!root) throw new Error('Missing preview root')

createRoot(root).render(
  <StrictMode>
    <Brutalist />
  </StrictMode>,
)
