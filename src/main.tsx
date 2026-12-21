import { StrictMode, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource-variable/inter/index.css'
import '@fontsource-variable/jetbrains-mono/index.css'
import 'katex/dist/katex.min.css'
import './style.css'
import { useSimulation } from './simulation'
import { useSoundtrack } from './useSoundtrack'
import { Config, Header, Modal, PhaseBar } from './Controls'
import { Inspector } from './Inspector'
import { Dashboard } from './Dashboard'
import { Diagram } from './Diagram'

function App() {
  const sim = useSimulation()
  const sound = useSoundtrack(sim)
  const [light, setLight] = useState(false)
  const [left, setLeft] = useState(window.innerWidth >= 1060)
  const [right, setRight] = useState(window.innerWidth >= 760)
  const [collapsed, setCollapsed] = useState(false)
  const [full, setFull] = useState(false)
  const [modal, setModal] = useState<'help' | 'check' | null>(null)
  const toggleFull = () => {
    setFull((v) => !v)
  }
  const showRight = () => {
    setRight(true)
    if (full) setFull(false)
  }
  function showModal(kind: 'help' | 'check') {
    sim.dispatch({ type: 'pause' })
    setModal(kind)
  }
  useEffect(() => {
    function adapt() {
      if (window.innerWidth < 1060) setLeft(false)
      if (window.innerWidth < 760) setRight(false)
    }
    window.addEventListener('resize', adapt)
    return () => window.removeEventListener('resize', adapt)
  }, [])
  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if (
        modal ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        (e.target as HTMLElement)?.matches('input,select,textarea')
      )
        return
      const { dispatch } = sim
      switch (e.key.toLowerCase()) {
        case ' ':
          e.preventDefault()
          dispatch({ type: sim.run ? 'pause' : 'play' })
          break
        case 'arrowright':
          e.preventDefault()
          dispatch({ type: 'next' })
          break
        case 'arrowleft':
          e.preventDefault()
          dispatch({ type: 'prev' })
          break
        case 'r':
          dispatch({ type: 'reset' })
          break
        case 'f':
          toggleFull()
          break
        case 'm':
          if (!e.repeat) sound.toggle()
          break
        case 'escape':
          if (full) setFull(false)
          else {
            if (window.innerWidth < 1060) setLeft(false)
            if (window.innerWidth < 760) setRight(false)
          }
      }
    }
    window.addEventListener('keydown', shortcut)
    return () => window.removeEventListener('keydown', shortcut)
  })
  const configOpen = left && !full,
    inspectorOpen = right && !full
  return (
    <div
      className={
        'app ' +
        (light ? 'light ' : '') +
        (full ? 'full ' : '') +
        (configOpen ? 'has-config ' : '') +
        (inspectorOpen ? 'has-inspector ' : '') +
        (collapsed ? 'mini' : '')
      }
    >
      <Header
        sim={sim}
        sound={sound}
        light={light}
        toggleTheme={() => setLight((v) => !v)}
        openHelp={() => showModal('help')}
      />
      {configOpen && (
        <>
          <button
            className="scrim config-scrim"
            aria-label="Close configuration"
            onClick={() => setLeft(false)}
          />
          <Config sim={sim} close={() => setLeft(false)} check={() => showModal('check')} />
        </>
      )}
      <main>
        <PhaseBar
          sim={sim}
          showConfig={configOpen || full ? undefined : () => setLeft(true)}
          showInspector={inspectorOpen || full ? undefined : showRight}
        />
        <Diagram sim={sim} full={full} toggleFull={toggleFull} onInspect={showRight} />
        {sim.state.error && <div role="alert">{sim.state.error}</div>}
      </main>
      {inspectorOpen && (
        <>
          <button
            className="scrim right-scrim"
            aria-label="Close inspector"
            onClick={() => setRight(false)}
          />
          <Inspector sim={sim} close={() => setRight(false)} />
        </>
      )}
      {!full && <Dashboard sim={sim} collapsed={collapsed} toggle={() => setCollapsed((v) => !v)} />}
      {modal && <Modal sim={sim} kind={modal} close={() => setModal(null)} />}
    </div>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
