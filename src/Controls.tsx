import { useEffect, useRef, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  BookOpen,
  Braces,
  ChartNoAxesCombined,
  Check,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Database,
  Eye,
  Gauge,
  Grid2X2,
  Minus,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightOpen,
  Pause,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Shuffle,
  Sigma,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
  Sun,
  Target,
  Volume2,
  VolumeX,
  X,
  Zap,
  StepForward,
  CheckCircle2,
} from 'lucide-react'
import { checkGradients, initialize, samples } from './engine'
import type { Activation, Dataset, Loss } from './engine'
import { inputNames, paramName } from './format'
import { phases } from './simulation'
import type { Sim, Mode } from './simulation'
import type { useSoundtrack } from './useSoundtrack'

export function IconButton({
  label,
  children,
  onClick,
  disabled = false,
  active = false,
  className = '',
}: {
  label: string
  children: ReactNode
  onClick: () => void
  disabled?: boolean
  active?: boolean
  className?: string
}) {
  return (
    <button
      className={'icon-button ' + className + (active ? ' active' : '')}
      aria-label={label}
      title={label}
      onClick={onClick}
      disabled={disabled}
    >
      {children}
    </button>
  )
}

export function Numeric({
  label,
  value,
  min,
  max,
  step = 0.01,
  digits,
  onValue,
  disabled = false,
}: {
  label: string
  value: number
  min: number
  max: number
  step?: number
  digits?: number
  onValue: (v: number) => void
  disabled?: boolean
}) {
  const [draft, setDraft] = useState<string | null>(null)
  function commit() {
    if (draft != null && draft.trim() && Number.isFinite(Number(draft))) {
      const v = Math.max(min, Math.min(max, Number(draft)))
      onValue(step === 1 ? Math.round(v) : v)
    }
    setDraft(null)
  }
  return (
    <input
      className="number"
      aria-label={label}
      type="number"
      min={min}
      max={max}
      disabled={disabled}
      step={step}
      value={draft ?? (digits == null ? value : value.toFixed(digits))}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === 'Enter') e.currentTarget.blur()
        if (e.key === 'Escape') setDraft(null)
      }}
    />
  )
}
function Range({
  label,
  value,
  onValue,
  min,
  max,
  step,
  disabled = false,
}: {
  label: string
  value: number
  onValue: (v: number) => void
  min: number
  max: number
  step: number
  disabled?: boolean
}) {
  return (
    <input
      type="range"
      aria-label={label}
      value={value}
      min={min}
      max={max}
      step={step}
      style={{ '--fill': ((value - min) / (max - min)) * 100 + '%' } as CSSProperties}
      disabled={disabled}
      onChange={(e) => onValue(+e.target.value)}
    />
  )
}

function Select<T extends string>({
  label,
  value,
  options,
  onValue,
  icon,
}: {
  label: string
  value: T
  options: readonly T[]
  onValue: (v: T) => void
  icon?: ReactNode
}) {
  return (
    <label className={'select-wrap ' + (icon ? 'has-icon' : '')}>
      {icon}
      <select aria-label={label} value={value} onChange={(e) => onValue(e.target.value as T)}>
        {options.map((opt) => (
          <option key={opt}>{opt}</option>
        ))}
      </select>
      <ChevronDown size={14} />
    </label>
  )
}
function Counter({
  label,
  n,
  onValue,
  min = 1,
  max = 8,
}: {
  label: string
  n: number
  onValue: (v: number) => void
  min?: number
  max?: number
}) {
  return (
    <div className="counter">
      <IconButton label={'Decrease ' + label} disabled={n <= min} onClick={() => onValue(n - 1)}>
        <Minus />
      </IconButton>
      <output aria-label={label}>{n}</output>
      <IconButton label={'Increase ' + label} disabled={n >= max} onClick={() => onValue(n + 1)}>
        <Plus />
      </IconButton>
    </div>
  )
}
type Menu = 'mode' | 'train' | 'sound' | null
export function Header({
  sim,
  sound,
  light,
  toggleTheme,
  openHelp,
}: {
  sim: Sim
  sound: ReturnType<typeof useSoundtrack>
  light: boolean
  toggleTheme: () => void
  openHelp: () => void
}) {
  const { run, dispatch, epochs, setEpochs, mode, setMode } = sim
  const [menu, setMenu] = useState<Menu>(null)
  useEffect(() => {
    if (sound.failed) setMenu('sound')
  }, [sound.failed])
  useEffect(() => {
    function outside(e: Event) {
      if (!(e.target as HTMLElement).closest('.app-header .popup-holder')) setMenu(null)
    }
    function key(e: KeyboardEvent) {
      if (e.key === 'Escape') setMenu(null)
    }
    window.addEventListener('pointerdown', outside)
    window.addEventListener('keydown', key)
    return () => {
      window.removeEventListener('pointerdown', outside)
      window.removeEventListener('keydown', key)
    }
  }, [])
  const modes = { Beginner: BookOpen, Mathematical: Sigma, Matrix: Grid2X2 }
  const ModeIcon = modes[mode]
  const trainNow = () => {
    dispatch({ type: 'train', count: epochs })
    setMenu(null)
  }
  return (
    <header className="app-header">
      <div className="brand">
        <img src={import.meta.env.BASE_URL + 'mark.svg'} alt="" width="31" height="31" />
        <span>
          Neuron<span>Lab</span>
        </span>
      </div>
      <div className="transport flex items-center">
        <IconButton label="Reset simulation (R)" onClick={() => dispatch({ type: 'reset' })}>
          <RotateCcw />
        </IconButton>
        <span className="bar" />
        <IconButton
          label="Previous step (←)"
          disabled={sim.epoch === 0 && sim.state.index < 0}
          onClick={() => dispatch({ type: 'prev' })}
        >
          <SkipBack fill="currentColor" />
        </IconButton>
        <button
          className="play"
          title="Play or pause (Space)"
          onClick={() => dispatch({ type: run ? 'pause' : 'play' })}
        >
          {run ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
          {run ? 'Pause' : 'Play'}
        </button>
        <IconButton label="Next step (→)" onClick={() => dispatch({ type: 'next' })}>
          <SkipForward fill="currentColor" />
        </IconButton>
        <span className="bar" />
        <div className="speed flex items-center gap-2">
          <Gauge size={17} />
          <Range
            label="Animation speed"
            min={0.1}
            max={5}
            value={sim.speed}
            step={0.1}
            onValue={sim.setSpeed}
          />
          <output>{sim.speed.toFixed(1)}×</output>
        </div>
        <span className="bar" />
        <div className="popup-holder train-group">
          <button
            title={run === 'train' ? 'Stop training' : 'Train for ' + epochs + ' epochs'}
            onClick={run === 'train' ? () => dispatch({ type: 'stop' }) : trainNow}
          >
            <Zap size={15} />
            {run === 'train' ? 'Stop' : 'Train'}
          </button>
          <button
            title="Training options"
            aria-label="Training options"
            aria-expanded={menu === 'train'}
            onClick={() => setMenu(menu === 'train' ? null : 'train')}
          >
            <ChevronDown size={14} />
          </button>
          {menu === 'train' && (
            <div className="popover train-pop">
              <button
                onClick={() => {
                  dispatch({ type: 'one' })
                  setMenu(null)
                }}
              >
                <StepForward />
                Train one epoch
              </button>
              <button
                onClick={() => {
                  dispatch({ type: 'train', count: Infinity })
                  setMenu(null)
                }}
              >
                <RefreshCw />
                Train continuously
              </button>
              <div className="flex items-center justify-between p-2">
                Epochs{' '}
                <Numeric
                  label="Training epochs"
                  value={epochs}
                  min={1}
                  max={10000}
                  step={1}
                  onValue={setEpochs}
                />
              </div>
              <button onClick={trainNow}>
                <Zap />
                Train {epochs} epochs
              </button>
            </div>
          )}
        </div>
      </div>
      <div className="tools flex items-center">
        <div className="popup-holder">
          <button
            className="mode-button"
            aria-label="Learning mode"
            aria-expanded={menu === 'mode'}
            onClick={() => setMenu(menu === 'mode' ? null : 'mode')}
          >
            <ModeIcon size={17} />
            {mode}
            <ChevronDown size={14} />
          </button>
          {menu === 'mode' && (
            <div className="popover mode-pop">
              {(Object.keys(modes) as Mode[]).map((name) => {
                const Icon = modes[name]
                return (
                  <button
                    key={name}
                    onClick={() => {
                      setMode(name)
                      setMenu(null)
                    }}
                  >
                    <Icon />
                    {name}
                    {name === mode && <Check className="ml-auto" />}
                  </button>
                )
              })}
            </div>
          )}
        </div>
        <span className="bar" />
        <div
          className="popup-holder sound-controls"
          onKeyDown={(e) => {
            if (e.key === ' ') e.stopPropagation()
          }}
        >
          <button
            className={'icon-button' + (sound.active ? ' active' : '')}
            title={sound.active ? 'Mute soundtrack (M)' : 'Enable soundtrack (M)'}
            aria-label={sound.active ? 'Mute soundtrack' : 'Enable soundtrack'}
            aria-keyshortcuts="M"
            onClick={sound.toggle}
          >
            {sound.active ? <Volume2 /> : <VolumeX />}
          </button>
          <button
            className="icon-button sound-settings"
            title="Sound settings"
            aria-label="Sound settings"
            aria-expanded={menu === 'sound'}
            onClick={() => setMenu(menu === 'sound' ? null : 'sound')}
          >
            <ChevronDown />
          </button>
          {menu === 'sound' && (
            <div className="popover sound-pop" role="group" aria-label="Sound settings">
              <button role="switch" aria-checked={sound.active} onClick={sound.toggle}>
                Background music <span className="toggle" />
              </button>
              <div className="sound-level">
                <div className="flex items-center justify-between">
                  Volume <output>{sound.volume}%</output>
                </div>
                <Range
                  label="Sound volume"
                  value={sound.volume}
                  min={0}
                  max={100}
                  step={1}
                  onValue={sound.setVolume}
                />
              </div>
              <button role="switch" aria-checked={sound.cues} onClick={sound.toggleCues}>
                Action cues <span className="toggle" />
              </button>
              <div className="sound-status" role="status">
                {sound.failed ? (
                  'Audio is unavailable in this browser.'
                ) : sound.active ? (
                  <>
                    <Activity />
                    {sound.scene}
                  </>
                ) : (
                  'Press M to enable sound'
                )}
              </div>
            </div>
          )}
        </div>
        <IconButton label={light ? 'Use dark theme' : 'Use light theme'} onClick={toggleTheme}>
          {light ? <Moon /> : <Sun />}
        </IconButton>
        <IconButton label="Help and shortcuts" onClick={openHelp}>
          <CircleHelp />
        </IconButton>
      </div>
    </header>
  )
}

const fns: Activation[] = ['Tanh', 'Sigmoid', 'ReLU', 'Linear']
export function Config({ sim, close, check }: { sim: Sim; close: () => void; check: () => void }) {
  const { net, settings, configure, dispatch } = sim
  const sizes = net.slice(0, -1).map((l) => l.b.length)
  const data = samples(settings)
  const { x, t } = data[settings.sample]
  function resize(next: number[]) {
    configure({}, initialize(next, Math.random, net))
  }
  function changeActivation(i: number, fn: Activation) {
    configure(
      i === net.length - 1 && fn !== 'Sigmoid' ? { loss: 'Mean squared error' } : {},
      net.map((layer, j) => (i === j ? { ...layer, fn } : layer)),
    )
  }
  const randomize = () =>
    configure(
      {},
      initialize(sizes).map((layer, i) => ({ ...layer, fn: net[i].fn })),
    )
  return (
    <aside className="config panel">
      <div className="panel-title">
        <SlidersHorizontal />
        <h2>Configuration</h2>
        <IconButton label="Hide configuration" onClick={close}>
          <PanelLeftClose />
        </IconButton>
      </div>
      <div className="panel-scroll">
        <section>
          <h3>Dataset</h3>
          <Select
            label="Dataset"
            value={settings.data}
            options={['Custom input', 'XOR', '3-bit parity'] as Dataset[]}
            icon={<Database />}
            onValue={(data) => configure({ data, sample: 0 }, sim.history[0].net)}
          />
          {data.length > 1 && (
            <div className="dataset">
              <p>Inspect a sample. Training uses the mean gradient across all {data.length} samples.</p>
              <div className="flex gap-1">
                {data.map(({ x }, i) => (
                  <button
                    key={i}
                    title={x.join(', ')}
                    className={settings.sample === i ? 'chosen' : ''}
                    onClick={() => dispatch({ type: 'sample', index: i })}
                  >
                    {i + 1}
                  </button>
                ))}
              </div>
            </div>
          )}
        </section>
        <section>
          <h3>Input values</h3>
          {[...x, t].map((v, i) => {
            const label = i === 3 ? 'Target' : inputNames[i]
            function change(val: number) {
              configure({ custom: i === 3 ? { x, t: val } : { x: x.map((q, j) => (i === j ? val : q)), t } })
            }
            return (
              <div className={'input-row ' + (i === 3 ? 'target' : '')} key={i}>
                <span>{label}</span>
                <Range
                  label={label + ' slider'}
                  min={i === 3 ? 0 : -1}
                  max={1}
                  step={0.01}
                  value={v}
                  onValue={change}
                  disabled={data.length > 1}
                />
                <Numeric
                  label={label + ' value'}
                  min={i === 3 ? 0 : -1}
                  max={1}
                  digits={2}
                  value={v}
                  onValue={change}
                  disabled={data.length > 1}
                />
              </div>
            )
          })}
        </section>
        <section>
          <h3>Architecture</h3>
          <div className="setting-row">
            Hidden layers
            <Counter
              label="hidden layers"
              n={sizes.length}
              min={0}
              max={5}
              onValue={(n) => resize(n > sizes.length ? [...sizes, 3] : sizes.slice(0, n))}
            />
          </div>
          {net.map(({ fn, b }, i) => (
            <div className="layer-row" key={i}>
              <span>{i === sizes.length ? 'Output' : 'Hidden ' + (i + 1)}</span>
              {i === sizes.length ? (
                <span className="fixed-count">1</span>
              ) : (
                <Counter
                  label={'neurons in hidden ' + (i + 1)}
                  n={b.length}
                  onValue={(n) => resize(sizes.map((q, j) => (i === j ? n : q)))}
                />
              )}
              <Select
                label={i === sizes.length ? 'Output activation' : 'Hidden ' + (i + 1) + ' activation'}
                options={fns}
                value={fn}
                onValue={(fn) => changeActivation(i, fn)}
              />
            </div>
          ))}
        </section>
        <section>
          <h3>Training</h3>
          <div className="setting-row">
            Learning rate{' '}
            <Numeric
              label="Learning rate"
              min={0.00001}
              max={10}
              step={0.01}
              value={settings.rate}
              onValue={(rate) => configure({ rate })}
            />
          </div>
          <div className="setting-row">
            Epochs{' '}
            <Numeric label="Epochs" min={1} max={10000} step={1} value={sim.epochs} onValue={sim.setEpochs} />
          </div>
          <div className="loss-setting">
            <span>Loss function</span>
            <Select
              label="Loss function"
              value={settings.loss}
              options={['Binary cross-entropy', 'Mean squared error'] as Loss[]}
              onValue={(loss) =>
                configure(
                  { loss },
                  net.map((layer, i) =>
                    i === sizes.length && loss === 'Binary cross-entropy'
                      ? { ...layer, fn: 'Sigmoid' }
                      : layer,
                  ),
                )
              }
            />
          </div>
          <div className="setting-row optimizer">
            Optimizer<span>Gradient descent</span>
          </div>
        </section>
        <section className="config-actions">
          <button className="outline-button" onClick={randomize}>
            <Shuffle />
            Randomize weights
          </button>
          <button className="outline-button" onClick={check}>
            <CheckCircle2 />
            Check gradients
          </button>
        </section>
      </div>
    </aside>
  )
}
export function PhaseBar({
  sim,
  showConfig,
  showInspector,
}: {
  sim: Sim
  showConfig?: () => void
  showInspector?: () => void
}) {
  const icons = [ArrowRight, Target, ArrowLeft, RefreshCw]
  return (
    <div className="phase-bar">
      {showConfig && (
        <IconButton label="Show configuration" onClick={showConfig}>
          <PanelLeftOpen />
        </IconButton>
      )}
      <div className="phases flex items-center">
        {phases.map((p, i) => {
          const Icon = icons[i]
          return (
            <div key={p} className={'phase phase-' + i + (sim.phase === p ? ' current' : '')}>
              <button
                aria-pressed={sim.phase === p}
                title={p}
                aria-label={['Forward pass', 'Calculate loss', 'Backward pass', 'Update weights'][i]}
                onClick={() => sim.dispatch({ type: 'phase', phase: p })}
              >
                <Icon />
                {p.replace(' pass', '')}
                <span>{p.includes(' pass') ? ' pass' : ''}</span>
              </button>
              {i < 3 && <ChevronRight className="separator" />}
            </div>
          )
        })}
      </div>
      {showInspector && (
        <IconButton label="Show inspector" onClick={showInspector}>
          <PanelRightOpen />
        </IconButton>
      )}
    </div>
  )
}

export function DisplayOptions({ sim }: { sim: Sim }) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    function close(e: Event) {
      if (!ref.current?.contains(e.target as Node)) setOpen(false)
    }
    window.addEventListener('pointerdown', close)
    return () => window.removeEventListener('pointerdown', close)
  }, [])
  return (
    <div
      className="popup-holder"
      ref={ref}
      onKeyDown={(e) => {
        if (e.key === 'Escape') setOpen(false)
      }}
    >
      <IconButton label="Display options" active={open} onClick={() => setOpen(!open)}>
        <Eye />
      </IconButton>
      {open && (
        <div className="popover display-pop">
          {(['values', 'gradients', 'equations'] as const).map((key, i) => (
            <button
              key={key}
              role="switch"
              aria-checked={sim[key]}
              onClick={() => [sim.setValues, sim.setGradients, sim.setEquations][i](!sim[key])}
            >
              {['Numerical values', 'Gradients', 'Equations'][i]}
              <span className="toggle" />
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
export function Modal({ sim, kind, close }: { sim: Sim; kind: 'help' | 'check'; close: () => void }) {
  const checks =
    kind === 'check' ? checkGradients(sim.net, sim.settings).sort((a, b) => b.error - a.error) : []
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    dialog.current?.showModal()
  }, [])
  return (
    <dialog
      ref={dialog}
      onCancel={close}
      onClick={(e) => {
        if (e.target === dialog.current) close()
      }}
    >
      <div className="modal-body">
        <div className="flex justify-between items-center">
          <h2>{kind === 'help' ? 'Using NeuronLab' : 'Gradient check'}</h2>
          <IconButton label="Close" onClick={close}>
            <X />
          </IconButton>
        </div>
        {kind === 'help' ? (
          <>
            <h4>
              <Activity />
              Watch an iteration
            </h4>
            <p>
              The starting example has already trained for 24 epochs. Reset to replay from zero. Play walks
              through one iteration. Choose a phase above the network to run just that phase. Updates finish
              with a new forward pass.
            </p>
            <h4>
              <Braces />
              Explore the math
            </h4>
            <p>
              Click a neuron or line to pause and inspect its values. Trace a path and choose one neuron per
              layer to isolate one term in the chain rule. Drag to pan, scroll to zoom, and use the eye menu
              for overlays.
            </p>
            <h4>
              <ChartNoAxesCombined />
              Train the model
            </h4>
            <p>
              Train runs additional epochs with full-batch gradient descent. The dropdown also runs one epoch
              or trains until you stop. Changing datasets restores the initial weights. Editing a parameter,
              input or learning rate starts a new history at the current weights.
            </p>
            <p>
              Binary cross-entropy uses a sigmoid output. Choosing a different output switches to squared
              error. The small dot on each neuron scales with its bias magnitude. Thicker lines mean larger
              absolute weights.
            </p>
            <div className="keys">
              <kbd>Space</kbd> Play / pause <kbd>←</kbd>
              <kbd>→</kbd> Step <kbd>R</kbd> Reset <kbd>F</kbd> Fullscreen <kbd>M</kbd> Sound
            </div>
          </>
        ) : (
          <>
            <p>
              Central finite differences with a step of 10⁻⁵ compared with backpropagation for all{' '}
              {checks.length} parameters. Errors are absolute and sorted largest first.
            </p>
            <p className={checks[0].error < 1e-6 ? 'positive' : 'warning'}>
              {checks[0].error < 1e-6 ? 'Passed' : 'Review differences'} · Maximum error{' '}
              {checks[0].error.toExponential(3)}
            </p>
            <p>ReLU has no unique derivative at zero. The simulator uses zero there.</p>
            <table>
              <thead>
                <tr>
                  <th>Parameter</th>
                  <th>Analytic</th>
                  <th>Numeric</th>
                  <th>Error</th>
                </tr>
              </thead>
              <tbody>
                {checks.map(({ sel, analytical, numeric, error }, i) => (
                  <tr key={i}>
                    <td>
                      L{sel.layer} · {paramName(sel)}
                    </td>
                    <td>{analytical.toFixed(6)}</td>
                    <td>{numeric.toFixed(6)}</td>
                    <td>{error.toExponential(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </div>
    </dialog>
  )
}
