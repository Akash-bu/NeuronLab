import { useEffect, useMemo, useReducer, useRef, useState } from 'react'
import { useMotionValue } from 'framer-motion'
import {
  batch,
  defaults,
  frame,
  getParam,
  initialNetwork,
  parameters,
  setParam,
  train,
  update,
} from './engine'
import type { Frame, Network, Selection, Settings } from './engine'

export const phases = ['Forward pass', 'Loss', 'Backward pass', 'Update'] as const
export type Phase = (typeof phases)[number]
export type Mode = 'Beginner' | 'Mathematical' | 'Matrix'
type Operation =
  | 'inputs'
  | 'multiply'
  | 'bias'
  | 'activate'
  | 'compare'
  | 'loss'
  | 'seed'
  | 'accumulate'
  | 'derivative'
  | 'delta'
  | 'weight'
  | 'db'
  | 'change'
  | 'recheck'
export type Step = Selection & {
  phase: Phase
  op: Operation
  title: string
  duration: number
  downstream?: number
}

export function timeline(net: Network) {
  const ops: Step[] = []
  let phase: Phase = phases[0]
  const add = (op: Operation, title: string, sel: Selection, duration = 490, downstream?: number) =>
    ops.push({ ...sel, phase, op, title, duration, downstream })
  add('inputs', 'Read the inputs', { layer: 0, row: 0 }, 850)
  net.forEach(({ w, fn }, l) =>
    w.forEach((weights, row) => {
      const sel = { layer: l + 1, row }
      weights.forEach((_, col) => add('multiply', 'Multiply and add', { ...sel, col }, 560))
      add('bias', 'Add the bias', sel)
      add('activate', 'Apply ' + fn, sel, 600)
    }),
  )
  const out = { layer: net.length, row: 0 }
  phase = phases[1]
  add('compare', 'Compare prediction and target', out, 1100)
  add('loss', 'Calculate the loss', out, 1450)
  phase = phases[2]
  add('seed', 'Differentiate the loss', out, 1050)
  for (let layer = net.length; layer >= 0; layer--) {
    const count = layer ? net[layer - 1].w.length : 3
    for (let row = 0; row < count; row++) {
      const sel = { layer, row }
      net[layer]?.w.forEach((_, j) => add('accumulate', 'Sum incoming gradients', sel, 580, j))
      if (layer === 0) continue
      add('derivative', 'Differentiate the activation', sel, 610)
      add('delta', 'Apply the chain rule', sel, 680)
      net[layer - 1].w[row].forEach((_, col) =>
        add('weight', 'Find the weight gradient', { ...sel, col }, 430),
      )
      add('db', 'Find the bias gradient', sel, 420)
    }
  }
  phase = phases[3]
  parameters(net).forEach((sel) =>
    add('change', sel.col == null ? 'Update the bias' : 'Update the weight', sel, 330),
  )
  net.forEach((_, l) => add('recheck', 'Recompute activations', { layer: l + 1, row: 0 }, 650))
  return ops
}

type Playback = Phase | 'play' | 'train' | null
export type State = {
  settings: Settings
  history: Frame[]
  index: number
  selected: Selection | null
  run: Playback
  resume?: Playback
  remaining: number
  error?: string
  completed: boolean
}
export function start(net = initialNetwork(), settings = defaults, epochs = 24): State {
  return {
    settings,
    history: [frame(net, settings), ...train(net, settings, epochs)],
    index: -1,
    selected: null,
    run: null,
    remaining: 0,
    completed: false,
  }
}
type Action =
  | { type: 'reset' | 'pause' | 'stop' | 'next' | 'prev' | 'tick' | 'play' | 'one' }
  | { type: 'phase'; phase: Phase }
  | { type: 'train'; count: number }
  | { type: 'select'; sel: Selection }
  | { type: 'configure'; settings?: Partial<Settings>; net?: Network }
  | { type: 'sample' | 'seek'; index: number }

function advance(state: State, count: number, run: Playback = null): State {
  const history = state.history.concat(train(state.history.at(-1)!.net, state.settings, count))
  return {
    ...state,
    history,
    index: -1,
    selected: null,
    run,
    remaining: run === 'train' ? state.remaining - count : 0,
    completed: true,
  }
}
export function reduce(state: State, action: Action): State {
  const { history, settings, index, run, remaining } = state
  const net = history.at(-1)!.net
  const steps = timeline(net)
  const paused = { ...state, selected: null, run: null, resume: null, error: undefined }
  try {
    switch (action.type) {
      case 'reset':
        return start(history[0].net, settings, 0)
      case 'sample':
        return { ...paused, settings: { ...settings, sample: action.index } }
      case 'configure':
        return start(action.net ?? net, { ...settings, ...action.settings }, 0)
      case 'select':
        return { ...paused, selected: action.sel, resume: state.run ?? state.resume }
      case 'pause':
        return { ...state, run: null, resume: state.run ?? state.resume }
      case 'stop':
        return paused
      case 'seek':
        return { ...paused, index: Math.max(-1, Math.min(action.index, steps.length - 1)) }
      case 'play':
        return {
          ...paused,
          run: state.resume ?? 'play',
          index: state.resume === 'train' ? -1 : Math.max(index, 0),
        }
      case 'phase':
        return { ...paused, run: action.phase, index: steps.findIndex((s) => s.phase === action.phase) }
      case 'train':
        return { ...paused, run: 'train', remaining: action.count, index: -1 }
      case 'one':
        return advance(paused, 1)
      case 'prev':
        if (index >= 0) return { ...paused, index: index - 1 }
        if (history.length > 1)
          return {
            ...paused,
            history: history.slice(0, -1),
            index: steps.length - 1,
            completed: history.length > 2,
          }
        return paused
      case 'tick':
        if (!run) return state
        if (run === 'train') {
          const n = Number.isFinite(remaining)
            ? Math.min(remaining, Math.max(1, Math.ceil(remaining / 120)))
            : 1
          return advance(state, n, remaining > n ? run : null)
        }
        if (index === steps.length - 1) return advance(paused, 1)
        if (run !== 'play' && steps[index + 1].phase !== run) return paused
        return { ...state, index: index + 1 }
      case 'next':
        return index === steps.length - 1 ? advance(paused, 1) : { ...paused, index: index + 1 }
    }
  } catch (e) {
    return { ...state, run: null, error: (e as Error).message }
  }
}

export function useSimulation() {
  const [state, dispatch] = useReducer(reduce, undefined, () => start())
  const [speed, setSpeed] = useState(1)
  const [epochs, setEpochs] = useState(100)
  const [mode, setMode] = useState<Mode>('Mathematical')
  const [values, setValues] = useState(true)
  const [gradients, setGradients] = useState(false)
  const [equations, setEquations] = useState(true)
  const [path, setPath] = useState<number[] | null>(null)
  const { history, settings, index, run, selected } = state
  const epoch = history.length - 1
  const current = history[epoch]
  const { net } = current
  const steps = useMemo(() => timeline(net), [net])
  const step = steps[index] as Step | undefined
  const phase = step?.phase ?? phases[0]
  const highlight = selected ?? step ?? { layer: state.completed ? net.length : 1, row: 0 }
  const batchNow = useMemo(() => batch(net, settings), [net, settings])
  const pass = batchNow.passes[settings.sample]
  const nextNet = useMemo(() => update(net, batchNow.grads, settings.rate), [net, batchNow, settings.rate])
  const after = useMemo(() => batch(nextNet, settings), [nextNet, settings])
  const visibleNet = useMemo(() => {
    if (step?.op === 'recheck') return nextNet
    if (step?.op !== 'change') return net
    const copy = structuredClone(net)
    for (const s of steps.slice(0, index + 1)) {
      if (s.op !== 'change') continue
      const layer = copy[s.layer - 1]
      const v = getParam(nextNet, s)
      if (s.col == null) layer.b[s.row] = v
      else layer.w[s.row][s.col] = v
    }
    return copy
  }, [step, index, steps, nextNet, net])

  // The animation clock is independent of React rendering. Pausing retains its exact fraction.
  const progress = useMotionValue(0)
  const clock = useRef({ step, net, fraction: 0 })
  useEffect(() => {
    if (clock.current.step !== step || clock.current.net !== net) {
      clock.current = { step, net, fraction: 0 }
      progress.set(run ? 0 : 1)
    }
    if (!run) return
    let time = performance.now(),
      id = 0
    const loop = (now: number) => {
      clock.current.fraction += (Math.max(0, now - time) * speed) / (step?.duration ?? 55)
      time = now
      progress.set(Math.min(1, clock.current.fraction))
      if (clock.current.fraction >= 1) {
        clock.current.fraction = 0
        dispatch({ type: 'tick' })
      } else id = requestAnimationFrame(loop)
    }
    id = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(id)
  }, [run, speed, step, net, progress])

  function configure(settings?: Partial<Settings>, net?: Network) {
    setPath(null)
    dispatch({ type: 'configure', settings, net })
  }
  function edit(sel: Selection, value: number) {
    const newNet = setParam(net, sel, value)
    dispatch({ type: 'configure', net: newNet })
    dispatch({ type: 'select', sel: selected ?? { layer: sel.layer, row: sel.row } })
  }
  function select(sel: Selection) {
    if (path)
      setPath(
        path.map((x, i) =>
          i === sel.layer ? sel.row : i === sel.layer - 1 && sel.col != null ? sel.col : x,
        ),
      )
    dispatch({ type: 'select', sel })
  }
  function trace() {
    dispatch({ type: 'pause' })
    setPath(
      path
        ? null
        : pass.a.map((_, i) =>
            i === highlight.layer ? highlight.row : i === highlight.layer - 1 ? (highlight.col ?? 0) : 0,
          ),
    )
  }
  return {
    state,
    dispatch,
    speed,
    setSpeed,
    epochs,
    setEpochs,
    mode,
    setMode,
    values,
    setValues,
    gradients,
    setGradients,
    equations,
    setEquations,
    path,
    trace,
    epoch,
    net,
    steps,
    step,
    phase,
    highlight,
    pass,
    batchNow,
    nextNet,
    after,
    visibleNet,
    progress,
    configure,
    edit,
    select,
    settings,
    history,
    current,
    run,
  }
}
export type Sim = ReturnType<typeof useSimulation>
