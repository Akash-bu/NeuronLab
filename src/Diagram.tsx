import { useEffect, useRef, useState } from 'react'
import type { PointerEvent, CSSProperties } from 'react'
import { motion, useTransform } from 'framer-motion'
import type { MotionValue } from 'framer-motion'
import { Maximize, Minimize, Minus, Plus, Scan, Waypoints } from 'lucide-react'
import { DisplayOptions, IconButton } from './Controls'
import { colorFor, fmt, fullName, layerName, nodeName, signed } from './format'
import { dot, sum } from './engine'
import type { Selection } from './engine'
import type { Sim } from './simulation'

type Point = { x: number; y: number }
type Line = { from: Point; to: Point }
const interpolate = (a: number, b: number, t: number) => a + (b - a) * t
const place = ({ from, to }: Line, t: number) => ({
  x: interpolate(from.x, to.x, t),
  y: interpolate(from.y, to.y, t),
})
const translate = ({ x, y }: Point) => 'translate(' + x + ',' + y + ')'
const same = (a: Selection, b: Selection) => a.layer === b.layer && a.row === b.row && a.col === b.col
function isNear(edge: Selection, target: Selection) {
  return target.col != null
    ? same(edge, target)
    : (edge.layer === target.layer && edge.row === target.row) ||
        (edge.layer === target.layer + 1 && edge.col === target.row)
}
function Particle({
  line,
  progress,
  color,
  radius,
}: {
  line: Line
  progress: MotionValue<number>
  color: string
  radius: number
}) {
  const dist = Math.hypot(line.from.x - line.to.x, line.from.y - line.to.y)
  const pad = Math.min(0.45, radius / dist)
  const x = useTransform(progress, (t) => place(line, interpolate(pad, 1 - pad, t)).x)
  const y = useTransform(progress, (t) => place(line, interpolate(pad, 1 - pad, t)).y)
  return (
    <motion.g style={{ x, y }} className="particle">
      <circle r={10} fill={color} opacity=".35" filter="url(#glow)" />
      <circle r={5} fill={color} />
      <circle r={2.6} fill="white" />
    </motion.g>
  )
}
function Chip({
  at,
  label,
  color,
  small = false,
}: {
  at: Point
  label: string
  color: string
  small?: boolean
}) {
  const size = small ? 10 : 11
  const w = label.length * size * 0.61 + 13
  return (
    <g transform={translate(at)} className="diagram-chip" pointerEvents="none">
      <rect x={-w / 2} y="-10" width={w} height="20" rx="5" stroke={color} strokeOpacity=".44" />
      <text textAnchor="middle" y={3.7} fontSize={size} fill={color}>
        {label}
      </text>
    </g>
  )
}
function displayedValue(sim: Sim, l: number, j: number) {
  const { step: s, pass, after, settings, net } = sim
  const original = pass.a[l][j]
  if (!s || l === 0) return original
  if (s.op === 'recheck' && l <= s.layer) return after.passes[settings.sample].a[l][j]
  if (s.phase !== 'Forward pass') return original
  if (l > s.layer || (l === s.layer && j > s.row)) return null
  if (l === s.layer && j === s.row) {
    if (s.op === 'bias') return pass.s[l - 1][j]
    if (s.op === 'multiply') return dot(net[l - 1].w[j].slice(0, s.col! + 1), pass.a[l - 1])
  }
  return original
}
export function Diagram({
  sim,
  full,
  toggleFull,
  onInspect,
}: {
  sim: Sim
  full: boolean
  toggleFull: () => void
  onInspect: () => void
}) {
  const board = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 720, h: 480 })
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })
  const [hover, setHover] = useState<Selection | null>(null)
  const pan = useRef<{ x: number; y: number; id: number } | null>(null)
  const { net, pass, visibleNet, phase, step, highlight, path, values, gradients } = sim
  const n = net.length
  const maxRows = Math.max(...pass.a.map((v) => v.length))
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      setSize({ w: entry.contentRect.width, h: entry.contentRect.height }),
    )
    observer.observe(board.current!)
    return () => observer.disconnect()
  }, [])
  useEffect(() => {
    const el = board.current!
    function wheel(e: WheelEvent) {
      e.preventDefault()
      const bounds = el.getBoundingClientRect()
      const dx = e.clientX - bounds.left - bounds.width / 2,
        dy = e.clientY - bounds.top - bounds.height / 2
      setView((v) => {
        const scale = Math.min(3, Math.max(0.4, v.scale * Math.exp(-e.deltaY * 0.0015)))
        return { scale, x: dx - ((dx - v.x) * scale) / v.scale, y: dy - ((dy - v.y) * scale) / v.scale }
      })
    }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => el.removeEventListener('wheel', wheel)
  }, [])
  function zoom(factor: number) {
    setView((v) => ({ ...v, scale: Math.min(3, Math.max(0.4, v.scale * factor)) }))
  }
  function pointerDown(e: PointerEvent<SVGSVGElement>) {
    if ((e.target as Element).closest('[role=button]')) return
    pan.current = { id: e.pointerId, x: e.clientX - view.x, y: e.clientY - view.y }
    e.currentTarget.setPointerCapture(e.pointerId)
  }
  function pointerMove(e: PointerEvent<SVGSVGElement>) {
    const start = pan.current
    if (start?.id === e.pointerId) setView((v) => ({ ...v, x: e.clientX - start.x, y: e.clientY - start.y }))
  }
  function inspect(sel: Selection) {
    sim.select(sel)
    onInspect()
  }
  function hit(sel: Selection) {
    return {
      role: 'button',
      tabIndex: 0,
      onMouseEnter: () => setHover(sel),
      onMouseLeave: () => setHover(null),
      onClick: () => inspect(sel),
      onKeyDown: (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          e.stopPropagation()
          inspect(sel)
        }
      },
    }
  }
  const compact = size.w < 510
  const top = compact ? 55 : 68
  const w = Math.max(size.w, Math.min(440, 340 + (n - 3) * 45)),
    h = Math.max(size.h, 300)
  const margin = Math.max(42, Math.min(w * 0.122, 126))
  const dx = (w - 2 * margin) / n
  const usable = h - top - 18
  const radius = Math.max(14, Math.min(dx * 0.285, (usable / maxRows) * 0.355, full ? 48 : 38))
  const dy = Math.min(usable / maxRows, radius * 3.1)
  const positions = pass.a.map((row, l) =>
    row.map((_, j) => ({
      x: margin + dx * l,
      y: top + usable / 2 + (j - (row.length - 1) / 2) * dy,
    })),
  )
  const back = phase === 'Backward pass'
  const update = phase === 'Update'
  const flow = back
    ? step?.op === 'weight'
      ? 'var(--magenta)'
      : 'var(--orange)'
    : phase === 'Loss'
      ? 'var(--violet)'
      : update
        ? 'var(--up)'
        : 'var(--cyan)'
  const activeEdge =
    step?.op === 'accumulate' ? { layer: step.layer + 1, row: step.downstream!, col: step.row } : step
  const edges = visibleNet.flatMap(({ w }, l) =>
    w.flatMap((row, j) =>
      row.map((v, i) => {
        const sel = { layer: l + 1, row: j, col: i }
        const line = { from: positions[l][i], to: positions[l + 1][j] }
        const active =
          !!step &&
          !sim.state.selected &&
          (same(sel, activeEdge!) || (step.op === 'recheck' && step.layer === l + 1))
        const inPath = path && path[l] === i && path[l + 1] === j
        const focused = path ? inPath : hover ? isNear(sel, hover) : isNear(sel, highlight)
        const color = v < 0 ? 'var(--negative)' : 'var(--positive)'
        const change = v - net[l].w[j][i]
        const tint = change > 0 ? 'var(--up)' : change < 0 ? 'var(--down)' : color
        const stroke = active
          ? update && step?.op === 'change'
            ? tint
            : flow
          : inPath
            ? 'var(--orange)'
            : update
              ? tint
              : color
        const opacity = active || focused ? 1 : hover || path ? 0.1 : step ? 0.32 : 0.64
        const value = back
          ? step?.op === 'weight'
            ? pass.grads[l].w[j][i]
            : pass.grads[l].b[j] * v
          : pass.a[l][i] * v
        const gradient = gradients && !active && focused
        const show =
          (active && step?.op !== 'recheck') ||
          gradient ||
          (focused &&
            ((hover ?? highlight).col != null ||
              (sel.layer === (hover ?? highlight).layer && !step && !path)))
        return { v, sel, line, active, stroke, opacity, gradient, value, show, inPath }
      }),
    ),
  )
  const base =
    'translate(' +
    (w / 2 + view.x) +
    ' ' +
    (h / 2 + view.y) +
    ') scale(' +
    view.scale +
    ') translate(' +
    -w / 2 +
    ' ' +
    -h / 2 +
    ')'
  const status =
    sim.run === 'train'
      ? Number.isFinite(sim.state.remaining)
        ? 'Training · ' + sim.state.remaining + ' epochs left'
        : 'Continuous training · Epoch ' + sim.epoch
      : step
        ? step.title
        : sim.state.completed
          ? 'Epoch ' + sim.epoch + ' complete'
          : ''
  const diff = sim.current.loss - sim.history[Math.max(0, sim.epoch - 1)].loss
  return (
    <div className="visual">
      <div className="board" ref={board}>
        <svg
          className="network"
          viewBox={'0 0 ' + w + ' ' + h}
          aria-label="Interactive neural network"
          onPointerDown={pointerDown}
          onPointerMove={pointerMove}
          onPointerUp={() => (pan.current = null)}
          onPointerCancel={() => (pan.current = null)}
          onDoubleClick={() => setView({ x: 0, y: 0, scale: 1 })}
        >
          <defs>
            <filter id="glow" x="-100%" y="-100%" width="300%" height="300%">
              <feGaussianBlur stdDeviation="5" />
            </filter>
            {positions.map((_, l) => (
              <radialGradient key={l} id={'node' + l} cx="45%" cy="35%" r="75%">
                <stop offset="0%" stopColor={colorFor(l, n)} stopOpacity=".24" />
                <stop offset="72%" stopColor={colorFor(l, n)} stopOpacity=".12" />
                <stop offset="100%" stopColor={colorFor(l, n)} stopOpacity=".3" />
              </radialGradient>
            ))}
          </defs>
          <g transform={base}>
            {positions.map(([p], l) => (
              <g
                key={l}
                transform={'translate(' + p.x + ' ' + top * 0.48 + ')'}
                textAnchor="middle"
                className="layer-heading"
              >
                <text fill="var(--text)" fontSize={Math.min(13, dx / 5.6)} fontWeight="550">
                  {layerName(l, n)}
                </text>
                <text y={17} fill={colorFor(l, n)} fontSize={Math.min(11.5, dx / 6)}>
                  {l === 0 ? 'x, y, z' : net[l - 1].fn}
                </text>
              </g>
            ))}
            {edges.map(({ v, sel, line: { from, to }, opacity, stroke, active, inPath }, k) => (
              <g
                key={k}
                className="edge"
                {...hit(sel)}
                aria-label={
                  'Connection ' +
                  fullName(sel.layer - 1, sel.col, n) +
                  ' to ' +
                  fullName(sel.layer, sel.row, n)
                }
              >
                <line x1={from.x} x2={to.x} y1={from.y} y2={to.y} stroke="transparent" strokeWidth="13" />
                <motion.line
                  x1={from.x}
                  x2={to.x}
                  y1={from.y}
                  y2={to.y}
                  initial={false}
                  animate={{
                    strokeWidth: Math.min(6, 0.75 + Math.abs(v) * 2.65) + (active || inPath ? 1 : 0),
                    opacity,
                  }}
                  transition={{ duration: 0.18 }}
                  stroke={stroke}
                  strokeLinecap="round"
                />
              </g>
            ))}
            {path && !sim.run && (
              <motion.polyline
                key={path.join('-')}
                pointerEvents="none"
                points={path
                  .map((j, l) => positions[l][j])
                  .reverse()
                  .map(({ x, y }) => x + ',' + y)
                  .join(' ')}
                fill="none"
                stroke="var(--bright)"
                strokeWidth={3}
                strokeLinecap="round"
                initial={{ pathLength: 0, pathOffset: 0 }}
                animate={{ pathLength: 0.045, pathOffset: 1 }}
                transition={{ duration: Math.max(0.5, (n * 0.6) / sim.speed), ease: 'linear' }}
              />
            )}
            {edges.map(({ sel, line, active, stroke, gradient, show, v, value }, k) => {
              if (!show && !active) return null
              const label = gradient
                ? '∂ ' + fmt(pass.grads[sel.layer - 1].w[sel.row][sel.col], 3)
                : active && !update
                  ? fmt(value, 3)
                  : signed(v, 2)
              const focus = hover ?? highlight
              const labelSpace = radius + label.length * 3.4 + 8
              const margin = Math.max(0.32, Math.min(0.5, labelSpace / dx))
              const t = active || focus.col != null ? 0.5 : sel.layer === focus.layer ? margin : 1 - margin
              const enoughRoom = dx > 2 * labelSpace
              return (
                <g key={k} pointerEvents="none">
                  {active && step?.op !== 'change' && (
                    <Particle
                      line={back ? { from: line.to, to: line.from } : line}
                      radius={radius}
                      progress={sim.progress}
                      color={stroke}
                    />
                  )}
                  {show && (values || gradient) && (enoughRoom || active || focus.col != null) && (
                    <Chip
                      at={place(line, t)}
                      label={label}
                      color={gradient ? 'var(--orange)' : stroke}
                      small={compact}
                    />
                  )}
                </g>
              )
            })}
            {positions.map((row, l) =>
              row.map((p, j) => {
                const sel = { layer: l, row: j }
                const related =
                  (highlight.layer === l && highlight.row === j) ||
                  (highlight.layer === l + 1 && highlight.col === j)
                const chosen = path
                  ? path[l] === j
                  : related ||
                    (step?.op === 'inputs' && l === 0) ||
                    (step?.op === 'recheck' && step.layer === l)
                const nodeColor = colorFor(l, n)
                const color =
                  chosen && (back || path)
                    ? 'var(--orange)'
                    : chosen && phase === 'Loss'
                      ? 'var(--violet)'
                      : nodeColor
                const value = displayedValue(sim, l, j)
                const b = l ? visibleNet[l - 1].b[j] : 0
                const change = l ? b - net[l - 1].b[j] : 0
                const r = radius,
                  tiny = r < 18
                const name = nodeName(l, j, n)
                const shown = value == null ? '···' : fmt(value, tiny ? 1 : 2)
                const partial =
                  step?.op === 'accumulate' && related && !sim.state.selected
                    ? sum(net[l].w.slice(0, step.downstream! + 1).map((w, k) => w[j] * pass.grads[l].b[k]))
                    : undefined
                const derivative = back && related && !sim.state.selected && step?.op === 'derivative'
                const grad = derivative
                  ? pass.d[l - 1][j]
                  : (partial ?? (l ? pass.grads[l - 1].b[j] : pass.incoming[0][j]))
                const prefix = derivative ? 'f′ ' : partial != null ? 'Σ ' : l ? 'δ ' : '∂ '
                return (
                  <g
                    key={l + '-' + j}
                    transform={translate(p)}
                    {...hit(sel)}
                    className={'neuron ' + (chosen ? 'chosen' : '')}
                    style={{ '--node': color, opacity: path && !chosen ? 0.38 : 1 } as CSSProperties}
                    aria-label={layerName(l, n) + ' neuron ' + (j + 1)}
                  >
                    <circle
                      r={r + (chosen ? 7 : 2)}
                      fill={color}
                      opacity={chosen ? 0.24 : 0.09}
                      filter="url(#glow)"
                    />
                    {chosen && (
                      <circle
                        r={r + 6}
                        fill="none"
                        stroke={color}
                        strokeWidth="1.25"
                        opacity=".65"
                        strokeDasharray={step ? '4 3' : undefined}
                      />
                    )}
                    <circle r={r} fill="var(--base)" />
                    <circle
                      r={r}
                      fill={'url(#node' + l + ')'}
                      stroke={color}
                      strokeWidth={chosen ? 2.3 : 1.55}
                    />
                    <circle r={r - 3.5} fill="none" stroke={color} strokeWidth=".7" opacity=".24" />
                    <g textAnchor="middle" pointerEvents="none">
                      {(!tiny || !values) && (
                        <text
                          className="node-id"
                          fill={color}
                          fontSize={Math.min(r * 0.56, 21)}
                          y={values ? -r * 0.12 : r * 0.17}
                        >
                          {name}
                        </text>
                      )}
                      {values && (
                        <text
                          className="node-value"
                          fill="var(--bright)"
                          y={tiny ? r * 0.19 : r * 0.45}
                          fontSize={Math.min(r * 0.43, (r * 2.68) / shown.length, 16)}
                        >
                          {shown}
                        </text>
                      )}
                    </g>
                    {l > 0 && (
                      <motion.circle
                        cx={r * 0.73}
                        cy={-r * 0.69}
                        initial={false}
                        animate={{ r: Math.min(6, 2.4 + Math.abs(b) * 4) }}
                        transition={{ duration: 0.3 }}
                        stroke="var(--base)"
                        strokeWidth="1.3"
                        fill={change > 0 ? 'var(--up)' : change < 0 ? 'var(--down)' : nodeColor}
                      >
                        <title>Bias {fmt(b)}</title>
                      </motion.circle>
                    )}
                    {(gradients || (back && chosen)) && (r >= 25 || chosen) && (
                      <Chip
                        at={{ x: 0, y: r + 9 }}
                        label={prefix + fmt(grad, 3)}
                        color={derivative ? 'var(--magenta)' : 'var(--orange)'}
                        small
                      />
                    )}
                  </g>
                )
              }),
            )}
          </g>
        </svg>
      </div>
      {status && (
        <div className="status" style={{ '--track': flow } as CSSProperties}>
          <span className="status-dot" style={{ background: flow }} />
          {status}
          {step && (
            <input
              type="range"
              min={0}
              max={sim.steps.length - 1}
              aria-label="Mathematical step"
              title="Seek to any step"
              value={sim.state.index}
              style={{ '--fill': (sim.state.index / (sim.steps.length - 1)) * 100 + '%' } as CSSProperties}
              onChange={(e) => sim.dispatch({ type: 'seek', index: Number(e.target.value) })}
            />
          )}
          {step && (
            <span>
              {sim.state.index + 1} / {sim.steps.length}
            </span>
          )}
          {!step && sim.epoch > 0 && (
            <span className={diff > 0 ? 'warning' : 'positive'}>Δ loss {signed(diff)}</span>
          )}
        </div>
      )}
      <div className="canvas-footer">
        <div className="legend">
          {update ? (
            <>
              <span style={{ color: 'var(--up)' }}>
                <i />
                Increase
              </span>
              <span style={{ color: 'var(--down)' }}>
                <i />
                Decrease
              </span>
            </>
          ) : (
            <>
              <span>
                <i />
                Positive<span> weight</span>
              </span>
              <span>
                <i />
                Negative<span> weight</span>
              </span>
            </>
          )}
        </div>
        <div className="canvas-actions flex items-center">
          <IconButton
            label={path ? 'Exit gradient path' : 'Trace gradient path'}
            active={!!path}
            onClick={() => {
              sim.trace()
              onInspect()
            }}
          >
            <Waypoints />
          </IconButton>
          <DisplayOptions sim={sim} />
          <span className="bar" />
          <IconButton label="Zoom out" onClick={() => zoom(0.85)}>
            <Minus />
          </IconButton>
          <button
            className="zoom"
            title="Reset zoom and pan"
            onClick={() => setView({ x: 0, y: 0, scale: 1 })}
          >
            {Math.round(view.scale * 100)}%
          </button>
          <IconButton label="Zoom in" onClick={() => zoom(1 / 0.85)}>
            <Plus />
          </IconButton>
          <IconButton label="Fit network" onClick={() => setView({ x: 0, y: 0, scale: 1 })}>
            <Scan />
          </IconButton>
          <IconButton label={full ? 'Exit fullscreen' : 'Fullscreen visualization'} onClick={toggleFull}>
            {full ? <Minimize /> : <Maximize />}
          </IconButton>
        </div>
      </div>
    </div>
  )
}
