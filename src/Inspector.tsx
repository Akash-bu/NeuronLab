import { memo, useEffect, useRef, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import katex from 'katex'
import { motion } from 'framer-motion'
import { ArrowRight, ChevronDown, Crosshair, PanelRightClose, Pencil, Waypoints, X } from 'lucide-react'
import { activate, dot, getParam, sum } from './engine'
import type { Activation, Selection } from './engine'
import { colorFor, fmt, fullName, layerName, nodeName, paramName, signed } from './format'
import { IconButton, Numeric } from './Controls'
import type { Sim } from './simulation'

const MathLine = memo(function MathLine({ text }: { text: string }) {
  return (
    <div
      className="formula"
      dangerouslySetInnerHTML={{ __html: katex.renderToString(text, { throwOnError: false, strict: false }) }}
    />
  )
})
function formula(sim: Sim, text: string) {
  return sim.equations && sim.mode !== 'Beginner' ? <MathLine text={text} /> : null
}
function Stat({
  name,
  value,
  color,
  active,
}: {
  name: ReactNode
  value: ReactNode
  color?: string
  active?: boolean
}) {
  return (
    <div className={'stat ' + (active ? 'active-line' : '')}>
      <span>{name}</span>
      <b style={{ color }}>{value}</b>
    </div>
  )
}
function Detail({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="detail">
      <summary>
        {title}
        <ChevronDown size={15} />
      </summary>
      {children}
    </details>
  )
}
const gradColor = 'var(--orange)',
  resultColor = 'var(--mint)'
const fnTex = {
  Tanh: '\\tanh',
  Sigmoid: '\\sigma',
  ReLU: '\\operatorname{ReLU}',
  Linear: '\\operatorname{id}',
}
const derivativeTex = {
  Tanh: '1-\\tanh^2(s)',
  Sigmoid: '\\sigma(s)(1-\\sigma(s))',
  ReLU: '\\mathbf{1}_{s>0}',
  Linear: '1',
}
const num = (x: number) =>
  fmt(x)
    .replace(/e([+-]?\d+)/, '\\times 10^{$1}')
    .replace('∞', '\\infty')
    .replace('−', '-')
function Curve({ fn, s }: { fn: Activation; s: number }) {
  const scale = Math.max(3, Math.abs(s) * 1.15)
  const maxY = fn === 'ReLU' || fn === 'Linear' ? scale : 1.04
  const xy = (x: number) => [135 + (x / scale) * 132, 42 - (activate(fn, x) / maxY) * 36]
  const points = Array.from({ length: 121 }, (_, i) => xy((i / 60 - 1) * scale).join(',')).join(' ')
  const [x, y] = xy(s)
  return (
    <svg className="curve" role="img" aria-label={fn + ' activation at ' + fmt(s)} viewBox="0 0 270 84">
      <g stroke="var(--line-strong)" strokeWidth=".75">
        <path d="M0 42 H270 M135 1 V83" />
        <path d="M0 21H270 M0 63H270 M67 0V84 M202 0V84" strokeDasharray="2 4" opacity=".65" />
      </g>
      <polyline fill="none" stroke="var(--accent)" strokeWidth="2.2" strokeLinecap="round" points={points} />
      <path d={'M135 ' + y + ' H' + x + ' V42'} fill="none" stroke="var(--accent)" strokeDasharray="3 2" />
      <circle cx={x} cy={y} r={8} fill="var(--accent)" opacity=".19" />
      <circle cx={x} cy={y} r={4.3} fill="var(--accent)" stroke="var(--bright)" strokeWidth="1.25" />
    </svg>
  )
}

function Forward({ sim }: { sim: Sim }) {
  const {
    net,
    pass,
    highlight: { layer, row },
    step,
    mode,
  } = sim
  const l = layer - 1,
    { w, b, fn } = net[l]
  const inputs = pass.a[l],
    s = pass.s[l][row],
    a = pass.a[layer][row]
  const calculating = step && !sim.state.selected && step.op === 'multiply'
  return (
    <>
      <section>
        <h4>Weighted sum</h4>
        {mode === 'Beginner' && (
          <p>
            Each input gets a weight. Multiply them in pairs, add the products, then add a small offset called
            the bias.
          </p>
        )}
        {formula(
          sim,
          's_{' +
            (row + 1) +
            '}=\\sum_{i=1}^{' +
            inputs.length +
            '}w_{' +
            (row + 1) +
            'i}\\,a_i+b_{' +
            (row + 1) +
            '}',
        )}
        <div className="products">
          {inputs.map((v, i) => (
            <button
              className={calculating && step.col === i ? 'active-line' : ''}
              key={i}
              onClick={() => sim.select({ layer, row, col: i })}
              title={'Inspect ' + paramName({ layer, row, col: i })}
            >
              <span style={{ color: colorFor(l, net.length) }}>{nodeName(l, i, net.length)}</span>
              <b>{fmt(v, l ? 4 : 2)}</b>
              <span>×</span>
              <b>{fmt(w[row][i])}</b>
              <span>=</span>
              <b>{fmt(v * w[row][i])}</b>
            </button>
          ))}
          <div className={step?.op === 'bias' ? 'active-line' : ''}>
            <span>Bias</span>
            <b>{signed(b[row])}</b>
          </div>
        </div>
        <Stat
          name={calculating ? 'Running sum' : 'Total'}
          value={fmt(calculating ? dot(w[row].slice(0, step.col! + 1), inputs) : s)}
          color="var(--accent)"
        />
      </section>
      <section>
        <h4>
          Activation <span className="tag">{fn}</span>
        </h4>
        {mode === 'Beginner' && (
          <p>
            The {fn} function transforms the sum into a signal for{' '}
            {layer === net.length ? 'the prediction' : 'the next layer'}. The dot shows this neuron.
          </p>
        )}
        {formula(sim, 'a_{' + (row + 1) + '}=' + fnTex[fn] + '(' + num(s) + ')=' + num(a))}
        <Curve fn={fn} s={s} />
        <Stat name="Activated output" value={fmt(a)} color="var(--accent)" />
      </section>
    </>
  )
}

function Gradient({ sim }: { sim: Sim }) {
  const {
    net,
    pass,
    highlight: { layer, row },
    settings,
    step,
    mode,
  } = sim
  const l = layer - 1,
    output = layer === net.length,
    bce = settings.loss === 'Binary cross-entropy'
  const g = pass.incoming[layer][row]
  const incoming = net[layer]?.w.map((w, j) => w[row] * pass.grads[layer].b[j])
  const delta = layer ? pass.grads[l].b[row] : g
  const a = pass.a[layer][row]
  const act = net[l]?.fn
  const active = step?.op === 'accumulate' && !sim.state.selected
  return (
    <>
      <section>
        <h4>{output ? 'Loss derivative' : 'Incoming gradient'}</h4>
        {mode === 'Beginner' && (
          <p>
            {output
              ? 'The loss tells us how far the prediction missed. Its derivative tells us which direction to move.'
              : 'Every neuron in the next layer sends back its local gradient multiplied by the connecting weight. Add these signals together.'}
          </p>
        )}
        {output ? (
          <>
            {formula(
              sim,
              bce
                ? '\\frac{\\partial L}{\\partial \\hat y}=\\frac{1-t}{1-\\hat y}-\\frac{t}{\\hat y}'
                : '\\frac{\\partial L}{\\partial \\hat y}=2(\\hat y-t)',
            )}
            {bce && (a < 0.00005 || a > 0.99995)
              ? formula(
                  sim,
                  '\\frac{1-' +
                    num(pass.t) +
                    '}{\\sigma(-(' +
                    num(pass.logit) +
                    '))}-\\frac{' +
                    num(pass.t) +
                    '}{\\sigma(' +
                    num(pass.logit) +
                    ')}',
                )
              : formula(
                  sim,
                  bce
                    ? '\\frac{1-' +
                        num(pass.t) +
                        '}{1-' +
                        num(a) +
                        '}-\\frac{' +
                        num(pass.t) +
                        '}{' +
                        num(a) +
                        '}'
                    : '2(' + num(a) + '-' + num(pass.t) + ')',
                )}
          </>
        ) : (
          <>
            {formula(sim, '\\frac{\\partial L}{\\partial a_i}=\\sum_j w_{ji}\\delta_j')}
            {incoming.map((v, j) => (
              <Stat
                key={j}
                active={active && j === step.downstream}
                name={fmt(net[layer].w[j][row]) + ' × ' + fmt(pass.grads[layer].b[j])}
                value={fmt(v)}
              />
            ))}
            {active && (
              <Stat
                name="Running sum"
                value={fmt(sum(incoming.slice(0, step.downstream! + 1)))}
                color={gradColor}
              />
            )}
          </>
        )}
        <Stat name={layer ? 'Incoming gradient' : 'Input gradient'} value={fmt(g)} color={gradColor} />
        {!layer && (
          <p>The input stays fixed. Its gradient measures how sensitive the loss is to this input.</p>
        )}
      </section>
      {layer > 0 && (
        <>
          <section>
            <h4>Chain rule</h4>
            {mode === 'Beginner' && (
              <p>
                The activation determines how much signal can pass through. Multiply its slope by the incoming
                gradient to find the effect of this neuron's sum on the loss.
              </p>
            )}
            {formula(sim, "f'(s)=" + derivativeTex[act])}
            {formula(
              sim,
              "f'(" +
                num(pass.s[l][row]) +
                ')=' +
                (act === 'Tanh'
                  ? '1-(' + num(a) + ')^2'
                  : act === 'Sigmoid'
                    ? num(a) + '(1-' + num(a) + ')'
                    : num(pass.d[l][row])),
            )}
            <Stat
              name="Activation derivative"
              value={fmt(pass.d[l][row])}
              active={step?.op === 'derivative'}
            />
            {formula(
              sim,
              "\\delta=\\frac{\\partial L}{\\partial s}=\\frac{\\partial L}{\\partial a}\\,f'(s)",
            )}
            {output && bce && (
              <>
                {formula(sim, '\\delta=\\hat y-t=' + num(a) + '-' + num(pass.t))}
                <p>
                  Sigmoid and cross-entropy simplify together. We use this form to avoid division by zero.
                </p>
              </>
            )}
            {(!output || !bce || Number.isFinite(g)) && (
              <Stat
                name={fmt(g) + ' × ' + fmt(pass.d[l][row])}
                value={fmt(delta)}
                active={step?.op === 'delta'}
              />
            )}
            <Stat name="Local gradient" value={fmt(delta)} color={gradColor} />
          </section>
          <section>
            <h4>Parameter gradients</h4>
            {formula(sim, '\\nabla_W L=\\delta\\,a_{\\rm prev}^{\\mathsf T},\\quad\\nabla_b L=\\delta')}
            {pass.a[l].map((v, i) => (
              <Stat
                key={i}
                name={paramName({ layer, row, col: i }) + ' · ' + fmt(delta) + ' × ' + fmt(v)}
                value={fmt(pass.grads[l].w[row][i])}
                active={step?.op === 'weight' && step.col === i}
              />
            ))}
            <Stat name="Bias gradient" value={fmt(delta)} active={step?.op === 'db'} />
          </section>
          <section>
            <h4>Passed to previous layer</h4>
            {net[l].w[row].map((v, i) => (
              <Stat
                key={i}
                name={nodeName(l, i, net.length) + ' · ' + fmt(delta) + ' × ' + fmt(v)}
                value={fmt(delta * v)}
              />
            ))}
          </section>
        </>
      )}
    </>
  )
}
function ParameterHistory({ sim, sel }: { sim: Sim; sel: Selection }) {
  const [offset, setOffset] = useState(0)
  const end = sim.history.length - offset
  const from = Math.max(0, end - 25)
  return (
    <Detail title="Parameter history">
      {sim.history.length > 25 && (
        <div className="flex items-center justify-between">
          <button className="history-nav" disabled={from === 0} onClick={() => setOffset(offset + 25)}>
            ← Older
          </button>
          <button className="history-nav" disabled={offset === 0} onClick={() => setOffset(offset - 25)}>
            Newer →
          </button>
        </div>
      )}
      {sim.history.slice(from, end).map((frame, i) => (
        <Stat key={i} name={'Epoch ' + (from + i)} value={fmt(getParam(frame.net, sel), 6)} />
      ))}
    </Detail>
  )
}
function Update({ sim, sel }: { sim: Sim; sel: Selection }) {
  const { settings, net, batchNow, nextNet, visibleNet } = sim
  const w = sel.col == null ? 'b' : 'w'
  const v = getParam(net, sel),
    g = getParam(batchNow.grads, sel),
    updated = getParam(nextNet, sel)
  const change = -settings.rate * g
  const done =
    visibleNet !== net &&
    sim.steps
      .slice(0, sim.state.index + 1)
      .some((s) => s.op === 'change' && s.layer === sel.layer && s.row === sel.row && s.col === sel.col)
  const color = change > 0 ? 'var(--up)' : change < 0 ? 'var(--down)' : 'var(--muted)'
  return (
    <section>
      <h4>
        {done ? 'Applied' : 'Proposed'} update <span className="tag">{paramName(sel)}</span>
      </h4>
      {sim.mode === 'Beginner' && (
        <p>Move against the gradient. The learning rate controls how large a step to take.</p>
      )}
      {formula(sim, w + '_{\\rm new}=' + w + '_{\\rm old}-\\eta\\,\\frac{\\partial L}{\\partial ' + w + '}')}
      {batchNow.passes.length > 1 && (
        <Detail title="Mean sample gradient">
          {batchNow.passes.map((p, i) => (
            <Stat key={i} name={'Sample ' + (i + 1)} value={fmt(getParam(p.grads, sel))} />
          ))}
          {formula(
            sim,
            '\\bar g=\\frac{' +
              num(g * batchNow.passes.length) +
              '}{' +
              batchNow.passes.length +
              '}=' +
              num(g),
          )}
        </Detail>
      )}
      <Stat name="Previous value" value={fmt(v)} />
      <Stat name="Gradient" value={fmt(g)} color={gradColor} />
      <Stat name="Learning rate" value={settings.rate} />
      {formula(sim, num(v) + '-' + settings.rate + '\\times(' + num(g) + ')')}
      <Stat name="Change" value={signed(change, 6)} color={color} />
      <Stat name="New value" value={fmt(updated, 6)} color={color} />
      <ParameterHistory sim={sim} sel={sel} key={sim.epoch + '-' + sel.layer + '-' + paramName(sel)} />
    </section>
  )
}

function LossPanel({ sim }: { sim: Sim }) {
  const {
    pass: { y, t, loss, logit },
    settings,
    batchNow,
  } = sim
  const bce = settings.loss === 'Binary cross-entropy'
  const min = Math.min(0, y),
    max = Math.max(1, y)
  return (
    <section className="loss-panel">
      <h4>{settings.loss}</h4>
      {[y, t].map((v, i) => (
        <div key={i} style={{ '--value-color': i ? 'var(--violet)' : resultColor } as CSSProperties}>
          <Stat name={i ? 'Target' : 'Prediction'} value={fmt(v)} color="var(--value-color)" />
          <div className="meter">
            <motion.div initial={{ width: 0 }} animate={{ width: ((v - min) / (max - min)) * 100 + '%' }} />
          </div>
        </div>
      ))}
      {formula(sim, bce ? 'L=-[t\\ln\\hat y+(1-t)\\ln(1-\\hat y)]' : 'L=(\\hat y-t)^2')}
      {bce && (y < 0.00005 || y > 0.99995) ? (
        <>
          <p>Near zero or one, compute the loss directly from the logit to keep it numerically stable.</p>
          {formula(sim, 'L=\\max(s,0)-ts+\\ln(1+e^{-|s|})')}
          {formula(
            sim,
            'L=' +
              num(Math.max(logit, 0)) +
              '-' +
              num(t) +
              '(' +
              num(logit) +
              ')+\\ln(1+e^{-' +
              num(Math.abs(logit)) +
              '})',
          )}
          <Stat name="Logit" value={fmt(logit)} />
        </>
      ) : (
        formula(
          sim,
          bce
            ? '\\begin{aligned}L=-[&' +
                num(t) +
                '\\ln(' +
                num(y) +
                ')\\\\&+(1-' +
                num(t) +
                ')\\\\&\\cdot\\ln(1-' +
                num(y) +
                ')]\\end{aligned}'
            : 'L=(' + num(y) + '-' + num(t) + ')^2',
        )
      )}
      <motion.div key={sim.step?.op} initial={{ opacity: 0, y: 5 }} animate={{ opacity: 1, y: 0 }}>
        <Stat name="Sample loss" value={fmt(loss, 6)} color="var(--violet)" />
      </motion.div>
      {batchNow.passes.length > 1 && <Stat name="Mean loss" value={fmt(batchNow.loss, 6)} />}
      <p>
        {bce
          ? t === 0 || t === 1
            ? 'The model gives the correct class ' +
              fmt(100 * (t ? y : 1 - y), 2) +
              '% probability. Taking its negative logarithm penalizes confident mistakes more strongly.'
            : 'The target blends the penalties for both classes. Each log term is weighted by its target probability.'
          : 'Squaring the difference makes both overestimates and underestimates count toward the loss.'}
      </p>
    </section>
  )
}
function Comparison({ sim, preview = false }: { sim: Sim; preview?: boolean }) {
  const before = preview ? sim.current.loss : sim.history[sim.epoch - 1]?.loss
  const after = preview ? sim.after.loss : sim.current.loss
  if (before === undefined) return null
  return (
    <section>
      <h4>{preview ? 'New forward pass' : 'Epoch ' + sim.epoch + ' results'}</h4>
      <Stat name="Previous loss" value={fmt(before, 6)} />
      <Stat name="New loss" value={fmt(after, 6)} />
      <Stat
        name={after > before ? 'Loss increased' : after < before ? 'Loss decreased' : 'No change'}
        value={signed(after - before, 6)}
        color={after > before ? 'var(--orange)' : resultColor}
      />
    </section>
  )
}
function Connection({ sim }: { sim: Sim }) {
  const { highlight: sel, net, pass } = sim
  const { layer, row, col } = sel,
    l = layer - 1
  const w = getParam(net, sel),
    input = pass.a[l][col!],
    delta = pass.grads[l].b[row]
  return (
    <section>
      <h4>
        Connection <span className="tag">{paramName(sel)}</span>
      </h4>
      <Stat name="Current weight" value={fmt(getParam(sim.visibleNet, sel), 6)} />
      {sim.visibleNet !== net && <Stat name="Weight at forward pass" value={fmt(w, 6)} />}
      <Stat name="Source activation" value={fmt(input)} />
      {formula(sim, 'a_i w_{ji}=' + num(input) + '\\times (' + num(w) + ')')}
      <Stat name="Forward contribution" value={fmt(w * input)} color="var(--cyan)" />
      {formula(
        sim,
        '\\frac{\\partial L}{\\partial w_{ji}}=\\delta_j a_i=' + num(delta) + '\\times (' + num(input) + ')',
      )}
      <Stat name="Weight gradient" value={fmt(getParam(pass.grads, sel))} color={gradColor} />
      {formula(sim, '\\delta_j w_{ji}=' + num(delta) + '\\times (' + num(w) + ')')}
      <Stat name="Gradient to source" value={fmt(delta * w)} color={gradColor} />
    </section>
  )
}
function PathPanel({ sim }: { sim: Sim }) {
  const { pass, net, path } = sim
  if (!path) return null
  let term = pass.grads.at(-1)!.b[0]
  return (
    <section className="path-panel">
      <h4>
        Gradient path{' '}
        <IconButton label="Close gradient path" onClick={sim.trace}>
          <X />
        </IconButton>
      </h4>
      <p>
        Choose one neuron per layer. Follow this term from the output to the input. Adding all paths to this
        input gives its full gradient.
      </p>
      <Stat name="Output delta" value={fmt(term, 6)} />
      {net
        .map((_, i) => net.length - 1 - i)
        .map((l) => {
          const w = net[l].w[path[l + 1]][path[l]]
          const d = l ? pass.d[l - 1][path[l]] : 1
          const old = term
          term *= w * d
          return (
            <div key={l}>
              <Stat name={'To ' + fullName(l, path[l], net.length)} value={fmt(term, 6)} color={gradColor} />
              {formula(sim, num(old) + '\\times(' + num(w) + ')' + (l ? '\\times' + num(d) : ''))}
            </div>
          )
        })}
      <Stat name="This path" value={fmt(term, 6)} color={gradColor} />
      <Stat name="All paths" value={fmt(pass.incoming[0][path[0]], 6)} />
    </section>
  )
}
function Matrix({ title, data, row, col }: { title: string; data: number[][]; row?: number; col?: number }) {
  return (
    <div className="matrix">
      <Stat name={title} value={data.length + ' × ' + data[0].length} />
      <div className="matrix-scroll">
        <div className="matrix-rows">
          {data.map((r, j) => (
            <div key={j} className={j === row ? 'marked' : ''}>
              {r.map((v, i) => (
                <span key={i} title={String(v)} className={i === col ? 'marked' : ''}>
                  {fmt(v, 3)}
                </span>
              ))}
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
function Matrices({ sim }: { sim: Sim }) {
  const {
    highlight: { layer, row, col },
    phase,
  } = sim
  const recheck = sim.step?.op === 'recheck'
  const pass = recheck ? sim.after.passes[sim.settings.sample] : sim.pass
  const net = recheck ? sim.nextNet : sim.net
  const l = Math.max(0, layer - 1),
    r = layer ? row : undefined,
    c = layer ? col : row
  const vector = (v: number[]) => v.map((q) => [q])
  const activeColumn = sim.step?.op === 'accumulate' ? sim.step.downstream : undefined
  const forward = (
    <>
      {formula(sim, 's=W a_{\\rm prev}+b,\\quad a=f(s)')}
      <Matrix title="Previous activations" data={vector(pass.a[l])} row={c} />
      <Matrix title="Weights" data={net[l].w} row={r} col={c} />
      <Matrix title="Biases" data={vector(net[l].b)} row={r} />
      <Matrix title="Weighted sums" data={vector(pass.s[l])} row={r} />
      <Matrix title={net[l].fn + ' activations'} data={vector(pass.a[l + 1])} row={r} />
    </>
  )
  const backward = (
    <>
      {formula(
        sim,
        layer === net.length
          ? '\\delta_{\\rm out}=\\partial L/\\partial s_{\\rm out}'
          : layer === 0
            ? '\\nabla_x L=W_1^{\\mathsf T}\\delta_1'
            : "\\delta=(W_{\\rm next}^{\\mathsf T}\\delta_{\\rm next})\\odot f'(s)",
      )}
      {net[layer] && (
        <>
          <Matrix title="Downstream weights" data={net[layer].w} row={activeColumn} col={row} />
          <Matrix title="Downstream deltas" data={vector(pass.grads[layer].b)} row={activeColumn} />
        </>
      )}
      <Matrix title="Incoming gradient" data={vector(pass.incoming[layer])} row={row} />
      {layer > 0 && (
        <>
          <Matrix title="Activation derivatives" data={vector(pass.d[l])} row={r} />
          <Matrix title="Deltas / bias gradients" data={vector(pass.grads[l].b)} row={r} />
          {formula(sim, '\\nabla_W L=\\delta\\,a_{\\rm prev}^{\\mathsf T}')}
          <Matrix title="Weight gradients" data={pass.grads[l].w} row={r} col={c} />
        </>
      )}
    </>
  )
  return (
    <section>
      <h4>Layer {l + 1} tensors</h4>
      {phase === 'Update' && !recheck && (
        <>
          {formula(sim, 'W_{\\rm new}=W-\\eta\\nabla_W L')}
          <Matrix title="Mean gradients" data={sim.batchNow.grads[l].w} row={r} col={c} />
          <Matrix title="Updated weights" data={sim.visibleNet[l].w} row={r} col={c} />
          <Matrix title="Updated biases" data={vector(sim.visibleNet[l].b)} row={r} />
        </>
      )}
      {phase === 'Backward pass' ? (
        <>
          {backward}
          {forward}
        </>
      ) : (
        <>
          {forward}
          {backward}
        </>
      )}
    </section>
  )
}

function EditParameters({ sim, close }: { sim: Sim; close: () => void }) {
  const {
    highlight: { layer, row, col },
    net,
  } = sim
  const entries: Selection[] =
    col == null
      ? [...net[layer - 1].w[row].map((_, i) => ({ layer, row, col: i })), { layer, row }]
      : [{ layer, row, col }]
  return (
    <section className="editing">
      <h4>
        Edit parameters{' '}
        <IconButton label="Finish editing" onClick={close}>
          <X />
        </IconButton>
      </h4>
      <p>Press Enter or leave the field to apply. Changes start a new history at epoch zero.</p>
      {entries.map((sel) => (
        <div key={paramName(sel)} className="setting-row">
          {sel.col == null ? 'Bias' : 'Weight from ' + nodeName(layer - 1, sel.col, net.length)}
          <Numeric
            label={'Edit ' + paramName(sel)}
            min={-1000}
            max={1000}
            digits={6}
            value={getParam(net, sel)}
            onValue={(v) => sim.edit(sel, v)}
          />
        </div>
      ))}
    </section>
  )
}

export function Inspector({ sim, close }: { sim: Sim; close: () => void }) {
  const { net, highlight, step, state, phase, mode, pass } = sim
  const { layer, row, col } = highlight,
    n = net.length
  const [edit, setEdit] = useState(false)
  const scroll = useRef<HTMLDivElement>(null)
  const edge = !!state.selected && col != null
  const focus = state.selected == null
  const back = phase === 'Backward pass'
  const loss = phase === 'Loss' && focus
  const updating = phase === 'Update' && layer > 0
  const name = nodeName(layer, row, n)
  const key = [layer, row, edge, edge ? col : '', phase, mode, !!sim.path].join(':')
  useEffect(() => {
    if (scroll.current) scroll.current.scrollTop = 0
    setEdit(false)
  }, [key])
  const style = {
    '--accent': back ? 'var(--orange)' : loss ? 'var(--violet)' : colorFor(layer, n),
  } as CSSProperties
  const info = layer === n ? 'Output layer' : layer === 0 ? 'Input layer' : 'Hidden layer ' + layer
  const topUpdate = updating && step?.op !== 'recheck'
  const completed = focus && state.completed && !step
  return (
    <aside className="inspector panel" style={style}>
      <div className="panel-title">
        <Crosshair />
        <h2>Inspector</h2>
        <IconButton label="Hide inspector" onClick={close}>
          <PanelRightClose />
        </IconButton>
      </div>
      <div className="panel-scroll" ref={scroll}>
        <div className="identity">
          <div className="avatar">{edge ? <ArrowRight /> : name}</div>
          <div className="grow">
            <h2>
              {edge
                ? fullName(layer - 1, col!, n) + ' → ' + fullName(layer, row, n)
                : loss
                  ? 'Loss'
                  : layer === 0
                    ? 'Input ' + name
                    : layer === n
                      ? 'Output neuron'
                      : 'Neuron ' + (row + 1)}
            </h2>
            <div className="subtext">{edge ? 'Connection into ' + layerName(layer, n) : info}</div>
          </div>
          {layer > 0 && !loss && (
            <IconButton
              label="Edit weights and bias"
              active={edit}
              onClick={() => {
                sim.dispatch({ type: 'pause' })
                setEdit(!edit)
              }}
            >
              <Pencil />
            </IconButton>
          )}
        </div>
        {edit && layer > 0 && <EditParameters sim={sim} close={() => setEdit(false)} />}
        {sim.path && <PathPanel sim={sim} />}
        {completed && <Comparison sim={sim} />}
        {step && focus && (
          <div
            className="step-explain"
            style={{ '--flow': back ? gradColor : 'var(--accent)' } as CSSProperties}
          >
            {step.title}
            {step.op === 'weight' && (
              <Stat
                name={paramName(step)}
                value={
                  fmt(pass.grads[layer - 1].b[row]) +
                  ' × ' +
                  fmt(pass.a[layer - 1][step.col!]) +
                  ' = ' +
                  fmt(getParam(pass.grads, step))
                }
                color="var(--magenta)"
              />
            )}
            {step.op === 'derivative' && (
              <Stat
                name={'Slope of ' + net[layer - 1].fn}
                value={fmt(pass.d[layer - 1][row])}
                color="var(--magenta)"
              />
            )}
            {step.op === 'delta' && (
              <Stat name="Local gradient" value={fmt(pass.grads[layer - 1].b[row])} color={gradColor} />
            )}
            {step.op === 'db' && (
              <Stat name="Bias gradient = local gradient" value={fmt(pass.grads[layer - 1].b[row])} />
            )}
            {step.op === 'activate' && (
              <Stat
                name={net[layer - 1].fn + '(' + fmt(pass.s[layer - 1][row]) + ')'}
                value={fmt(pass.a[layer][row])}
              />
            )}
            {step.op === 'bias' && (
              <Stat
                name={fmt(dot(net[layer - 1].w[row], pass.a[layer - 1])) + ' + ' + fmt(net[layer - 1].b[row])}
                value={fmt(pass.s[layer - 1][row])}
              />
            )}
            {step.op === 'recheck' &&
              sim.after.passes[sim.settings.sample].a[layer].map((v, i) => (
                <Stat key={i} name={nodeName(layer, i, n)} value={fmt(pass.a[layer][i]) + ' → ' + fmt(v)} />
              ))}
          </div>
        )}
        {loss && <LossPanel sim={sim} />}
        {step?.op === 'recheck' && focus && layer === n && <Comparison sim={sim} preview />}
        {step?.op === 'recheck' && !focus && (
          <p className="px-4">
            Values below explain the pass that supplied the update. The canvas shows the new forward pass.
          </p>
        )}
        {mode === 'Matrix' && <Matrices sim={sim} />}
        {topUpdate && <Update sim={sim} sel={highlight} />}
        {edge ? (
          <>
            <Connection sim={sim} />
            {!topUpdate && <Update sim={sim} sel={highlight} />}
            <button className="text-button" onClick={() => sim.select({ layer, row })}>
              Inspect destination neuron <ArrowRight size={14} />
            </button>
          </>
        ) : layer === 0 ? (
          <>
            <section>
              <Stat name="Input value" value={fmt(pass.a[0][row])} color="var(--cyan)" />
              {mode === 'Beginner' && (
                <p>
                  Inputs are the numbers we give to the network. Follow each connection to see how its weight
                  changes the signal.
                </p>
              )}
            </section>
            <Gradient sim={sim} />
          </>
        ) : (
          <>
            {back && <Gradient sim={sim} />}
            {!loss && !topUpdate && step?.op !== 'recheck' && <Forward sim={sim} />}
            {!back && (
              <Detail title="Backpropagation">
                <Gradient sim={sim} />
              </Detail>
            )}
            {!topUpdate && (
              <Detail title="Bias update">
                <Update sim={sim} sel={{ layer, row }} />
              </Detail>
            )}
            {layer === n && !loss && (
              <Detail title="Calculate loss">
                <LossPanel sim={sim} />
              </Detail>
            )}
          </>
        )}
        <button className="outline-button trace" onClick={sim.trace}>
          <Waypoints />
          {sim.path ? 'Exit gradient path' : 'Trace gradient path'}
        </button>
      </div>
    </aside>
  )
}
