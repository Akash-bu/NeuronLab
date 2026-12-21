// Matrices are indexed [destination][source]. Layer 0 in a selection means inputs.
export type Activation = 'Tanh' | 'Sigmoid' | 'ReLU' | 'Linear'
export type Loss = 'Binary cross-entropy' | 'Mean squared error'
export type Sample = { x: number[]; t: number }
export type Layer = { w: number[][]; b: number[]; fn: Activation }
export type Network = Layer[]
export type Grad = Pick<Layer, 'w' | 'b'>
export type Dataset = 'Custom input' | 'XOR' | '3-bit parity'
export type Selection = { layer: number; row: number; col?: number }
export type Settings = { data: Dataset; sample: number; custom: Sample; rate: number; loss: Loss }
export const defaults: Settings = {
  data: 'Custom input',
  sample: 0,
  custom: { x: [0.5, -0.3, 0.8], t: 1 },
  rate: 0.1,
  loss: 'Binary cross-entropy',
}

export function samples(settings: Settings): Sample[] {
  if (settings.data === 'Custom input') return [settings.custom]
  return Array.from({ length: settings.data === 'XOR' ? 4 : 8 }, (_, i) => {
    const x = [(i >> 1) & 1, i & 1, (i >> 2) & 1]
    return { x, t: sum(x) % 2 }
  })
}

export const sum = (arr: number[]) => arr.reduce((a, b) => a + b, 0)
export const dot = (a: number[], b: number[]) => sum(a.map((x, i) => x * b[i]))

export function sigmoid(x: number) {
  const z = Math.exp(-Math.abs(x))
  return x < 0 ? z / (1 + z) : 1 / (1 + z)
}
export function activate(fn: Activation, x: number) {
  switch (fn) {
    case 'Tanh':
      return Math.tanh(x)
    case 'Sigmoid':
      return sigmoid(x)
    case 'ReLU':
      return Math.max(0, x)
    case 'Linear':
      return x
  }
}
export function derivative(fn: Activation, x: number) {
  switch (fn) {
    case 'Sigmoid':
      return sigmoid(x) * sigmoid(-x)
    case 'Tanh':
      return 1 - Math.tanh(x) ** 2
    case 'ReLU':
      return x > 0 ? 1 : 0
    case 'Linear':
      return 1
  }
}

export function forward(net: Network, sample: Sample, lossFn: Loss) {
  const a = [sample.x],
    s: number[][] = [],
    d: number[][] = []
  net.forEach(({ w, b, fn }, l) => {
    const z = w.map((row, i) => dot(row, a[l]) + b[i])
    s.push(z)
    a.push(z.map((v) => activate(fn, v)))
    d.push(z.map((v) => derivative(fn, v)))
  })
  const logit = s.at(-1)![0],
    y = a.at(-1)![0],
    t = sample.t
  const bce = lossFn === 'Binary cross-entropy'
  if (bce && net.at(-1)!.fn !== 'Sigmoid') throw new Error('BCE requires a sigmoid output')
  // Softplus form stays finite even when sigmoid rounds to exactly 0 or 1.
  const loss = bce ? Math.max(logit, 0) - t * logit + Math.log1p(Math.exp(-Math.abs(logit))) : (y - t) ** 2
  return { a, s, d, loss, y, t, logit }
}

export function evaluate(net: Network, sample: Sample, lossFn: Loss) {
  const f = forward(net, sample, lossFn)
  const { a, d, y, t, logit } = f
  const incoming: number[][] = [],
    grads: Grad[] = []
  const bce = lossFn === 'Binary cross-entropy'
  // Combine sigmoid and BCE for the output delta. Never multiply infinity by zero.
  const deltaOut = bce ? (1 - t) * sigmoid(logit) - t * sigmoid(-logit) : 2 * (y - t) * d.at(-1)![0]
  incoming[net.length] = [
    bce ? (t === 1 ? 0 : (1 - t) / sigmoid(-logit)) - (t === 0 ? 0 : t / sigmoid(logit)) : 2 * (y - t),
  ]
  for (let l = net.length - 1; l >= 0; l--) {
    const delta = l === net.length - 1 ? [deltaOut] : incoming[l + 1].map((v, j) => v * d[l][j])
    grads[l] = { b: delta, w: delta.map((v) => a[l].map((x) => v * x)) }
    incoming[l] = a[l].map((_, i) => sum(delta.map((v, j) => net[l].w[j][i] * v)))
  }
  return { ...f, incoming, grads }
}
export type Pass = ReturnType<typeof evaluate>

export function batch(net: Network, settings: Settings) {
  const passes = samples(settings).map((x) => evaluate(net, x, settings.loss))
  const mean = (fn: (p: Pass) => number) => sum(passes.map(fn)) / passes.length
  const grads = net.map(({ w, b }, l) => ({
    w: w.map((row, i) => row.map((_, j) => mean((p) => p.grads[l].w[i][j]))),
    b: b.map((_, i) => mean((p) => p.grads[l].b[i])),
  }))
  return { passes, grads, loss: mean((p) => p.loss) }
}
export type Batch = ReturnType<typeof batch>

export function update(net: Network, grads: Grad[], rate: number): Network {
  return net.map(({ w, b, fn }, l) => ({
    fn,
    w: w.map((row, i) => row.map((v, j) => v - rate * grads[l].w[i][j])),
    b: b.map((v, i) => v - rate * grads[l].b[i]),
  }))
}
export function getParam(net: Grad[], { layer, row, col }: Selection) {
  return col == null ? net[layer - 1].b[row] : net[layer - 1].w[row][col]
}
export function setParam(net: Network, { layer, row, col }: Selection, value: number) {
  const copy = structuredClone(net)
  if (col == null) copy[layer - 1].b[row] = value
  else copy[layer - 1].w[row][col] = value
  return copy
}
export function parameters(net: Network): Selection[] {
  return net.flatMap(({ w }, l) =>
    w.flatMap((r, row) => [...r.map((_, col) => ({ layer: l + 1, row, col })), { layer: l + 1, row }]),
  )
}
export function checkGradients(net: Network, settings: Settings, epsilon = 1e-5) {
  const { grads } = batch(net, settings)
  const data = samples(settings)
  const cost = (n: Network) => sum(data.map((x) => forward(n, x, settings.loss).loss)) / data.length
  return parameters(net).map((sel) => {
    const v = getParam(net, sel)
    const numeric =
      (cost(setParam(net, sel, v + epsilon)) - cost(setParam(net, sel, v - epsilon))) / (2 * epsilon)
    const analytical = getParam(grads, sel)
    return { sel, numeric, analytical, error: Math.abs(analytical - numeric) }
  })
}

export function seeded(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 4294967296
  }
}
export function initialize(sizes = [4, 3], random = Math.random, previous?: Network): Network {
  return [...sizes, 1].map((count, i) => {
    const inputs = i === 0 ? 3 : sizes[i - 1]
    const end = i === sizes.length
    const old = end ? previous?.at(-1) : previous?.slice(0, -1)[i]
    const limit = Math.sqrt(6 / (inputs + count))
    return {
      w: Array.from({ length: count }, (_, row) =>
        Array.from({ length: inputs }, (_, col) => old?.w[row]?.[col] ?? (2 * random() - 1) * limit),
      ),
      b: Array.from({ length: count }, (_, j) => old?.b[j] ?? (random() - 0.5) * 0.2),
      fn: old?.fn ?? (end ? 'Sigmoid' : 'Tanh'),
    }
  })
}
export const initialNetwork = () => initialize([4, 3], seeded(42))

export function frame(net: Network, settings: Settings) {
  const { passes, grads, loss } = batch(net, settings)
  if (!Number.isFinite(loss) || !grads.every((g) => [...g.b, ...g.w.flat()].every(Number.isFinite))) {
    throw new Error('Numbers exceeded the safe range. Try a smaller learning rate or reset the network.')
  }
  return {
    net,
    loss,
    predictions: passes.map((p) => p.y),
    norms: grads.map((g) => Math.hypot(...g.b, ...g.w.flat())),
  }
}
export type Frame = ReturnType<typeof frame>
export function train(net: Network, settings: Settings, epochs: number) {
  const history: Frame[] = []
  for (let i = 0; i < epochs; i++) {
    net = update(net, batch(net, settings).grads, settings.rate)
    history.push(frame(net, settings))
  }
  return history
}
