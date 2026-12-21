import { describe, expect, it } from 'vitest'
import {
  batch,
  checkGradients,
  defaults,
  evaluate,
  forward,
  frame,
  initialNetwork,
  initialize,
  parameters,
  seeded,
  train,
  update,
} from '../src/engine'
import type { Activation, Network, Settings } from '../src/engine'
import { reduce, start, timeline } from '../src/simulation'

describe('scalar operations', () => {
  it('computes a known two-layer example by hand', () => {
    const net: Network = [
      {
        w: [
          [1, -2, 3],
          [-1, 1, 1],
        ],
        b: [0.5, -1],
        fn: 'Linear',
      },
      { w: [[2, -3]], b: [-7], fn: 'Sigmoid' },
    ]
    const p = evaluate(net, { x: [1, 2, 2], t: 1 }, defaults.loss)
    expect(p.a[1]).toEqual([3.5, 2])
    expect(p.logit).toBe(-6)
    expect(p.loss).toBeCloseTo(Math.log(1 + Math.exp(6)), 12)
    expect(p.incoming[0][1]).toBeCloseTo(-7 * (p.y - 1), 12)
    expect(p.grads[0].w[1][2]).toBeCloseTo(-6 * (p.y - 1), 12)
  })
  it('handles sigmoid saturation in both directions', () => {
    for (const sign of [-1, 1])
      for (const t of [0, 1]) {
        const net: Network = [{ w: [[0, 0, 0]], b: [1000 * sign], fn: 'Sigmoid' }]
        const p = evaluate(net, { x: [1, 1, 1], t }, defaults.loss)
        expect(p.loss).toBe(Math.abs(p.y - t) * 1000)
        expect(p.grads[0].b[0]).toBeCloseTo(p.y - t)
      }
  })
  it('counts all 27 weights and 8 biases', () => expect(parameters(initialNetwork())).toHaveLength(35))
})

describe('finite differences', () => {
  const activations: Activation[] = ['Sigmoid', 'Tanh', 'Linear', 'ReLU']
  for (const fn of activations)
    for (const data of ['Custom input', 'XOR', '3-bit parity'] as const) {
      it('matches every gradient for ' + fn + ' on ' + data, () => {
        const net = initialize([3, 5, 2], seeded(901))
        net[0].fn = fn
        const settings: Settings = { ...defaults, data }
        const errors = () => checkGradients(net, settings).map((v) => v.error)
        expect(Math.max(...errors())).toBeLessThan(1e-8)
        net.at(-1)!.fn = fn
        settings.loss = 'Mean squared error'
        expect(Math.max(...errors())).toBeLessThan(1e-8)
      })
    }
  it('gives the correct derivative for each input', () => {
    const net = initialNetwork(),
      p = evaluate(net, defaults.custom, defaults.loss)
    defaults.custom.x.forEach((_, i) => {
      const cost = (h: number) =>
        forward(net, { x: defaults.custom.x.map((v, j) => v + (i === j ? h : 0)), t: 1 }, defaults.loss).loss
      expect(p.incoming[0][i]).toBeCloseTo((cost(1e-5) - cost(-1e-5)) / 2e-5, 8)
    })
  })
})

describe('training and replay', () => {
  it('updates from frozen gradients without modifying the inputs or weights', () => {
    const net = initialNetwork(),
      saved = structuredClone(net),
      x = [...defaults.custom.x]
    const b = batch(net, defaults)
    const next = update(net, b.grads, defaults.rate)
    expect(next[1].w[0][0]).toBe(net[1].w[0][0] - defaults.rate * b.grads[1].w[0][0])
    expect(defaults.custom.x).toEqual(x)
    expect(net).toEqual(saved)
  })
  it('records an increase in cost when a step overshoots', () => {
    const net: Network = [{ w: [[1, 0, 0]], b: [0], fn: 'Linear' }]
    const settings: Settings = { ...defaults, loss: 'Mean squared error', rate: 2 }
    expect(train(net, settings, 1)[0].loss).toBeGreaterThan(frame(net, settings).loss)
  })
  it('fits both datasets', () => {
    for (const data of ['XOR', '3-bit parity'] as const) {
      expect(train(initialNetwork(), { ...defaults, data, rate: 0.5 }, 1000).at(-1)!.loss).toBeLessThan(0.01)
    }
  })
  it('steps back across epoch boundaries and replays identically', () => {
    const a = start(initialNetwork(), defaults, 1),
      b = reduce(a, { type: 'prev' })
    expect(b.history.length).toBe(1)
    expect(b.index).toBe(timeline(initialNetwork()).length - 1)
    expect(reduce(b, { type: 'next' }).history).toEqual(a.history)
    let stepper = start(initialNetwork(), defaults, 0)
    for (let i = 0; i <= timeline(initialNetwork()).length; i++) stepper = reduce(stepper, { type: 'next' })
    expect(stepper.history).toEqual(a.history)
    expect(reduce(stepper, { type: 'reset' }).history[0].net).toEqual(initialNetwork())
  })
})
