import type { Selection } from './engine'

export function fmt(x: number, digits = 4) {
  if (!Number.isFinite(x)) return Number.isNaN(x) ? '—' : x < 0 ? '−∞' : '∞'
  const a = Math.abs(x)
  if (a >= 1e4 || (a > 0 && a < 0.5 * 10 ** -digits)) return x.toExponential(1)
  return x.toFixed(digits)
}
export const signed = (v: number, d = 4) => (v > 0 ? '+' : '') + fmt(v, d)
export const sub = (i: number) => '₀₁₂₃₄₅₆₇₈₉'[i]
export const inputNames = ['x', 'y', 'z']
export const layerName = (l: number, n: number) => (l === 0 ? 'Input' : l === n ? 'Output' : 'Hidden ' + l)
export const nodeName = (l: number, j: number, n: number) =>
  l === 0 ? inputNames[j] : l === n ? 'ŷ' : 'h' + sub(j + 1)
export const fullName = (l: number, j: number, n: number) =>
  l > 0 && l < n ? 'H' + l + '·' + (j + 1) : nodeName(l, j, n)
export const paramName = ({ row, col }: Selection) =>
  col == null ? 'b' + sub(row + 1) : 'w' + sub(row + 1) + sub(col + 1)
export const colorFor = (l: number, n: number) =>
  l === 0 ? 'var(--cyan)' : l === n ? 'var(--mint)' : l % 2 ? 'var(--blue)' : 'var(--violet)'
