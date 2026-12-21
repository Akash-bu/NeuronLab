import { memo, useMemo, useState } from 'react'
import { Activity, ChartColumn, ChevronDown, ChevronUp, TriangleAlert } from 'lucide-react'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { parameters } from './engine'
import { colorFor, fmt, layerName } from './format'
import { IconButton } from './Controls'
import type { Sim } from './simulation'
import type { Frame } from './engine'

const axis = { fontSize: 10, fill: 'var(--muted)', fontFamily: 'var(--mono)' }
const tooltipStyle = {
  background: 'var(--raised)',
  border: '1px solid var(--line)',
  borderRadius: 7,
  fontSize: 11,
}
const margin = { top: 7, right: 11, bottom: 0, left: 0 }
const Trend = memo(function Trend({
  history,
  metric,
  sample,
  target,
}: {
  history: Frame[]
  metric: 'loss' | 'prediction'
  sample: number
  target: number
}) {
  const loss = metric === 'loss'
  const color = loss ? 'var(--mint)' : 'var(--violet)'
  const data = useMemo(() => {
    const stride = Math.ceil(history.length / 600)
    const points = []
    for (let i = 0; ; i = Math.min(history.length - 1, i + stride)) {
      const f = history[i]
      points.push({ epoch: i, value: loss ? f.loss : f.predictions[sample], target })
      if (i === history.length - 1) break
    }
    return points
  }, [history, loss, sample, target])
  const epoch = history.length - 1
  const ticks = Array.from(new Set([0, 1, 2, 3, 4].map((v) => Math.round((epoch * v) / 4))))
  const latest = data.at(-1)!.value
  return (
    <section className="chart">
      <h4>
        {loss ? 'Training loss' : 'Prediction'}
        {!loss && <small className="target-key">Target {fmt(target, 1)}</small>}
        <b style={{ color }}>{fmt(latest)}</b>
      </h4>
      <div className="plot">
        <ResponsiveContainer width="100%" height="100%" minHeight={65}>
          <AreaChart data={data} margin={margin}>
            <defs>
              <linearGradient id={metric} x1={0} x2={0} y1={0} y2={1}>
                <stop offset="0%" stopColor={color} stopOpacity=".33" />
                <stop offset="100%" stopColor={color} stopOpacity=".015" />
              </linearGradient>
            </defs>
            <CartesianGrid vertical={false} stroke="var(--line-strong)" strokeDasharray="3 4" />
            <XAxis
              dataKey="epoch"
              domain={[0, Math.max(1, epoch)]}
              type="number"
              ticks={ticks}
              tick={axis}
              axisLine={false}
              tickLine={false}
              height={21}
              tickMargin={7}
            />
            <YAxis
              width={33}
              domain={
                loss
                  ? [0, 'auto']
                  : [(min: number) => Math.min(0, min, target), (max: number) => Math.max(1, max, target)]
              }
              tick={axis}
              tickCount={4}
              axisLine={false}
              tickLine={false}
              tickFormatter={(x: number) => Number(x.toPrecision(2)).toString()}
            />
            {!loss && (
              <ReferenceLine y={target} stroke="var(--violet)" strokeOpacity={0.85} strokeDasharray="5 4" />
            )}
            <Tooltip
              contentStyle={tooltipStyle}
              formatter={(v) => [fmt(Number(v), 6), loss ? 'Loss' : 'Prediction']}
              labelFormatter={(v) => 'Epoch ' + v}
              isAnimationActive={false}
            />
            <Area
              dataKey="value"
              type="monotone"
              isAnimationActive={false}
              fill={'url(#' + metric + ')'}
              stroke={color}
              strokeWidth={2.2}
              dot={({ cx, cy, index }) => (
                <circle key={index} cx={cx} cy={cy} r={index === data.length - 1 ? 3.5 : 0} fill={color} />
              )}
              activeDot={{ r: 4 }}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
})
function Histogram({ values, title, color }: { values: number[]; title: string; color: string }) {
  const min = Math.min(...values),
    max = Math.max(...values),
    step = (max - min || 1) / 10
  const data = Array.from({ length: 10 }, (_, i) => ({ bin: fmt(min + i * step, 2), count: 0 }))
  values.forEach((v) => data[Math.min(9, Math.floor((v - min) / step))].count++)
  return (
    <section className="chart">
      <h4>
        {title}
        <b style={{ color }}>n = {values.length}</b>
      </h4>
      <div className="plot">
        <ResponsiveContainer width="100%" height="100%" minHeight={65}>
          <BarChart data={data} margin={margin}>
            <CartesianGrid vertical={false} stroke="var(--line)" strokeDasharray="3 3" />
            <XAxis dataKey="bin" axisLine={false} tickLine={false} tick={axis} height={22} />
            <YAxis allowDecimals={false} axisLine={false} tickLine={false} tick={axis} width={22} />
            <Tooltip
              cursor={{ fill: 'var(--line)' }}
              contentStyle={tooltipStyle}
              labelFormatter={(v) => 'From ' + v}
            />
            <Bar dataKey="count" fill={color} radius={[3, 3, 0, 0]} isAnimationActive={false} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}

export function Dashboard({ sim, collapsed, toggle }: { sim: Sim; collapsed: boolean; toggle: () => void }) {
  const { settings, net, epoch, history, current, pass } = sim
  const [distributions, setDistributions] = useState(false)
  const norms = current.norms
  const max = Math.max(...norms, 1e-14)
  const alert = norms.some((v) => v > 100) ? 'Exploding' : norms.some((v) => v < 1e-6) ? 'Vanishing' : null
  return (
    <footer className={'dashboard ' + (collapsed ? 'collapsed' : '')}>
      <div className="dashboard-bar">
        <button
          className={!distributions ? 'chosen' : ''}
          onClick={() => {
            setDistributions(false)
            if (collapsed) toggle()
          }}
        >
          <Activity />
          Training metrics
        </button>
        <button
          className={distributions ? 'chosen' : ''}
          onClick={() => {
            setDistributions(true)
            if (collapsed) toggle()
          }}
        >
          <ChartColumn />
          Distributions
        </button>
        <div className="metrics">
          <span>
            Epoch <b>{epoch}</b>
          </span>
          <i />
          <span>
            Learning rate <b>{settings.rate}</b>
          </span>
          <i />
          <span>
            Parameters <b>{parameters(net).length}</b>
          </span>
        </div>
        <IconButton label={collapsed ? 'Expand charts' : 'Collapse charts'} onClick={toggle}>
          {collapsed ? <ChevronUp /> : <ChevronDown />}
        </IconButton>
      </div>
      {!collapsed && (
        <div className="charts">
          {distributions ? (
            <>
              <Histogram
                values={net.flatMap((l) => l.w.flat())}
                title="Weight distribution"
                color="var(--blue)"
              />
              <Histogram
                values={pass.a.slice(1).flat()}
                title="Activation distribution"
                color="var(--violet)"
              />
            </>
          ) : (
            <>
              <Trend history={history} target={pass.t} metric="loss" sample={settings.sample} />
              <Trend history={history} target={pass.t} metric="prediction" sample={settings.sample} />
            </>
          )}
          <section className="chart gradient-chart">
            <h4 title="Euclidean norm of the mean weight and bias gradients per layer">
              Gradient magnitude
              {alert && (
                <small title="Layer norm below 0.000001 or above 100">
                  <TriangleAlert size={12} />
                  {alert}
                </small>
              )}
            </h4>
            <div className="gradient-list">
              {norms.map((v, i) => (
                <div key={i}>
                  <span>{layerName(i + 1, net.length)}</span>
                  <div className="meter">
                    <div style={{ width: (100 * v) / max + '%', background: colorFor(i + 1, net.length) }} />
                  </div>
                  <b>{fmt(v)}</b>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}
    </footer>
  )
}
