import type { Phase, Sim } from './simulation'

export type Scene = Phase | 'Exploring' | 'Training' | 'Paused'

export function sceneFor(sim: Sim): Scene {
  if (sim.run === 'train') return 'Training'
  if (sim.run) return sim.phase
  if (sim.state.resume && !sim.state.selected && !sim.path) return 'Paused'
  return 'Exploring'
}

// Each voicing contains a bass note and six higher notes in MIDI numbers.
// The same harmonic palette lets the score change direction between phases.
const voicings = [
  [38, 57, 62, 64, 66, 69, 76], // D add9
  [35, 54, 57, 62, 66, 69, 74], // B minor 7
  [43, 54, 57, 59, 62, 66, 69], // G major 9
  [45, 52, 57, 59, 62, 64, 69], // A sus4 add9
]

// Eight subdivisions per bar. Zero leaves space for the previous note to ring.
const parts = {
  Exploring: { bpm: 60, chords: [0, 1, 2, 3], keys: [3, 0, 0, 5, 0, 0, 0, 0] },
  'Forward pass': { bpm: 80, chords: [0, 2, 1, 3], keys: [1, 0, 2, 3, 0, 4, 5, 0] },
  Loss: { bpm: 60, chords: [3, 1, 3, 2], keys: [5, 4, 0, 0, 2, 0, 0, 0] },
  'Backward pass': { bpm: 76, chords: [1, 3, 2, 0], keys: [5, 0, 4, 3, 0, 2, 1, 0] },
  Update: { bpm: 88, chords: [2, 3, 0, 0], keys: [2, 4, 0, 5, 3, 0, 4, 0] },
  Training: { bpm: 96, chords: [0, 1, 2, 3], keys: [1, 3, 2, 5, 1, 3, 2, 4] },
}

// The pitch of a signal rises with its layer. Batches produce one ending cue,
// even when the trainer processes many epochs per frame.
const layerNotes = [57, 62, 64, 66, 69, 71, 74]
export function actionNotes(before: Sim, now: Sim): number[] {
  const { state, run, step, epoch } = now
  if (state.error && !before.state.error) return [57, 52]
  if (run === 'train') return []
  if (epoch > before.epoch && state.completed && !run) {
    const change = now.current.loss - before.current.loss
    return change < 0 ? [62, 66, 69] : change > 0 ? [69, 66, 62] : [62, 62]
  }
  if (now.path && !before.path) return layerNotes.slice(0, now.net.length + 1).reverse()
  if (state.selected && state.selected !== before.state.selected) {
    const { layer, col } = state.selected
    return col == null ? [layerNotes[layer]] : [layerNotes[layer - 1], layerNotes[layer]]
  }
  if (now.settings !== before.settings || (epoch === 0 && now.history !== before.history)) {
    return now.net === before.net ? [64] : [57, 62]
  }
  if (step && step !== before.step) {
    if (!run || step.op === 'activate' || step.op === 'delta' || step.op === 'recheck') {
      return [layerNotes[step.layer]]
    }
    if (step.op === 'loss') return [71, 69]
  }
  if (
    now.mode !== before.mode ||
    now.gradients !== before.gradients ||
    now.values !== before.values ||
    now.equations !== before.equations ||
    now.speed !== before.speed ||
    now.path !== before.path
  ) {
    return [69]
  }
  return []
}

export class Soundtrack {
  private master: GainNode
  private mix: GainNode
  private music: GainNode
  private keys: PeriodicWave
  private scene: Scene = 'Paused'
  private timer?: number
  private nextTime = 0
  private pulse = 0
  private speed = 1
  private nextCue = 0

  constructor(private context: AudioContext) {
    this.master = context.createGain()
    this.master.gain.value = 0
    this.master.connect(context.destination)
    this.mix = context.createGain()
    this.mix.connect(this.master)
    this.music = context.createGain()
    this.keys = context.createPeriodicWave([0, 0, 0, 0, 0], [0, 1, 0.29, 0.09, 0.04])

    // A short stereo room tail softens the keys. Generate it only on opt-in.
    const impulse = context.createBuffer(2, Math.floor(context.sampleRate * 1.6), context.sampleRate)
    for (let channel = 0; channel < 2; channel++) {
      const samples = impulse.getChannelData(channel)
      for (let i = 0; i < samples.length; i++) {
        samples[i] = (2 * Math.random() - 1) * (1 - i / samples.length) ** 3
      }
    }
    const room = context.createConvolver()
    room.buffer = impulse
    const wet = context.createGain()
    wet.gain.value = 0.22
    this.mix.connect(room).connect(wet).connect(this.master)
  }

  private voice(
    bus: GainNode,
    note: number,
    when: number,
    length: number,
    level: number,
    pan: number,
    pad = false,
  ) {
    const osc = this.context.createOscillator()
    const envelope = this.context.createGain()
    const stereo = this.context.createStereoPanner()
    stereo.pan.value = pan
    osc.frequency.value = 440 * 2 ** ((note - 69) / 12)
    if (!pad) osc.setPeriodicWave(this.keys)
    const gain = envelope.gain
    gain.setValueAtTime(0, when)
    gain.linearRampToValueAtTime(level, when + (pad ? 0.38 : 0.018))
    if (pad) gain.linearRampToValueAtTime(level * 0.7, when + length * 0.62)
    gain.exponentialRampToValueAtTime(0.0001, when + length)
    gain.linearRampToValueAtTime(0, when + length + 0.01)
    osc.connect(envelope).connect(stereo).connect(bus)
    osc.start(when)
    osc.stop(when + length + 0.02)
  }

  private schedule = () => {
    if (this.scene === 'Paused' || this.context.state !== 'running') return
    const part = parts[this.scene]
    const now = this.context.currentTime
    // Keep pitch stable and limit tempo changes at extreme animation speeds.
    const length = 30 / (part.bpm * this.speed)
    this.nextTime = Math.max(now, this.nextTime)
    while (this.nextTime < now + 0.12) {
      const slot = this.pulse % 8
      const bar = Math.floor(this.pulse / 8)
      const notes = voicings[part.chords[bar % part.chords.length]]
      const time = this.nextTime
      if (slot === 0) {
        this.voice(this.music, notes[0], time, length * 10, 0.18, 0, true)
        for (const i of [1, 2, 4]) {
          this.voice(this.music, notes[i], time, length * 10, 0.068, (i - 2.5) * 0.34, true)
        }
      }
      const key = part.keys[slot]
      if (key) {
        const pitch = bar % 4 === 2 && key === 5 ? notes[6] : notes[key]
        const pan = (slot - 3.5) * (this.scene === 'Backward pass' ? -0.1 : 0.1)
        this.voice(this.music, pitch, time, length * 5, slot % 2 ? 0.1 : 0.14, pan)
      }
      if (this.scene === 'Training' && slot % 4 === 0) {
        this.voice(this.music, notes[0] + 12, time, length * 2, 0.14, 0)
      }
      this.nextTime += length
      this.pulse++
    }
  }

  setScene(scene: Scene, speed: number) {
    this.speed = scene === 'Exploring' ? 1 : speed ** 0.16
    if (scene === this.scene) return
    window.clearInterval(this.timer)
    const now = this.context.currentTime
    // Fade the previous phrase, including any notes already scheduled ahead.
    this.music.gain.setTargetAtTime(0, now, 0.065)
    const previous = this.music
    this.music = this.context.createGain()
    this.music.connect(this.mix)
    this.scene = scene
    this.pulse = 0
    this.nextTime = now
    if (scene !== 'Paused') {
      this.schedule()
      this.timer = window.setInterval(this.schedule, 50)
    }
    window.setTimeout(() => previous.disconnect(), 500)
  }

  cue(notes: number[]) {
    const now = this.context.currentTime
    if (!notes.length || now < this.nextCue || this.context.state !== 'running') return
    this.nextCue = now + Math.max(0.15, notes.length * 0.09)
    notes.forEach((note, i) => this.voice(this.mix, note + 12, now + i * 0.09, 0.55, 0.072, 0))
  }

  volume(percent: number) {
    this.master.gain.setTargetAtTime(percent / 100, this.context.currentTime, 0.016)
  }

  setHidden(hidden: boolean) {
    return hidden ? this.context.suspend() : this.context.resume()
  }

  close() {
    window.clearInterval(this.timer)
    this.volume(0)
    window.setTimeout(() => void this.context.close(), 120)
  }
}
