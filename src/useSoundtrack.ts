import { useEffect, useRef, useState } from 'react'
import { actionNotes, sceneFor, Soundtrack } from './soundtrack'
import type { Sim } from './simulation'

function preferences() {
  const defaults = { volume: 35, cues: true }
  try {
    const saved = JSON.parse(localStorage.getItem('neuronlab.sound') ?? 'null')
    if (Number.isFinite(saved?.volume) && saved.volume > 0 && saved.volume <= 100) {
      return { volume: Number(saved.volume), cues: saved.cues !== false }
    }
  } catch {
    // The simulator also works with browser storage disabled.
  }
  return defaults
}

export function useSoundtrack(sim: Sim) {
  const [player, setPlayer] = useState<Soundtrack | null>(null)
  const [failed, setFailed] = useState(false)
  const [{ volume, cues }, setPreferences] = useState(preferences)
  const previous = useRef(sim)
  const scene = sceneFor(sim)

  function unavailable() {
    setFailed(true)
    setPlayer(null)
  }

  // Create and resume audio only inside a user gesture, including on repeat visits.
  function enable() {
    if (player) return
    let context: AudioContext | undefined
    try {
      context = new AudioContext()
      const audio = new Soundtrack(context)
      setFailed(false)
      setPlayer(audio)
      void context.resume().catch(unavailable)
    } catch {
      void context?.close()
      unavailable()
    }
  }
  function toggle() {
    if (player) setPlayer(null)
    else enable()
  }
  function setVolume(value: number) {
    if (value === 0) setPlayer(null)
    else {
      setPreferences({ volume: value, cues })
      enable()
    }
  }

  useEffect(() => {
    if (!player) return
    const visibility = () => {
      player.setHidden(document.hidden).catch(unavailable)
    }
    document.addEventListener('visibilitychange', visibility)
    return () => {
      document.removeEventListener('visibilitychange', visibility)
      player.close()
    }
  }, [player])

  useEffect(() => {
    player?.volume(volume)
    if (player) {
      try {
        localStorage.setItem('neuronlab.sound', JSON.stringify({ volume, cues }))
      } catch {
        // Preferences remain available in memory.
      }
    }
  }, [player, volume, cues])

  useEffect(() => {
    player?.setScene(scene, sim.speed)
  }, [player, scene, sim.speed])

  useEffect(() => {
    if (player && cues && !document.hidden) player.cue(actionNotes(previous.current, sim))
    previous.current = sim
  }, [player, cues, sim])

  return {
    active: !!player,
    scene,
    failed,
    toggle,
    volume: player ? volume : 0,
    setVolume,
    cues,
    toggleCues: () => setPreferences({ volume, cues: !cues }),
  }
}
