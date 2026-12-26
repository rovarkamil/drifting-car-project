import { LOOP_SECONDS, TAU, TURNS_PER_LOOP } from './world'

/** Shared, mutated once per frame by the pipeline before anything else reads it. */
export const loop = { phase: 0, psi: 0, frozen: null as number | null }

const calm = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches
const speed = calm ? 0.3 : 1

export function advance(delta: number) {
  // A background tab returns with a huge delta; clamping keeps the drift continuous.
  const step = Math.min(delta, 0.1)
  loop.phase = loop.frozen ?? (loop.phase + (step * speed) / LOOP_SECONDS) % 1
  loop.psi = loop.phase * TAU * TURNS_PER_LOOP
}

/** A sine that completes a whole number of cycles per loop. */
export const wave = (cycles: number, offset = 0) => Math.sin(loop.phase * TAU * cycles + offset)

if (import.meta.env.DEV) {
  Object.assign(window, { __loop: loop })
}
