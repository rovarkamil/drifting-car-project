/**
 * Everything is expressed in the car's frame. A helical ramp looks identical after
 * you slide along it, so the car stays put and only the things that break that
 * symmetry (pillars, palms, joints, the view) move past it. Two turns bring every
 * one of them back to where it started, which makes the loop exact.
 */
export const TAU = Math.PI * 2

export const RAMP = {
  inner: 12.6,
  outer: 24.6,
  car: 18.6,
  /** Climb per full turn. */
  rise: 7.2,
  slab: 0.55,
  parapet: 0.74,
} as const

export const TURNS_PER_LOOP = 2
export const LOOP_SECONDS = 23

/** Angular window that is modelled, relative to the car. Spans exactly one loop. */
export const THETA_MIN = -1.25 * Math.PI
export const THETA_SPAN = TAU * TURNS_PER_LOOP

export const climb = (theta: number) => (theta * RAMP.rise) / TAU

/** Seen from above the ramp climbs anticlockwise, so positive theta runs towards -z. */
export const onRamp = (theta: number, r: number, y = 0): [number, number, number] => [
  Math.cos(theta) * r,
  climb(theta) + y,
  -Math.sin(theta) * r,
]

export const wrapTheta = (theta: number) =>
  THETA_MIN + ((((theta - THETA_MIN) % THETA_SPAN) + THETA_SPAN) % THETA_SPAN)

/** Small deterministic hash so instances vary without Math.random. */
export const hash = (n: number) => {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453
  return s - Math.floor(s)
}
