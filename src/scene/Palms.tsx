import { useFrame } from '@react-three/fiber'
import { useLayoutEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { loop } from './loop'
import { CASTER_LAYER, ID, paint } from './paint'
import { hash, onRamp, RAMP, THETA_SPAN, wrapTheta } from './world'

type Buffers = { position: number[]; normal: number[]; uv: number[]; color: number[] }

const push = (b: Buffers, p: THREE.Vector3, n: THREE.Vector3, u: number, v: number, leaf: number) => {
  b.position.push(p.x, p.y, p.z)
  b.normal.push(n.x, n.y, n.z)
  b.uv.push(u, v)
  b.color.push(leaf, leaf, leaf)
}

function toGeometry(b: Buffers) {
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(b.position, 3))
  g.setAttribute('normal', new THREE.Float32BufferAttribute(b.normal, 3))
  g.setAttribute('uv', new THREE.Float32BufferAttribute(b.uv, 2))
  g.setAttribute('color', new THREE.Float32BufferAttribute(b.color, 3))
  return g
}

/** One arching frond: a rib with paired leaflets that hang under their own weight. */
function addFrond(b: Buffers, origin: THREE.Vector3, yaw: number, pitch: number, length: number, seed: number, pairs: number) {
  const dir = new THREE.Vector3(Math.cos(yaw), 0, Math.sin(yaw))
  const side = new THREE.Vector3(-Math.sin(yaw), 0, Math.cos(yaw))
  const at = (t: number) => {
    const reach = length * (t - 0.12 * t * t * t)
    const y = Math.sin(pitch) * length * t - (0.50 + 0.25 * hash(seed)) * length * t * t
    return origin.clone().addScaledVector(dir, reach * Math.cos(pitch)).add(new THREE.Vector3(0, y, 0))
  }
  for (let i = 0; i < pairs; i++) {
    const t = 0.10 + (0.90 * i) / (pairs - 1)
    const root = at(t)
    const next = at(Math.min(1, t + 0.055))
    const along = next.clone().sub(root)
    if (along.lengthSq() < 1e-6) along.copy(dir)
    along.normalize()
    const span = length * 0.36 * Math.sin(Math.PI * Math.min(0.96, 0.12 + t * 0.84)) ** 0.7
    for (const s of [-1, 1]) {
      const droop = 0.42 + 0.5 * t + 0.2 * hash(seed + i * 3.1 + s)
      const tip = root
        .clone()
        .addScaledVector(side, s * span * 0.80)
        .addScaledVector(along, span * (0.55 + 0.25 * hash(seed + i)))
        .add(new THREE.Vector3(0, -droop * span, 0))
      const mid = root.clone().lerp(tip, 0.45).add(new THREE.Vector3(0, span * 0.10, 0)).addScaledVector(along, length * 0.028)
      const n = new THREE.Vector3().crossVectors(along, tip.clone().sub(root)).multiplyScalar(-s).normalize()
      if (n.y < 0) n.negate()
      const wide = root.clone().addScaledVector(along, length * 0.040)
      push(b, root, n, t, 0, 1)
      push(b, wide, n, t, 0, 1)
      push(b, mid, n, t, 0.5, 1)
      push(b, root, n, t, 0, 1)
      push(b, mid, n, t, 0.5, 1)
      push(b, tip, n, t, 1, 1)
    }
  }
}

function palmGeometry() {
  const b: Buffers = { position: [], normal: [], uv: [], color: [] }
  const height = 6.4
  // The trunk leans away from the building, then rights itself.
  const spine = (t: number) => new THREE.Vector3(1.5 * t ** 1.4, height * t, 0.55 * Math.sin(t * 2.2))
  const rings = 22
  const sides = 9
  const ring = (i: number, k: number) => {
    const t = i / rings
    const a = (k / sides) * Math.PI * 2
    const radius = 0.21 - 0.10 * t + (i % 2 ? 0.014 : 0) + (t < 0.08 ? 0.08 * (1 - t / 0.08) : 0)
    const n = new THREE.Vector3(Math.cos(a), 0, Math.sin(a))
    return { p: spine(t).addScaledVector(n, radius), n, t }
  }
  for (let i = 0; i < rings; i++) {
    for (let k = 0; k < sides; k++) {
      const [q, w, e, r] = [ring(i, k), ring(i + 1, k), ring(i + 1, k + 1), ring(i, k + 1)]
      for (const v of [q, w, e, q, e, r]) push(b, v.p, v.n, k / sides, v.t, 0)
    }
  }
  const crown = spine(1)
  const fronds = 25
  for (let i = 0; i < fronds; i++) {
    const tier = i / fronds
    addFrond(b, crown, i * 2.39996, 1.15 - 1.55 * tier + 0.15 * (hash(i) - 0.5), 2.5 + 0.7 * hash(i + 9), i * 7.7, 26)
  }
  return toGeometry(b)
}

function shrubGeometry() {
  const b: Buffers = { position: [], normal: [], uv: [], color: [] }
  for (let i = 0; i < 15; i++) {
    addFrond(b, new THREE.Vector3(0, 0, 0), i * 2.39996, 1.25 - 0.95 * (i / 15), 1.5 + 0.5 * hash(i + 3), i * 5.3, 17)
  }
  return toGeometry(b)
}

function useLeafMaterial() {
  return useMemo(
    () =>
      paint({
        side: THREE.DoubleSide,
        vertexColors: true,
        vertex: /* glsl */ `
          void main(){
            vLocal = position; vNormalL = normal; vUv = uv; vAo = color.r;
            mat4 m = modelMatrix * instanceMatrix;
            vec4 w = m * vec4(position, 1.0);
            // Wind: whole cycles per loop so it repeats cleanly.
            float t = uPhase * 6.2831853;
            float reach = color.r * (0.25 + uv.x) ;
            w.xyz += reach * 0.11 * vec3(sin(t * 14.0 + position.x * 1.3 + instanceMatrix[1].y * 9.0), 0.7 * sin(t * 18.0 + position.z * 1.7), cos(t * 12.0 + position.x));
            project(w, normalize(mat3(m) * normal));
          }`,
        fragment: /* glsl */ `
          void main(){
            vec3 n = normalize(vNormalW);
            if (!gl_FrontFacing) n = -n;
            float sun = sunVisible(vWorld, n, 1.2);
            vec3 col;
            if (vAo > 0.5){
              float up = vNormalL.y, f = abs(dot(n, uSun)) * sun;
              float along = vUv.x;
              col = mix(hex(0x22354A), hex(0x3C5A50), smoothstep(0.25, 0.45, up + 0.25 * noise2(vLocal.xz * 5.0)));
              col = mix(col, hex(0x7F9450), smoothstep(0.42, 0.52, f));
              col = mix(col, hex(0xD9BE72), smoothstep(0.74, 0.82, f + 0.12 * along));
              col = mix(col, hex(0x6E6A86), 0.35 * smoothstep(0.85, 1.0, along) * (1.0 - sun));
            } else {
              float f = dot(n, uSun) * sun;
              col = mix(hex(0x4A4266), hex(0xC08F70), smoothstep(0.02, 0.12, f));
              col = mix(col, hex(0xEBC393), smoothstep(0.55, 0.66, f));
              col *= 0.86 + 0.14 * step(0.35, fract(vUv.y * 24.0));
            }
            emit(col, n * 0.25, ${ID.palm.toFixed(1)} + vAo * 0.3);
          }`,
      }),
    [],
  )
}

type RowProps = {
  geometry: THREE.BufferGeometry
  material: THREE.Material
  count: number
  /** Position of item i along the loop, 0..1, plus how it is planted. */
  plant: (i: number) => { at: number; r: number; y: number; scale: number; spin: number }
}

/** A planted row that slides past the car along the helix. */
function Row({ geometry, material, count, plant }: RowProps) {
  const ref = useRef<THREE.InstancedMesh>(null!)
  const dummy = useMemo(() => new THREE.Object3D(), [])
  const items = useMemo(() => Array.from({ length: count }, (_, i) => plant(i)), [count, plant])
  useLayoutEffect(() => ref.current.layers.enable(CASTER_LAYER), [])
  useFrame(() => {
    items.forEach(({ at, r, y, scale, spin }, i) => {
      const theta = wrapTheta(at * THETA_SPAN - loop.psi)
      dummy.position.set(...onRamp(theta, r, y))
      dummy.rotation.set(0, theta + spin, 0)
      dummy.scale.setScalar(scale)
      dummy.updateMatrix()
      ref.current.setMatrixAt(i, dummy.matrix)
    })
    ref.current.instanceMatrix.needsUpdate = true
  })
  return <instancedMesh ref={ref} args={[geometry, material, count]} frustumCulled={false} />
}

const PALMS = 9
const plantPalm = (i: number) => ({
  // Half a bay off the pillars; an odd count over two turns staggers the storeys.
  at: (i + 0.25) / PALMS,
  r: RAMP.outer + 1.7,
  y: -1.1,
  scale: 0.92 + 0.16 * hash(i),
  spin: (hash(i + 5) - 0.5) * 0.7,
})

const SHRUBS = 54
const plantShrub = (i: number) => ({
  at: (i + 0.6 * hash(i + 2)) / SHRUBS,
  r: RAMP.outer + 0.95 + 0.5 * hash(i + 7),
  y: -0.05 - 0.55 * hash(i + 1),
  scale: 0.62 + 0.5 * hash(i + 4),
  spin: hash(i) * 6,
})

export function Palms() {
  const palm = useMemo(() => palmGeometry(), [])
  const shrub = useMemo(() => shrubGeometry(), [])
  const material = useLeafMaterial()
  return (
    <>
      <Row geometry={palm} material={material} count={PALMS} plant={plantPalm} />
      <Row geometry={shrub} material={material} count={SHRUBS} plant={plantShrub} />
    </>
  )
}
