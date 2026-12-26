import { useFrame } from '@react-three/fiber'
import { useLayoutEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { loop } from './loop'
import { CASTER_LAYER, ID, paint } from './paint'
import { climb, onRamp, RAMP, TAU, THETA_MIN, THETA_SPAN, wrapTheta } from './world'

const { inner, outer, rise, slab, parapet } = RAMP
const PART = { kerb: 0, deck: 1, parapet: 2, cap: 3, fascia: 4, under: 5, wall: 6 } as const

/** Cross-section of one storey as [radius, height, part of the segment that starts here]. */
const SECTION: [number, number, number][] = [
  [inner, 0.26, PART.kerb],
  [inner + 0.42, 0.26, PART.kerb],
  [inner + 0.42, 0, PART.deck],
  [outer - 0.62, 0, PART.kerb],
  [outer - 0.62, 0.2, PART.kerb],
  [outer - 0.3, 0.2, PART.parapet],
  [outer - 0.3, parapet, PART.cap],
  [outer + 0.14, parapet, PART.fascia],
  [outer + 0.14, -slab - 0.38, PART.under],
  [outer - 0.5, -slab - 0.38, PART.under],
  [outer - 0.5, -slab, PART.under],
  [inner, -slab, PART.wall],
  [inner, -rise + 0.26, PART.wall],
]

function sweepSection(steps: number) {
  const thetaAt = (i: number) => THETA_MIN + (THETA_SPAN * i) / steps
  const position: number[] = []
  const normal: number[] = []
  const uv: number[] = []
  const info: number[] = []
  const index: number[] = []
  const slope = climb(1)
  // Nearest the car first, so the depth test rejects the storeys hidden behind it.
  const order = Array.from({ length: steps }, (_, i) => i).sort((a, b) => Math.abs(thetaAt(a) - 0.2) - Math.abs(thetaAt(b) - 0.2))
  for (let s = 0; s < SECTION.length - 1; s++) {
    const [r0, y0, part] = SECTION[s]
    const [r1, y1] = SECTION[s + 1]
    const length = Math.hypot(r1 - r0, y1 - y0)
    const nr = -(y1 - y0) / length
    const ny = (r1 - r0) / length
    const base = position.length / 3
    for (let i = 0; i <= steps; i++) {
      const theta = thetaAt(i)
      const c = Math.cos(theta)
      const z = -Math.sin(theta)
      for (const [r, y] of [[r0, y0], [r1, y1]]) {
        position.push(...onRamp(theta, r, y))
        const tilt = (ny * slope) / Math.max(r, 1)
        const n = new THREE.Vector3(nr * c - tilt * z, ny, nr * z + tilt * c).normalize()
        normal.push(n.x, n.y, n.z)
        uv.push(theta, r)
        info.push(r, y, part)
      }
    }
    for (const i of order) {
      const a = base + i * 2
      index.push(a, a + 1, a + 3, a, a + 3, a + 2)
    }
  }
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3))
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3))
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
  g.setAttribute('info', new THREE.Float32BufferAttribute(info, 3))
  g.setIndex(index)
  return g
}

const CONCRETE = /* glsl */ `
/** Warm sun, violet shade, with a ragged brushed edge between them. */
vec3 concrete(vec3 lit, vec3 shade, vec3 n, vec2 brush, float warmth){
  float ragged = (fbm2(brush * 1.7) - 0.5) * 0.16;
  vec3 p = vWorld + vec3(ragged, 0.0, ragged * 0.7);
  float sun = sunVisible(p, n, 1.3) * smoothstep(0.02, 0.10, dot(n, uSun) + ragged * 0.4);
  float band = smoothstep(0.35, 0.65, sun);
  float tone = fbm2(brush * 0.55);
  vec3 s = shade * (0.93 + 0.16 * smoothstep(0.42, 0.50, tone)) + warmth * vec3(0.16, 0.085, 0.02);
  vec3 l = lit * (0.955 + 0.075 * smoothstep(0.45, 0.52, tone));
  // A thin saturated rim where light meets shadow, as in cel backgrounds.
  float rim = smoothstep(0.04, 0.35, sun) * (1.0 - smoothstep(0.55, 0.98, sun));
  return mix(s, l, band) + rim * vec3(0.10, 0.0, -0.05);
}
`

function useSweepMaterial() {
  return useMemo(
    () =>
      paint({
        vertex: /* glsl */ `
          in vec3 info; out vec3 vInfo;
          void main(){
            vInfo = info; vLocal = position; vNormalL = normal; vUv = uv; vAo = 1.0;
            project(vec4(position, 1.0), normal);
          }`,
        fragment: /* glsl */ `
          in vec3 vInfo;
          ${CONCRETE}
          const float TURN = 6.2831853;
          float stripe(float x, float w, float aa){ return 1.0 - smoothstep(w - aa, w + aa, abs(x)); }
          void main(){
            vec3 n = normalize(vNormalW);
            float r = vInfo.x, y = vInfo.y; int part = int(vInfo.z + 0.5);
            float a = vUv.x + uPsi;                       // angle fixed to the building
            vec2 ground = r * vec2(cos(a), sin(a));       // building space, periodic by construction
            vec3 col;
            if (part == ${PART.deck}){
              float cell = a / TURN * 36.0;
              float id = mod(floor(cell), 36.0);
              float slabTone = hash21(vec2(id, step(18.6, r)));
              vec3 lit = mix(hex(0xE6B79B), hex(0xEDC6AC), slabTone);
              vec3 shade = mix(hex(0x5B6699), hex(0x66709F), slabTone);
              float bounce = smoothstep(17.5, 21.0, r) * 0.16;
              col = concrete(lit, shade, n, ground, bounce);

              float wear = smoothstep(0.30, 0.46, fbm2(ground * 2.3));
              float px = fwidth(r) + 0.01;
              float lines = max(stripe(r - 14.05, 0.075, px), stripe(r - 23.05, 0.075, px));
              // Direction arrows, nine per turn.
              float sector = TURN / 9.0;
              float along = (mod(a + sector * 0.5, sector) - sector * 0.5) * 18.6;
              float side = r - 18.6;
              float shaft = step(abs(side), 0.14) * step(-1.7, along) * step(along, 0.5);
              float head = step(0.5, along) * step(along, 1.9) * step(abs(side), (1.9 - along) * 0.46);
              float markings = max(lines, max(shaft, head)) * wear;
              float light = dot(col, vec3(0.333));
              col = mix(col, light > 0.6 ? hex(0xFFF3E2) : hex(0xA9B4DC), markings * 0.86);

              float joint = stripe(fract(cell + 0.5) - 0.5, 0.0035 * 18.6 / r, fwidth(cell) + 0.0006);
              joint = max(joint, stripe(r - 18.6, 0.018, px * 0.8) * 0.7);
              col *= 1.0 - joint * 0.42;

              // Rubber: old laps are fixed to the building, the fresh arcs trail this car.
              float scrub = 0.0;
              for (int k = 0; k < 7; k++){
                float rr = 16.2 + float(k) * 0.83 + 0.55 * sin(a * float(1 + (k * 5) % 4) + float(k) * 1.7);
                float w = 0.12 + 0.03 * float(k % 3);
                scrub += stripe(r - rr, w, 0.05) * smoothstep(0.42, 0.62, noise2(vec2(cos(a), sin(a)) * 3.0 + float(k) * 4.1)) * 0.20;
              }
              float behind = smoothstep(-0.045, -0.075, vUv.x);
              float fresh = 0.0;
              fresh += stripe(r - 20.02 - 0.10 * sin(vUv.x * 5.0), 0.15, 0.03) * behind;
              fresh += stripe(r - 18.96 - 0.10 * sin(vUv.x * 5.0), 0.14, 0.03) * behind * 0.9;
              fresh += stripe(r - 18.12 - 0.08 * sin(vUv.x * 5.0), 0.10, 0.03) * smoothstep(0.05, 0.03, vUv.x) * 0.45;
              float grain = 0.72 + 0.28 * noise2(vec2(r * 26.0, a * 9.0));
              col = mix(col, hex(0x2B2846), clamp((scrub + fresh * 0.72) * grain, 0.0, 0.80));

              // Soft contact shade under the car, in its own axes.
              vec2 q = vWorld.xz - uCar.xy; float cs = cos(uCar.z), sn = sin(uCar.z);
              q = vec2(q.x * cs - q.y * sn, q.x * sn + q.y * cs);
              float under = length(max(abs(q) - vec2(0.62, 1.95), 0.0));
              col = mix(col, hex(0x1F2147), (1.0 - smoothstep(0.0, 0.62, under)) * 0.86);
            } else if (part == ${PART.kerb}){
              float s = step(0.5, fract(a / TURN * 90.0));
              float light = sunVisible(vWorld, n, 1.5) * step(0.05, dot(n, uSun));
              vec3 yellow = mix(hex(0x8A6F7E), hex(0xF5BE4A), light), dark = mix(hex(0x2C2C54), hex(0x4B3F57), light);
              col = mix(yellow, dark, s);
            } else if (part == ${PART.parapet} || part == ${PART.cap} || part == ${PART.fascia}){
              vec3 lit = part == ${PART.cap} ? hex(0xF8DDBF) : hex(0xE9C0A2);
              vec3 shade = part == ${PART.cap} ? hex(0x8990BE) : hex(0x5F679C);
              col = concrete(lit, shade, n, vec2(a * 24.0, y * 1.6), part == ${PART.parapet} ? 0.35 : 0.1);
              float panel = fract(a / TURN * 72.0 + 0.5) - 0.5;
              col *= 1.0 - stripe(panel, 0.006, fwidth(panel) + 0.001) * 0.35 * float(part != ${PART.cap});
              float streak = smoothstep(0.62, 0.9, noise2(vec2(a * 70.0, y * 0.8)));
              col *= 1.0 - 0.10 * streak * float(part != ${PART.cap});
            } else if (part == ${PART.under}){
              float glow = smoothstep(13.0, 22.0, r);
              col = mix(hex(0x69719C), hex(0xA99AA6), glow) + vec3(0.09, 0.03, -0.01) * smoothstep(20.5, 23.8, r);
              float rib = fract(a / TURN * 36.0) - 0.5;
              col *= 1.0 - 0.24 * step(abs(rib), 0.07) + 0.0;
              col += 0.06 * step(abs(rib - 0.085), 0.016);
              float lamp = mod(a, TURN / 18.0) - TURN / 36.0;
              float tube = step(abs(lamp * 18.0), 0.09) * step(abs(r - 17.4), 0.85);
              col = mix(col, hex(0xFFF6E0), tube);
              col *= 0.95 + 0.09 * smoothstep(0.42, 0.52, fbm2(ground * 0.6));
            } else {
              float h = y + ${rise.toFixed(2)};
              col = concrete(hex(0xF0B981), hex(0x9C7480), n, vec2(a * 13.0, h * 1.1), 0.18 * smoothstep(3.2, 0.2, h));
              float sunny = step(0.62, dot(col, vec3(0.333)));
              float line = max(stripe(h - 1.32, 0.05, 0.012), stripe(h - 0.52, 0.40, 0.012));
              col = mix(col, mix(hex(0x7A4C5E), hex(0xD9793F), sunny), line * 0.92);
              // Chevrons pointing up the ramp.
              float sector = TURN / 9.0;
              float along = (mod(a + sector * 0.2, sector) - sector * 0.5) * ${inner.toFixed(1)};
              float v = 0.0;
              for (int k = 0; k < 3; k++){
                float t = along - float(k) * 0.85 + abs(h - 2.55) * 0.85;
                v = max(v, step(abs(t), 0.19) * step(abs(h - 2.55), 0.62));
              }
              col = mix(col, mix(hex(0xD8C6CC), hex(0xFFF1DC), sunny), v * 0.92 * smoothstep(0.25, 0.4, fbm2(vec2(a * 30.0, h * 2.4))));
              float panel = fract(a / TURN * 36.0 + 0.5) - 0.5;
              col *= 1.0 - stripe(panel, 0.006, fwidth(panel) + 0.001) * 0.30;
              col *= 1.0 - 0.13 * smoothstep(0.60, 0.88, noise2(vec2(a * 60.0, h * 0.35))) * smoothstep(2.4, 5.8, h);
            }
            emit(col, n, part == ${PART.deck} ? ${ID.deck.toFixed(1)} : part == ${PART.wall} ? 1.4 : part == ${PART.under} ? 1.8 : ${ID.building.toFixed(1)});
          }`,
      }),
    [],
  )
}

const PILLARS = 18
const PILLAR_STEP = THETA_SPAN / PILLARS
const PILLAR_HEIGHT = rise - slab - 0.3

function Pillars() {
  const ref = useRef<THREE.InstancedMesh>(null!)
  const dummy = useMemo(() => new THREE.Object3D(), [])
  const material = useMemo(
    () =>
      paint({
        fragment: /* glsl */ `
          ${CONCRETE}
          void main(){
            vec3 n = normalize(vNormalW);
            float h = (vLocal.y + 0.5) * ${PILLAR_HEIGHT.toFixed(2)};
            vec2 face = vec2(abs(vNormalL.x) > 0.5 ? vLocal.z : vLocal.x, h);
            vec3 col = concrete(hex(0xF1CBAA), hex(0x6A6CA2), n, face * vec2(1.2, 0.8), 0.30 * smoothstep(3.0, 0.0, h));
            if (h < 1.45 && h > 0.35){
              float s = step(0.5, fract((h + face.x * 0.62) * 1.9));
              float light = step(0.6, dot(col, vec3(0.333)));
              col = mix(mix(hex(0x927486), hex(0xF7C04A), light), mix(hex(0x2A2A52), hex(0x463A55), light), s);
            }
            col *= 1.0 - 0.12 * smoothstep(0.6, 0.9, noise2(vec2(face.x * 9.0, h * 0.5)));
            emit(col, n, ${ID.building.toFixed(1)});
          }`,
      }),
    [],
  )

  useLayoutEffect(() => ref.current.layers.enable(CASTER_LAYER), [])

  useFrame(() => {
    for (let i = 0; i < PILLARS; i++) {
      const theta = wrapTheta(i * PILLAR_STEP - loop.psi)
      dummy.position.set(...onRamp(theta, outer - 0.18, PILLAR_HEIGHT / 2 + 0.1))
      dummy.rotation.set(0, theta, 0)
      dummy.scale.set(0.74, PILLAR_HEIGHT, 0.82)
      dummy.updateMatrix()
      ref.current.setMatrixAt(i, dummy.matrix)
    }
    ref.current.instanceMatrix.needsUpdate = true
  })

  return (
    <instancedMesh ref={ref} args={[undefined, material, PILLARS]} frustumCulled={false}>
      <boxGeometry />
    </instancedMesh>
  )
}

export function Ramp() {
  const geometry = useMemo(() => sweepSection(Math.round((THETA_SPAN / TAU) * 240)), [])
  const material = useSweepMaterial()
  const ref = useRef<THREE.Mesh>(null!)
  useLayoutEffect(() => ref.current.layers.enable(CASTER_LAYER), [])
  return (
    <>
      <mesh ref={ref} geometry={geometry} material={material} frustumCulled={false} />
      <Pillars />
    </>
  )
}
