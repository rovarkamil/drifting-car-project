import { useGLTF } from '@react-three/drei'
import { useFrame } from '@react-three/fiber'
import { useMemo, useRef } from 'react'
import * as THREE from 'three'
import { loop, wave } from './loop'
import { CASTER_LAYER, ID, paint, shared } from './paint'
import { panelLines, SHEET } from './panelLines'
import { climb, RAMP, TAU } from './world'

const MODEL = '/models/r34.glb'
const TRACK = 0.755
const FRONT = 1.335
const REAR = -1.33
const WHEEL = 0.332

/** Gold in the sun, burnt orange on the flanks, navy where the light gives out. */
const bodyFragment = /* glsl */ `
uniform sampler2D uLines;
void main(){
  vec3 n = normalize(vNormalW), l = normalize(vNormalL), p = vLocal;
  vec3 view = normalize(cameraPosition - vWorld);
  // Brush grain runs along the car, like marker strokes.
  float grain = noise2(vec2(p.z * 3.2 + p.y * 1.5, (p.y + abs(p.x)) * 34.0));
  float wash = fbm2(vec2(p.z * 1.4, p.y * 3.0 + p.x * 1.6));
  float loose = (grain - 0.5) * 0.18 + (wash - 0.5) * 0.30;

  float ndl = dot(n, uSun);
  float sun = sunVisible(vWorld + n * 0.02, n, 1.2);
  float lit = sun * smoothstep(-0.02, 0.10, ndl + loose * 0.35);

  float nose = smoothstep(0.15, 1.95, p.z + loose * 1.5);
  float up = smoothstep(0.45, 0.85, l.y);
  float low = smoothstep(0.78, 0.22, p.y + loose * 0.25);

  vec3 warm = mix(hex(0xF39A2B), hex(0xFFC83D), smoothstep(0.66, 1.02, p.y + loose * 0.3));
  warm = mix(warm, hex(0xE0651F), low);
  warm = mix(warm, hex(0xFFDC6A), up * smoothstep(1.12, 1.22, p.y));
  warm = mix(warm, hex(0xB9502C), smoothstep(0.35, 0.95, nose) * (0.35 + 0.45 * up));

  vec3 cool = mix(hex(0x7E3B3A), hex(0x3A2B5C), smoothstep(0.05, 0.65, nose + low * 0.45));
  cool = mix(cool, hex(0x1E3479), smoothstep(0.55, 0.95, nose + low * 0.3) * (1.0 - 0.55 * up));
  cool = mix(cool, hex(0x2E63B8), smoothstep(0.55, 0.30, p.y) * smoothstep(0.5, 0.9, nose) * step(0.0, l.z + 0.4));

  vec3 col = mix(cool, warm, lit);

  // Sky caught by the lacquer: hard edged shapes, pale on the flat panels.
  vec3 ref = reflect(-view, n);
  float sky = smoothstep(0.30, 0.36, ref.y + loose * 0.7) * (1.0 - smoothstep(0.62, 0.70, ref.y + loose * 0.7));
  col = mix(col, mix(hex(0x8A86C8), hex(0xFFE9A8), lit), sky * mix(0.20, 0.34, nose) * mix(0.55, 1.0, up));
  float fres = pow(1.0 - max(dot(view, n), 0.0), 3.0);
  col += fres * mix(vec3(0.05, 0.12, 0.26), vec3(0.16, 0.12, 0.05), lit) * 0.9;
  float glint = smoothstep(0.945, 0.96, dot(n, normalize(uSun + view)) + loose * 0.03) * sun;
  col = mix(col, hex(0xFFF6DA), glint * 0.85);

  // Ground bounce picks the sills out in cyan on the shaded nose.
  col += vec3(0.02, 0.13, 0.20) * smoothstep(0.0, -0.55, l.y) * (1.0 - lit) * nose;

  // Hatching where light turns to shade.
  float hatch = step(0.63, noise2(vec2(p.z * 5.0, (p.y * 0.9 + abs(p.x) * 0.6) * 62.0)));
  float turning = smoothstep(0.10, 0.45, nose) * (1.0 - smoothstep(0.55, 1.0, nose));
  col = mix(col, col * vec3(0.52, 0.42, 0.55), hatch * turning * lit * 0.60);

  float z = (p.z - (${SHEET.z0.toFixed(1)})) / ${(SHEET.z1 - SHEET.z0).toFixed(1)};
  vec4 sideLines = texture(uLines, vec2(z, 0.5 + 0.5 * clamp(p.y / ${SHEET.yMax.toFixed(1)}, 0.0, 1.0)));
  vec4 planLines = texture(uLines, vec2(z, 0.5 * clamp(abs(p.x) / ${SHEET.xMax.toFixed(1)}, 0.0, 0.998)));
  float body = step(abs(p.x), 0.915) * (1.0 - step(p.z, -1.98) * step(1.01, p.y));
  vec2 marks = (sideLines.rg * smoothstep(0.62, 0.72, abs(l.x)) * step(0.62, abs(p.x)) + planLines.rg * smoothstep(0.60, 0.75, l.y) * step(0.55, p.y)) * body;
  // Seam between bonnet, lamps and bumper across the nose.
  col = mix(col, mix(hex(0xFFF3CF), hex(0x9ED8EE), nose), marks.g * 0.8);
  col = mix(col, hex(0x1B1430), marks.r * 0.88);

  // Small red badge on the bonnet edge.
  vec2 badge = abs(vec2(p.x, p.y - 0.722)) - vec2(0.045, 0.011);
  col = mix(col, hex(0xE8413A), step(max(badge.x, badge.y), 0.0) * step(2.1, p.z));

  col *= mix(0.55, 1.0, smoothstep(0.15, 0.75, vAo));
  emit(col, n, ${ID.car.toFixed(1)});
}
`

const glassFragment = /* glsl */ `
void main(){
  vec3 n = normalize(vNormalW), l = normalize(vNormalL), p = vLocal;
  vec3 view = normalize(cameraPosition - vWorld);
  vec3 ref = reflect(-view, n);
  float loose = (fbm2(p.xz * 3.0 + p.y * 2.0) - 0.5) * 0.12;
  float h = smoothstep(0.95, 1.30, p.y + loose);
  vec3 front = mix(hex(0xF4C3A2), hex(0xB4596A), h);
  vec3 flank = mix(hex(0x57406F), hex(0xC4667A), smoothstep(0.35, 1.0, h + 0.25 * p.z));
  vec3 col = mix(flank, front, smoothstep(0.25, 0.5, l.z));
  float sun = sunVisible(vWorld, n, 1.4);
  col *= mix(vec3(0.70, 0.70, 0.92), vec3(1.05), sun);
  // Pillars and sky sliding across the glass, nine of each per turn.
  float slide = fract(p.x * 0.55 + p.y * 0.8 - p.z * 0.35 + uPsi / 6.2831853 * 9.0 + loose);
  float streak = smoothstep(0.0, 0.02, slide) * (1.0 - smoothstep(0.17, 0.19, slide)) + smoothstep(0.23, 0.24, slide) * (1.0 - smoothstep(0.27, 0.28, slide));
  col = mix(col, hex(0xFFF0DC), streak * 0.34 * mix(0.6, 1.0, sun));
  col += pow(1.0 - max(dot(view, n), 0.0), 3.0) * vec3(0.18, 0.16, 0.26);
  emit(col, n, 11.0);
}
`

/** Two-tone parts: shade colour, sun colour, highlight colour. */
const flat = (id: number, shade: number, lit: number, shine: number, gloss = 0.9) => /* glsl */ `
void main(){
  vec3 n = normalize(vNormalW);
  vec3 view = normalize(cameraPosition - vWorld);
  float sun = sunVisible(vWorld, n, 1.2);
  float ndl = dot(n, uSun);
  vec3 col = mix(hex(${shade}), hex(${lit}), sun * smoothstep(0.0, 0.08, ndl));
  float spec = max(dot(n, normalize(uSun + view)) * sun, dot(n, normalize(vec3(0.3, 0.8, -0.5) + view)) * 0.985);
  col = mix(col, hex(${shine}), smoothstep(${gloss.toFixed(3)}, ${(gloss + 0.02).toFixed(3)}, spec));
  col *= mix(0.62, 1.0, vAo);
  emit(col, n, ${id.toFixed(1)});
}
`

const lampFragment = /* glsl */ `
void main(){
  vec3 n = normalize(vNormalW), p = vLocal;
  vec2 c1 = vec2(abs(p.x) - 0.522, p.y - 0.640), c2 = vec2(abs(p.x) - 0.672, p.y - 0.646);
  float d = min(length(c1) / 0.050, length(c2) / 0.056);
  vec3 col;
  if (abs(p.x) > 0.755) col = p.z < 2.02 ? hex(0xF29A48) : mix(hex(0x6E9AD0), hex(0xDDF0F8), step(0.655, p.y + (p.z - 2.1) * 0.2));
  else {
    col = mix(hex(0xFFFFFF), hex(0xBFE4F5), smoothstep(0.30, 0.42, d));
    col = mix(col, hex(0x5C8CC4), smoothstep(0.62, 0.70, d));
    col = mix(col, hex(0xDFF3FA), smoothstep(0.84, 0.88, d));
  }
  emit(col, n, 13.0);
}
`

const tailFragment = /* glsl */ `
void main(){
  vec3 n = normalize(vNormalW), p = vLocal;
  float d = min(length(vec2(abs(p.x) - 0.70, p.y - 0.815)) / 0.076, length(vec2(abs(p.x) - 0.475, p.y - 0.815)) / 0.062);
  vec3 col = mix(hex(0xFF9A7A), hex(0xE23A33), smoothstep(0.30, 0.40, d));
  col = mix(col, hex(0x7C1F3C), smoothstep(0.72, 0.80, d));
  emit(col, n, 13.0);
}
`

function useMaterials() {
  return useMemo(() => {
    const lines = panelLines()
    const make = (fragment: string, uniforms = {}) => paint({ fragment, uniforms, vertexColors: true })
    return {
      paint: make(bodyFragment, { uLines: { value: lines } }),
      glass: make(glassFragment),
      inner: make(flat(12, 0x15132c, 0x2a2140, 0x2f3560, 0.985)),
      lamp: make(flat(12.5, 0x26305e, 0x39406e, 0x7fa6d8, 0.93)),
      lampGlow: make(lampFragment),
      tail: make(tailFragment),
      bars: make(flat(12.6, 0x32406f, 0x6a5f78, 0x86a8d8, 0.9)),
      exhaust: make(flat(12.8, 0x5c6796, 0xc9b7b0, 0xffffff, 0.93)),
      tire: make(flat(14, 0x17152c, 0x3a3145, 0x3d4470, 0.95)),
      rim: make(flat(15, 0x3f78a8, 0xd9d3cf, 0xe8fbff, 0.90)),
      disc: make(flat(16, 0x39406a, 0x8f8690, 0xb8c6e0, 0.95)),
      caliper: make(flat(17, 0x8f2a3c, 0xe0503a, 0xffc0a0, 0.95)),
    }
  }, [])
}

const BODY_PARTS = ['paint', 'glass', 'inner', 'lamp', 'lampGlow', 'tail', 'bars', 'exhaust'] as const
const caster = (m: THREE.Mesh | null) => m?.layers.enable(CASTER_LAYER)

type Materials = ReturnType<typeof useMaterials>
type Geometries = Record<string, THREE.BufferGeometry>

function Wheel({ geo, mat, x, z, steer, spin }: { geo: Geometries; mat: Materials; x: number; z: number; steer: () => number; spin: number }) {
  const hub = useRef<THREE.Group>(null!)
  const roll = useRef<THREE.Group>(null!)
  const flip = x < 0
  useFrame(() => {
    hub.current.rotation.y = steer()
    // Whole turns per loop, slow enough that six spokes never strobe backwards at 60 Hz; mirrored wheels have to roll the other way.
    roll.current.rotation.x = loop.phase * TAU * spin * (flip ? -1 : 1)
  })
  return (
    <group ref={hub} position={[x, WHEEL, z]}>
      <group rotation={[0, flip ? Math.PI : 0, 0]}>
        <group rotation={[0, 0, -0.035]}>
          <mesh geometry={geo.caliper} material={mat.caliper} />
          <group ref={roll}>
            <mesh ref={caster} geometry={geo.tire} material={mat.tire} />
            <mesh geometry={geo.rim} material={mat.rim} />
            <mesh geometry={geo.disc} material={mat.disc} />
          </group>
        </group>
      </group>
    </group>
  )
}

/**
 * The compressed model stores quantized positions plus a node transform. The paint
 * is laid out in metres on the car, so both are baked back into float attributes.
 */
function inCarSpace(node: THREE.Mesh) {
  node.updateWorldMatrix(true, false)
  const g = new THREE.BufferGeometry()
  for (const key of ['position', 'normal', 'color'] as const) {
    const from = node.geometry.getAttribute(key)
    const to = new THREE.BufferAttribute(new Float32Array(from.count * 3), 3)
    for (let i = 0; i < from.count; i++) to.setXYZ(i, from.getX(i), from.getY(i), from.getZ(i))
    g.setAttribute(key, to)
  }
  g.setIndex(node.geometry.index)
  return g.applyMatrix4(node.matrixWorld)
}

const DRIFT = 0.80
const slip = () => DRIFT + 0.060 * wave(6) + 0.030 * wave(10, 1.2)

export function Skyline() {
  const { nodes } = useGLTF(MODEL) as unknown as { nodes: Record<string, THREE.Mesh> }
  const geo = useMemo(
    () => Object.fromEntries(Object.entries(nodes).filter(([, n]) => n.isMesh).map(([k, n]) => [k, inCarSpace(n)])) as Geometries,
    [nodes],
  )
  const mat = useMaterials()
  const car = useRef<THREE.Group>(null!)
  const body = useRef<THREE.Group>(null!)

  useFrame(() => {
    const drift = slip()
    const x = RAMP.car + 0.14 * wave(4, 0.8)
    car.current.position.set(x, 0, 0)
    // Pitch with the ramp first (about the travel direction), then yaw into the slide.
    car.current.rotation.set(climb(1) / RAMP.car, Math.PI + drift, 0, 'XYZ')
    shared.uCar.value.set(x, 0, Math.PI + drift)
    // Leans out of the turn, over the loaded outer wheels.
    body.current.rotation.z = 0.040 + 0.010 * wave(6, 0.7) + 0.003 * wave(46)
    body.current.rotation.x = 0.006 + 0.006 * wave(10, 2) + 0.0022 * wave(58, 1)
    body.current.position.y = -0.018 + 0.004 * wave(52, 0.4)
  })

  // Opposite lock: the front wheels keep pointing where the car is actually going.
  const steer = () => -slip() * 0.74
  const straight = () => 0

  return (
    <group ref={car}>
      <group ref={body}>
        {BODY_PARTS.map((name) => (
          <mesh key={name} ref={caster} geometry={geo[name]} material={mat[name]} />
        ))}
      </group>
      <Wheel geo={geo} mat={mat} x={TRACK} z={FRONT} steer={steer} spin={78} />
      <Wheel geo={geo} mat={mat} x={-TRACK} z={FRONT} steer={steer} spin={78} />
      <Wheel geo={geo} mat={mat} x={TRACK} z={REAR} steer={straight} spin={106} />
      <Wheel geo={geo} mat={mat} x={-TRACK} z={REAR} steer={straight} spin={106} />
    </group>
  )
}

useGLTF.preload(MODEL)
