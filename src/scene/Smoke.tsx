import { useLayoutEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js'
import { CASTER_LAYER, ID, paint } from './paint'
import { hash, RAMP, TAU, TURNS_PER_LOOP } from './world'

/** Each puff lives this many times per loop, with a new shape every time. */
const LIVES = 8
/** How far round the ramp the car gets during one puff's life. */
const TRAIL = (TAU * TURNS_PER_LOOP) / LIVES

/** Tyre contact points in ramp coordinates, and how hard each one smokes. */
const SOURCES = [
  { r: 20.2, theta: -0.018, power: 1.0, count: 118 },
  { r: 19.05, theta: -0.068, power: 0.9, count: 96 },
  { r: 19.7, theta: -0.006, power: 0.42, count: 40 },
]

export function Smoke() {
  const ref = useRef<THREE.Mesh>(null!)

  const geometry = useMemo(() => {
    const ball = new THREE.IcosahedronGeometry(1, 6)
    ball.deleteAttribute('normal')
    ball.deleteAttribute('uv')
    const welded = mergeVertices(ball)
    const g = new THREE.InstancedBufferGeometry()
    g.setAttribute('position', welded.getAttribute('position'))
    g.setIndex(welded.index)
    const seeds: number[] = []
    const source: number[] = []
    let k = 0
    for (const s of SOURCES)
      for (let i = 0; i < s.count; i++, k++) {
        seeds.push((i + 0.7 * hash(k)) / s.count, hash(k + 50), hash(k + 150), k)
        source.push(s.r, s.theta, s.power)
      }
    g.setAttribute('aSeed', new THREE.InstancedBufferAttribute(new Float32Array(seeds), 4))
    g.setAttribute('aSource', new THREE.InstancedBufferAttribute(new Float32Array(source), 3))
    g.instanceCount = k
    return g
  }, [])

  const material = useMemo(
    () =>
      paint({
        vertex: /* glsl */ `
          in vec4 aSeed; in vec3 aSource;
          out float vAge; out vec3 vCenter;
          float billow(vec3 q, vec3 o){
            float a = noise3(q * 1.15 + o), b = noise3(q * 2.6 + o * 1.7), c = noise3(q * 5.2 + o * 0.6);
            // Folded lobes, then a finer wrinkle so the silhouette is not a sphere.
            return 1.05 * sqrt(0.004 + abs(a * 2.0 - 1.0)) * 0.78
              + 0.34 * sqrt(0.01 + abs(b * 2.0 - 1.0))
              + 0.12 * (c - 0.5);
          }
          void main(){
            float clock = uPhase * ${LIVES.toFixed(1)} + aSeed.x;
            float age = fract(clock), life = mod(floor(clock), ${LIVES.toFixed(1)});
            float s1 = hash21(vec2(aSeed.w, life + 1.0)), s2 = hash21(vec2(aSeed.w + 31.0, life + 2.0)), s3 = hash21(vec2(aSeed.w + 77.0, life + 3.0));
            float power = aSource.z;

            float grow = 1.0 - pow(1.0 - age, 1.7);
            float size = mix(0.34, 1.72, grow) * mix(0.78, 1.16, s1) * mix(0.42, 1.0, power);
            // Hold the full size, then shrink only at the end so neighbours stay merged.
            size *= smoothstep(0.0, 0.025, age) * (1.0 - smoothstep(0.82, 1.0, age + 0.06 * s2));
            float theta = aSource.y - ${TRAIL.toFixed(5)} * power * (age - 0.03 * age * (1.0 - age));
            float r = aSource.x + (s2 - 0.48) * 2.5 * grow + 0.45 * age;
            float y = size * 0.42 + s3 * s3 * 2.15 * age;
            r = min(r, ${(RAMP.outer - 1.2).toFixed(2)} - size * 0.25 + 1.5 * step(${RAMP.parapet.toFixed(2)} + 0.8, y));
            vec3 center = vec3(cos(theta) * r, theta / 6.2831853 * ${RAMP.rise.toFixed(2)} + y, -sin(theta) * r);

            vec3 d = normalize(position);
            float turn = age * 1.8 + s1 * 6.28; mat2 rot = mat2(cos(turn), -sin(turn), sin(turn), cos(turn));
            vec3 o = vec3(s1, s2, s3) * 37.0 + vec3(0.0, -age * 1.4, 0.0);
            vec3 q = d; q.xy = rot * q.xy;
            float h = billow(q, o);
            vec3 t = normalize(abs(d.y) < 0.9 ? cross(d, vec3(0, 1, 0)) : cross(d, vec3(1, 0, 0))), b = cross(d, t);
            const float E = 0.10;
            vec3 qt = normalize(d + t * E), qb = normalize(d + b * E); qt.xy = rot * qt.xy; qb.xy = rot * qb.xy;
            float amp = 0.78;
            float ht = billow(qt, o), hb = billow(qb, o);
            vec3 n = normalize(d - (t * (ht - h) + b * (hb - h)) * amp / E / (0.55 + amp * h));
            // Wider than tall, so the bank sits on the deck instead of stacking balls.
            vec3 squash = vec3(1.18, 0.72, 1.18);
            vec3 world = center + d * squash * size * (0.58 + amp * h);
            float floorY = theta / 6.2831853 * ${RAMP.rise.toFixed(2)} + 0.02;
            world.y = max(world.y, floorY);
            vAge = age; vCenter = center; vLocal = d; vNormalL = d; vUv = vec2(h, size); vAo = 1.0;
            project(vec4(world, 1.0), n);
          }`,
        fragment: /* glsl */ `
          in float vAge; in vec3 vCenter;
          /** Puffs stay solid, then break up at the tail. */
          void cut(){
            float hole = fbm2(vLocal.xy * 2.4 + vLocal.z * 1.6 + vCenter.xz * 0.15);
            if (hole < smoothstep(0.74, 1.0, vAge) * 0.62) discard;
          }
          void main(){
            cut();
            vec3 n = normalize(vNormalW);
            if (!gl_FrontFacing) n = -n;
            vec3 soft = normalize(mix(n, vLocal, 0.28));
            float rough = (noise3(vWorld * 2.2) - 0.5) * 0.10;
            float sun = sunVisible(vWorld + n * 0.05, n, 3.0);
            float f = dot(soft, uSun) * 0.70 + soft.y * 0.34 + rough;
            f = mix(min(f, 0.18) + 0.12 * soft.y, f, smoothstep(0.22, 0.68, sun));
            vec3 col = mix(hex(0x7E93BE), hex(0xA9BDD8), smoothstep(-0.10, -0.02, f));
            col = mix(col, hex(0xD0DCEC), smoothstep(0.18, 0.24, f));
            col = mix(col, hex(0xEEF3F8), smoothstep(0.48, 0.54, f));
            col = mix(col, hex(0xFFF8F1), smoothstep(0.76, 0.82, f));
            // Creases between lobes carry the folded look of the reference smoke.
            col = mix(col, hex(0x6D84B2), smoothstep(0.46, 0.20, vUv.x) * 0.72);
            emit(col, n, ${ID.smoke.toFixed(1)});
          }`,
      }),
    [],
  )

  useLayoutEffect(() => ref.current.layers.enable(CASTER_LAYER), [])
  return <mesh ref={ref} geometry={geometry} material={material} frustumCulled={false} />
}
