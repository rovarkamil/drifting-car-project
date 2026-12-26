import { useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo } from 'react'
import * as THREE from 'three'
import { advance, loop } from './loop'
import { CASTER_LAYER, NO_SHADOW, shared } from './paint'
import { RAMP } from './world'

const SHADOW_SIZE = 2048

/** Kuwahara brushwork, ink lines from ids/normals/depth, then a light grade. */
const COMPOSITE = /* glsl */ `
precision highp float;
uniform sampler2D tColor; uniform sampler2D tData; uniform vec2 uPixel; uniform float uScale; uniform float uReveal;
in vec2 vUv; out vec4 outColor;

vec3 brushed(vec2 uv, float r){
  vec3 best = vec3(0.0); float low = 1e9;
  for (int q = 0; q < 4; q++){
    vec2 dir = vec2((q & 1) == 0 ? -1.0 : 1.0, q < 2 ? -1.0 : 1.0);
    vec3 sum = vec3(0.0), sq = vec3(0.0);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++){
      vec3 c = texture(tColor, uv + dir * vec2(i, j) * uPixel * r).rgb; sum += c; sq += c * c;
    }
    sum /= 16.0; float v = dot(abs(sq / 16.0 - sum * sum), vec3(1.0));
    if (v < low){ low = v; best = sum; }
  }
  return best;
}
float inkWeight(float id){
  if (id > 9.5) return 0.95;
  if (id > 3.5) return 0.30;
  if (id > 2.5) return 0.32;
  if (id > 0.5) return 0.42;
  return 0.0;
}
void main(){
  vec4 d = texture(tData, vUv);
  bool car = d.z > 9.5;
  vec3 raw = texture(tColor, vUv).rgb;
  vec3 col = car ? raw : (d.z < 0.5 ? raw : mix(raw, brushed(vUv, uScale), 0.85));

  vec2 w = uPixel * uScale * (car ? 0.75 : 0.65);
  vec4 a = texture(tData, vUv + w * vec2(-1, -1)), b = texture(tData, vUv + w * vec2(1, 1));
  vec4 c = texture(tData, vUv + w * vec2(-1, 1)), e = texture(tData, vUv + w * vec2(1, -1));
  float idEdge = clamp(abs(a.z - b.z) + abs(c.z - e.z), 0.0, 1.0);
  float normalEdge = smoothstep(0.42, 0.80, length(a.xy - b.xy) + length(c.xy - e.xy));
  float near = min(min(a.w, b.w), min(c.w, e.w));
  float bend = abs(a.w + b.w - 2.0 * d.w) + abs(c.w + e.w - 2.0 * d.w);
  float depthEdge = smoothstep(0.012, 0.030, bend / near);
  // The surface in front owns the line.
  float owner = a.w <= near + 1e-4 ? a.z : b.w <= near + 1e-4 ? b.z : c.w <= near + 1e-4 ? c.z : e.z;
  bool smoke = owner > 3.5 && owner < 9.5;
  float line = max(idEdge, max(depthEdge, smoke ? 0.0 : normalEdge)) * inkWeight(owner);
  line *= smoothstep(70.0, 25.0, near);
  vec3 ink = smoke ? vec3(0.30, 0.38, 0.60) : owner > 9.5 ? vec3(0.085, 0.065, 0.15) : vec3(0.19, 0.17, 0.33);
  col = mix(col, ink, line);

  vec2 p = vUv - 0.5;
  col *= 1.0 - dot(p, p) * 0.16;
  col = mix(vec3(0.80, 0.84, 0.92), col, uReveal);
  outColor = vec4(col, 1.0);
}
`

export function Pipeline() {
  const { gl, scene, camera, size, viewport } = useThree()
  const get = useThree((s) => s.get)

  const rig = useMemo(() => {
    const shadowTarget = new THREE.WebGLRenderTarget(SHADOW_SIZE, SHADOW_SIZE, {
      depthTexture: new THREE.DepthTexture(SHADOW_SIZE, SHADOW_SIZE, THREE.UnsignedIntType),
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
    })
    const light = new THREE.OrthographicCamera(-24, 24, 17, -17, 1, 130)
    light.layers.set(CASTER_LAYER)
    const target = new THREE.Vector3(RAMP.car - 1, 1, 3)
    light.position.copy(target).addScaledVector(shared.uSun.value, 70)
    light.lookAt(target)
    light.updateMatrixWorld()
    shared.uShadowMatrix.value.multiplyMatrices(light.projectionMatrix, light.matrixWorldInverse)

    const main = new THREE.WebGLRenderTarget(4, 4, { count: 2, samples: 4, type: THREE.HalfFloatType })
    main.textures[1].minFilter = main.textures[1].magFilter = THREE.NearestFilter

    const quad = new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        depthTest: false,
        depthWrite: false,
        uniforms: {
          tColor: { value: main.textures[0] },
          tData: { value: main.textures[1] },
          uPixel: { value: new THREE.Vector2() },
          uScale: { value: 1 },
          uReveal: { value: 0 },
        },
        vertexShader: 'out vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
        fragmentShader: COMPOSITE,
      }),
    )
    quad.frustumCulled = false
    return { shadowTarget, light, main, quad, flat: new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1) }
  }, [])

  useEffect(() => {
    const w = Math.round(size.width * viewport.dpr)
    const h = Math.round(size.height * viewport.dpr)
    rig.main.setSize(w, h)
    const u = rig.quad.material.uniforms
    u.uPixel.value.set(1 / w, 1 / h)
    // Lines and strokes keep the same visual weight whatever the resolution.
    u.uScale.value = Math.max(0.75, Math.min(w, h * 1.4) / 1080)
  }, [rig, size, viewport.dpr])

  useEffect(
    () => () => {
      rig.shadowTarget.dispose()
      rig.main.dispose()
      rig.quad.geometry.dispose()
      rig.quad.material.dispose()
    },
    [rig],
  )

  useEffect(() => {
    // Lets the capture script step single frames; stripped from production builds.
    if (import.meta.env.DEV) Object.assign(loop, { get })
  }, [get])

  useFrame((_, delta) => {
    advance(delta)
    shared.uPsi.value = loop.psi
    shared.uPhase.value = loop.phase
  }, -1)

  // Priority 1 hands the render loop over to this component.
  useFrame((_, delta) => {
    const reveal = rig.quad.material.uniforms.uReveal
    reveal.value = loop.frozen === null ? Math.min(1, reveal.value + Math.min(delta, 0.05) * 1.6) : 1

    shared.uShadowPass.value = 1
    shared.uShadow.value = NO_SHADOW
    gl.setRenderTarget(rig.shadowTarget)
    gl.clear()
    gl.render(scene, rig.light)

    shared.uShadowPass.value = 0
    shared.uShadow.value = rig.shadowTarget.depthTexture!
    gl.setRenderTarget(rig.main)
    gl.clear()
    gl.render(scene, camera)

    gl.setRenderTarget(null)
    gl.render(rig.quad, rig.flat)
  }, 1)

  return null
}
