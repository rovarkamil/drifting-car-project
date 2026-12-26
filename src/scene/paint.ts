import * as THREE from 'three'

/** Object ids written to the data buffer. The ink pass draws a line where they change. */
export const ID = { sky: 0, deck: 1, building: 2, palm: 3, smoke: 4, car: 10 } as const

const blank = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1)
blank.needsUpdate = true
export const NO_SHADOW = blank

/** Uniform objects shared by reference across every material. */
export const shared = {
  uShadow: { value: blank as THREE.Texture },
  uShadowMatrix: { value: new THREE.Matrix4() },
  uShadowPass: { value: 0 },
  uSun: { value: new THREE.Vector3(0.80, 0.57, 0.20).normalize() },
  uPsi: { value: 0 },
  uPhase: { value: 0 },
  /** Car position (x, z) and yaw, for the contact shade under it. */
  uCar: { value: new THREE.Vector3() },
}

export const NOISE = /* glsl */ `
float hash21(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float hash31(vec3 p){ p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
float noise2(vec2 p){
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), f.x), mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), f.x), f.y);
}
float noise3(vec3 p){
  vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3(1,0,0)), f.x), mix(hash31(i + vec3(0,1,0)), hash31(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(hash31(i + vec3(0,0,1)), hash31(i + vec3(1,0,1)), f.x), mix(hash31(i + vec3(0,1,1)), hash31(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm2(vec2 p){ return noise2(p) * 0.55 + noise2(p * 2.1 + 7.3) * 0.28 + noise2(p * 4.3 + 1.9) * 0.17; }
`

const VERTEX_HEAD = /* glsl */ `
uniform float uPhase; uniform float uPsi;
out vec3 vWorld; out vec3 vNormalW; out vec3 vLocal; out vec3 vNormalL; out vec2 vUv; out float vDepth; out float vAo;
void project(vec4 world, vec3 normalW){
  vWorld = world.xyz; vNormalW = normalW;
  vec4 view = viewMatrix * world; vDepth = -view.z;
  gl_Position = projectionMatrix * view;
}
`

const VERTEX_DEFAULT = /* glsl */ `
void main(){
  vLocal = position; vNormalL = normal; vUv = uv;
  #ifdef USE_COLOR
    vAo = color.r;
  #else
    vAo = 1.0;
  #endif
  #ifdef USE_INSTANCING
    mat4 m = modelMatrix * instanceMatrix;
  #else
    mat4 m = modelMatrix;
  #endif
  project(m * vec4(position, 1.0), normalize(mat3(m) * normal));
}
`

const FRAGMENT_HEAD = /* glsl */ `
precision highp float;
uniform sampler2D uShadow; uniform mat4 uShadowMatrix; uniform float uShadowPass;
uniform vec3 uSun; uniform float uPsi; uniform float uPhase; uniform vec3 uCar;
in vec3 vWorld; in vec3 vNormalW; in vec3 vLocal; in vec3 vNormalL; in vec2 vUv; in float vDepth; in float vAo;
layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oData;

const vec2 TAPS[8] = vec2[8](vec2(-0.7,-0.4), vec2(0.2,-0.9), vec2(0.8,-0.3), vec2(0.5,0.6), vec2(-0.3,0.9), vec2(-0.9,0.3), vec2(0.1,0.1), vec2(-0.2,-0.3));
/** 1 in sun, 0 in cast shadow. */
float sunVisible(vec3 p, vec3 n, float spread){
  vec3 q = (uShadowMatrix * vec4(p + n * 0.035, 1.0)).xyz * 0.5 + 0.5;
  if (any(lessThan(q, vec3(0.0))) || any(greaterThan(q, vec3(1.0)))) return 1.0;
  float s = 0.0; vec2 px = spread / vec2(textureSize(uShadow, 0));
  for (int i = 0; i < 8; i++) s += step(q.z - 0.0007, texture(uShadow, q.xy + TAPS[i] * px).r);
  return s / 8.0;
}
void emit(vec3 color, vec3 n, float id){
  oColor = vec4(color, 1.0);
  oData = vec4((mat3(viewMatrix) * n).xy, id, vDepth);
}
vec3 hex(int c){ return vec3(float((c >> 16) & 255), float((c >> 8) & 255), float(c & 255)) / 255.0; }
`

type Options = {
  fragment: string
  /** Replaces the default vertex main(). Must set the varyings and call project(). */
  vertex?: string
  uniforms?: Record<string, THREE.IUniform>
  side?: THREE.Side
  vertexColors?: boolean
}

/** A cel material: sunlight, noise and the ink buffer are provided, `fragment` paints. */
export function paint({ fragment, vertex, uniforms = {}, side = THREE.FrontSide, vertexColors = false }: Options) {
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side,
    vertexColors,
    uniforms: { ...shared, ...uniforms },
    vertexShader: VERTEX_HEAD + NOISE + (vertex ?? VERTEX_DEFAULT),
    fragmentShader:
      FRAGMENT_HEAD +
      NOISE +
      fragment.replace(/void main\(\)\s*\{/, 'void main(){ if (uShadowPass > 0.5) { SHADOW_CUT oColor = vec4(1.0); oData = vec4(0.0); return; }')
        .replace('SHADOW_CUT', fragment.includes('void cut()') ? 'cut();' : ''),
  })
}

/** Objects on this layer cast shadows. */
export const CASTER_LAYER = 1
