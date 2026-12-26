import { useTexture } from '@react-three/drei'
import { useFrame, useThree } from '@react-three/fiber'
import { useMemo, useRef } from 'react'
import * as THREE from 'three'
import { ID, paint } from './paint'

const TAN_TOP = 0.3
const TAN_BOTTOM = -0.8

/** The painted bay. Centred on the camera so it behaves as if infinitely far away. */
export function Backdrop() {
  const map = useTexture('/textures/bay.webp', (t) => {
    t.wrapS = THREE.RepeatWrapping
    t.colorSpace = THREE.NoColorSpace
    t.generateMipmaps = false
    t.minFilter = THREE.LinearFilter
  })
  const camera = useThree((s) => s.camera)
  const ref = useRef<THREE.Mesh>(null!)

  const material = useMemo(
    () =>
      paint({
        side: THREE.BackSide,
        uniforms: { uMap: { value: map } },
        fragment: /* glsl */ `
          uniform sampler2D uMap;
          void main(){
            vec3 d = vWorld - cameraPosition;
            float azimuth = atan(-d.z, d.x) + uPsi;
            float t = d.y / length(d.xz);
            // Taking the gradient of an unwrapped angle would seam, so the map has no mips.
            vec2 uv = vec2(azimuth / 6.2831853, (t - (${TAN_BOTTOM.toFixed(2)})) / ${(TAN_TOP - TAN_BOTTOM).toFixed(2)});
            vec3 c = texture(uMap, vec2(uv.x, clamp(uv.y, 0.002, 0.998))).rgb;
            oColor = vec4(c, 1.0);
            oData = vec4(0.0, 0.0, ${ID.sky.toFixed(1)}, 300.0);
          }`,
      }),
    [map],
  )

  useFrame(() => ref.current.position.copy(camera.position))

  return (
    <mesh ref={ref} material={material} renderOrder={-1} frustumCulled={false}>
      <sphereGeometry args={[250, 48, 32]} />
    </mesh>
  )
}
