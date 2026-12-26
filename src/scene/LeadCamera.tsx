import { useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'
import { wave } from './loop'
import { onRamp } from './world'

const LEAD = 0.455
const target = new THREE.Vector3()

/** Front three-quarter chase from ahead: outer lane, looking back down the ramp. */
export function LeadCamera() {
  const camera = useThree((s) => s.camera) as THREE.PerspectiveCamera

  useFrame(({ size }) => {
    const aspect = size.width / size.height
    const [x, y, z] = onRamp(LEAD + 0.012 * wave(4, 1), 20.5 + 0.18 * wave(6), 3.45 + 0.10 * wave(10, 2))
    camera.position.set(x, y, z)
    target.set(18.45 + 0.10 * wave(8, 0.6), 1.52 + 0.05 * wave(14), 0.2)
    camera.lookAt(target)
    camera.rotateZ(-0.055 + 0.008 * wave(6, 0.4))

    // Tall screens keep the whole car in frame by widening vertically.
    const half = Math.tan(THREE.MathUtils.degToRad(20))
    const fov = 2 * THREE.MathUtils.radToDeg(Math.atan(Math.max(half, (half * 0.86) / aspect)))
    camera.fov = Math.min(fov, 72)
    camera.near = 0.3
    camera.far = 400
    const inspect = import.meta.env.DEV && (window as { __cam?: number[] }).__cam
    if (inspect) {
      camera.position.fromArray(inspect)
      camera.lookAt(inspect[3], inspect[4], inspect[5])
      camera.fov = inspect[6]
    }
    camera.updateProjectionMatrix()
  })

  return null
}
