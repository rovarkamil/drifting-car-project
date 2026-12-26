import { Canvas } from '@react-three/fiber'
import { PerformanceMonitor } from '@react-three/drei'
import { Suspense, useState } from 'react'
import { Backdrop } from './scene/Backdrop'
import { LeadCamera } from './scene/LeadCamera'
import { Palms } from './scene/Palms'
import { Pipeline } from './scene/Pipeline'
import { Ramp } from './scene/Ramp'
import { Skyline } from './scene/Skyline'
import { Smoke } from './scene/Smoke'

const MAX_DPR = Math.min(1.75, window.devicePixelRatio)
const MIN_DPR = Math.min(0.75, MAX_DPR)

export default function App() {
  // Slower GPUs settle at a lower resolution instead of dropping frames.
  const [dpr, setDpr] = useState(MAX_DPR)

  return (
    <Canvas
      flat
      dpr={dpr}
      gl={{ antialias: false, stencil: false, powerPreference: 'high-performance' }}
      fallback={<p className="unsupported">This scene needs WebGL 2. Turn on hardware acceleration in your browser, then reload.</p>}
      aria-label="A Nissan Skyline R34 drifting endlessly up a spiral car park ramp above a bay city"
      role="img"
    >
      <PerformanceMonitor flipflops={2} onDecline={() => setDpr((d) => Math.max(MIN_DPR, d * 0.8))} />
      <Suspense fallback={null}>
        <Backdrop />
        <Ramp />
        <Palms />
        <Skyline />
        <Smoke />
        <LeadCamera />
        <Pipeline />
      </Suspense>
    </Canvas>
  )
}
