import * as THREE from 'three'

/**
 * Shut lines and badges, drawn once to a canvas and projected onto the body.
 * Red = ink, green = white highlight, blue = red paint. Two stacked regions:
 * the upper half is the side view (z across, y up), the lower half the plan view
 * (z across, |x| up). The nose region sits at the right of the lower half.
 */
export const SHEET = { z0: -2.5, z1: 2.5, yMax: 1.4, xMax: 1.1 } as const

const W = 4096
const HALF = 1024

export function panelLines() {
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = HALF * 2
  const c = canvas.getContext('2d')!
  c.fillStyle = '#000'
  c.fillRect(0, 0, W, HALF * 2)
  c.globalCompositeOperation = 'lighter'
  c.lineCap = c.lineJoin = 'round'

  const u = (z: number) => ((z - SHEET.z0) / (SHEET.z1 - SHEET.z0)) * W
  const side = (y: number) => HALF - (y / SHEET.yMax) * HALF
  const plan = (x: number) => HALF * 2 - (x / SHEET.xMax) * HALF
  const stroke = (color: string, width: number, v: (n: number) => number, pts: [number, number][], curve = false) => {
    c.strokeStyle = color
    c.lineWidth = width
    c.beginPath()
    c.moveTo(u(pts[0][0]), v(pts[0][1]))
    if (curve) {
      for (let i = 1; i < pts.length - 1; i++) {
        const [z, y] = pts[i]
        const [z1, y1] = pts[i + 1]
        const last = i === pts.length - 2
        c.quadraticCurveTo(u(z), v(y), u(last ? z1 : (z + z1) / 2), v(last ? y1 : (y + y1) / 2))
      }
    } else for (const [z, y] of pts.slice(1)) c.lineTo(u(z), v(y))
    c.stroke()
  }
  const INK = '#f00'
  const SOFT = '#900'
  const LIGHT = '#0f0'

  // Side: door, front wing, rear quarter, skirt, handle, filler.
  stroke(INK, 9, side, [[0.70, 0.925], [0.735, 0.74], [0.735, 0.42], [0.66, 0.285], [-0.42, 0.285], [-0.545, 0.36], [-0.575, 0.60], [-0.49, 0.95]], true)
  stroke(INK, 7, side, [[2.16, 0.555], [1.80, 0.560], [1.72, 0.545]])
  stroke(INK, 7, side, [[-1.72, 0.52], [-2.02, 0.565], [-2.38, 0.575]])
  stroke(SOFT, 7, side, [[1.86, 0.70], [1.20, 0.815], [0.74, 0.842]], true)
  stroke(SOFT, 7, side, [[0.70, 0.842], [-0.40, 0.858], [-1.10, 0.868], [-2.20, 0.890]], true)
  stroke(SOFT, 6, side, [[0.93, 0.272], [-0.92, 0.272]])
  stroke(INK, 7, side, [[-0.30, 0.800], [-0.47, 0.800]])
  stroke(INK, 5, side, [[-0.30, 0.772], [-0.47, 0.772]])
  stroke(INK, 5, side, [[-0.30, 0.800], [-0.30, 0.772]])
  stroke(INK, 5, side, [[-1.42, 0.84], [-1.56, 0.84], [-1.56, 0.73], [-1.42, 0.73], [-1.42, 0.84]])
  // Loose speed strokes like the reference's scratchy highlights.
  stroke(LIGHT, 7, side, [[0.60, 0.245], [-0.55, 0.240]])
  stroke(LIGHT, 4, side, [[0.30, 0.222], [-0.75, 0.216]])
  stroke(LIGHT, 5, side, [[0.60, 0.872], [-0.25, 0.884]])
  stroke(LIGHT, 5, side, [[1.62, 0.758], [1.05, 0.848]])
  stroke(SOFT, 4, side, [[0.50, 0.56], [-0.20, 0.555]])
  stroke(SOFT, 3, side, [[0.36, 0.53], [-0.36, 0.525]])
  stroke(SOFT, 3, side, [[0.10, 0.50], [-0.45, 0.497]])
  stroke(SOFT, 4, side, [[-1.35, 0.955], [-1.90, 0.965]])

  // Plan: bonnet, bootlid, roof gutters, bonnet creases.
  stroke(INK, 9, plan, [[2.150, 0], [2.140, 0.40], [2.06, 0.66], [1.90, 0.735], [1.30, 0.750], [0.80, 0.735], [0.775, 0.70]], true)
  stroke(INK, 7, plan, [[-1.75, 0], [-1.73, 0.55], [-1.82, 0.70], [-2.27, 0.70]], true)
  stroke(SOFT, 7, plan, [[2.02, 0.300], [1.45, 0.345], [0.82, 0.392]])
  stroke(SOFT, 5, plan, [[0.02, 0.555], [-0.45, 0.560], [-1.0, 0.545]])
  stroke(LIGHT, 5, plan, [[1.95, 0.325], [1.50, 0.358]])
  stroke(LIGHT, 4, plan, [[1.70, 0.700], [1.05, 0.708]])
  for (let i = 0; i < 9; i++) {
    const z = 1.05 + i * 0.075
    stroke('#500', 3, plan, [[z, 0.44 + 0.018 * (i % 3)], [z + 0.32, 0.43 + 0.018 * (i % 3) + 0.012]])
  }

  const t = new THREE.CanvasTexture(canvas)
  t.colorSpace = THREE.NoColorSpace
  t.anisotropy = 8
  return t
}
