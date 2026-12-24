import * as THREE from 'three'
import { CAMERA_LABELS, type LightboxConfig } from '../types/studio'

export interface LightboxSolidPanel {
  id: string
  label: string
  min: THREE.Vector3
  max: THREE.Vector3
}

export interface LightboxMetrics {
  calibrated: boolean
  apRatio: number
  pmRatio: number
  gOverLRatio: number
  apRatioCi: [number, number]
  gOverLRatioCi: [number, number]
  gMm: number
  apMm: number
  pmMm: number
  widthMm: number
  depthMm: number
  heightMm: number
  openingWidthMm: number
  openingHeightMm: number
  baseEdgeToThresholdMm: number
  yawDeg: number
  originXMm: number
  originYMm: number
}

export interface BuiltLightboxScene {
  root: THREE.Group
  cavityFrame: THREE.Group
  solidPanels: LightboxSolidPanel[]
  metrics: LightboxMetrics
  cameraPreset: {
    pos: THREE.Vector3
    target: THREE.Vector3
  }
  sideCameraPreset: {
    pos: THREE.Vector3
    target: THREE.Vector3
  }
  topCameraPreset: {
    pos: THREE.Vector3
    target: THREE.Vector3
  }
}

export interface RobotLinkSample {
  linkName: string
  label: string
  mesh: THREE.Mesh
  localPoints: THREE.Vector3[]
}

export interface ClearanceResult {
  distanceMm: number
  colliding: boolean
  linkName: string
  linkLabel: string
  panelId: string
  panelLabel: string
  robotPointWorld: THREE.Vector3
  panelPointWorld: THREE.Vector3
}

export const LINK_LABELS: Record<string, string> = {
  link1: '底座转台 (link1)',
  link2: '大臂 (link2)',
  link3: '小臂 (link3)',
  link4: '腕俯仰段 (link4)',
  link5: '腕旋转段 (link5)',
  camera_link: CAMERA_LABELS.wrist,
  gripper_base_link: '夹爪基座',
  gripper_link: '夹爪主体',
  left_jaw_link: '左指尖',
  right_jaw_link: '右指尖',
}

/** Robot base outer right-edge midpoint in URDF mm (base_link.STL X_max = +55.69 mm, Y = 0, Z = 0). */
export const BASE_RIGHT_MID_X_MM = 55.7
export { MOUNT_HALF_X_MM, MOUNT_HALF_Y_MM, MOUNT_THICKNESS_MM } from '../types/studio'

/** Convert URDF millimeter coordinates (x, y, z) into Three.js meters (x, z, -y) / 1000. */
export function urdfMmToThree(xMm: number, yMm: number, zMm: number): THREE.Vector3 {
  return new THREE.Vector3(xMm / 1000, zMm / 1000, -yMm / 1000)
}

function makeTextSprite(text: string, color = '#e2e8f0', bg = 'rgba(15, 23, 42, 0.82)'): THREE.Sprite {
  const canvas = document.createElement('canvas')
  const ctx = canvas.getContext('2d')
  canvas.width = 256
  canvas.height = 64
  if (ctx) {
    ctx.fillStyle = bg
    ctx.beginPath()
    ctx.roundRect(6, 8, 244, 48, 10)
    ctx.fill()
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)'
    ctx.lineWidth = 2
    ctx.stroke()
    ctx.fillStyle = color
    ctx.font = 'bold 26px ui-monospace, SFMono-Regular, Menlo, monospace'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(text, 128, 33)
  }
  const tex = new THREE.CanvasTexture(canvas)
  tex.needsUpdate = true
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false })
  const sprite = new THREE.Sprite(mat)
  sprite.scale.set(0.068, 0.017, 1)
  sprite.renderOrder = 10
  return sprite
}

function buildDoubleArrow(
  start: THREE.Vector3,
  end: THREE.Vector3,
  color: number,
  headLen = 0.012,
  headWidth = 0.006,
): THREE.Group {
  const grp = new THREE.Group()
  const dir = new THREE.Vector3().subVectors(end, start)
  const len = dir.length()
  if (len < 1e-4) return grp

  const lineGeo = new THREE.BufferGeometry().setFromPoints([start.clone(), end.clone()])
  const lineMat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 })
  grp.add(new THREE.Line(lineGeo, lineMat))

  const unit = dir.clone().normalize()
  const coneGeo = new THREE.ConeGeometry(headWidth * 0.55, headLen, 10)
  const coneMat = new THREE.MeshBasicMaterial({ color })

  const tipEnd = new THREE.Mesh(coneGeo, coneMat)
  tipEnd.position.copy(end).addScaledVector(unit, -headLen * 0.5)
  tipEnd.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), unit)
  grp.add(tipEnd)

  const tipStart = new THREE.Mesh(coneGeo, coneMat)
  tipStart.position.copy(start).addScaledVector(unit, headLen * 0.5)
  tipStart.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), unit.clone().negate())
  grp.add(tipStart)

  return grp
}

function buildDashedLoop(points: THREE.Vector3[], color: number, dashSize = 0.01, gapSize = 0.006): THREE.Line {
  const closed = [...points, points[0].clone()]
  const geo = new THREE.BufferGeometry().setFromPoints(closed)
  const mat = new THREE.LineDashedMaterial({
    color,
    dashSize,
    gapSize,
    transparent: true,
    opacity: 0.92,
  })
  const line = new THREE.Line(geo, mat)
  line.computeLineDistances()
  return line
}

function addSolidBoxMesh(
  parent: THREE.Group,
  min: THREE.Vector3,
  max: THREE.Vector3,
  mat: THREE.Material,
  edgeColor: number | null = null,
  dashedEdge = false,
): void {
  const size = new THREE.Vector3().subVectors(max, min)
  if (size.x <= 1e-5 || size.y <= 1e-5 || size.z <= 1e-5) return
  const center = new THREE.Vector3().addVectors(min, max).multiplyScalar(0.5)
  const geo = new THREE.BoxGeometry(size.x, size.y, size.z)
  const mesh = new THREE.Mesh(geo, mat)
  mesh.position.copy(center)
  parent.add(mesh)

  if (edgeColor !== null) {
    const edgesGeo = new THREE.EdgesGeometry(geo)
    const edgeMat = dashedEdge
      ? new THREE.LineDashedMaterial({ color: edgeColor, dashSize: 0.008, gapSize: 0.006, transparent: true, opacity: 0.55 })
      : new THREE.LineBasicMaterial({ color: edgeColor, transparent: true, opacity: 0.6 })
    const lines = new THREE.LineSegments(edgesGeo, edgeMat)
    if (dashedEdge) lines.computeLineDistances()
    lines.position.copy(center)
    parent.add(lines)
  }
}

/**
 * Build open-front lightbox scene strictly from URDF planar placement formulas:
 *   P = O + g*n, M = P + (0.5*W - AP)*t, A = M - 0.5*W*t, B = M + 0.5*W*t,
 *   D = A + L*n, C = B + L*n, FloorCenter = M + 0.5*L*n.
 * Separates interior floor, hollow green passable entrance, solid panels, outer shell, and desktop distance arrows.
 */
export function buildLightboxScene(cfg: LightboxConfig): BuiltLightboxScene {
  const root = new THREE.Group()
  const yawRad = THREE.MathUtils.degToRad(cfg.yaw_deg || 0)

  // Horizontal unit vectors in URDF mm: n (entrance -> back wall), t (A -> B)
  const nx = Math.cos(yawRad)
  const ny = Math.sin(yawRad)
  const tx = Math.sin(yawRad)
  const ty = -Math.cos(yawRad)

  const W = Math.max(80, cfg.width_mm)
  const L = Math.max(80, cfg.depth_mm)
  const H = Math.max(80, cfg.height_mm)
  const z0 = cfg.floor_z_mm
  const g = cfg.calibrated ? cfg.g_mm : cfg.g_over_l_ratio * L
  // 灯箱横轴中点 M 默认对齐底座中点 (Y = 0)，X/Y 偏移直接以 origin_x_mm / origin_y_mm 为准
  const ap = 0.5 * W
  const pm = 0

  // 统一原点 R0 = 底座右侧中点 (URDF X=+55.7mm, Y=0, Z=0)，其 Y=0 轴即底座中点连线
  const baseRightX = BASE_RIGHT_MID_X_MM
  const baseRightY = 0
  const Ox = baseRightX + cfg.origin_x_mm
  const Oy = baseRightY + cfg.origin_y_mm
  const Px = Ox + g * nx
  const Py = Oy + g * ny
  const Mx = Px
  const My = Py

  const Ax = Mx - 0.5 * W * tx
  const Ay = My - 0.5 * W * ty
  const Bx = Mx + 0.5 * W * tx
  const By = My + 0.5 * W * ty
  const Dx = Ax + L * nx
  const Dy = Ay + L * ny
  const Cx = Bx + L * nx
  const Cy = By + L * ny

  // Local frame centered at M on interior floor z0; local +X = n, +Y = up, +Z = t
  const cavityFrame = new THREE.Group()
  cavityFrame.position.copy(urdfMmToThree(Mx, My, z0))
  cavityFrame.rotation.y = yawRad
  root.add(cavityFrame)

  const wM = W / 1000
  const lM = L / 1000
  const hM = H / 1000
  const hW = wM / 2
  const wt = Math.max(0.002, cfg.wall_thickness_mm / 1000)
  const ft = Math.max(0.002, cfg.floor_thickness_mm / 1000)
  const thH = Math.max(0, Math.min(hM * 0.4, cfg.threshold_height_mm / 1000))
  const thD = Math.max(0.002, cfg.threshold_depth_mm / 1000)
  const fL = Math.max(0, Math.min(wM * 0.35, cfg.frame_left_width_mm / 1000))
  const fR = Math.max(0, Math.min(wM * 0.35, cfg.frame_right_width_mm / 1000))
  const cDrop = Math.max(0, Math.min(hM - thH - 0.02, cfg.curtain_drop_mm / 1000))
  const openTopY = Math.max(thH + 0.02, hM - cDrop)
  const openMinZ = -hW + fL
  const openMaxZ = hW - fR

  // 1. Interior floor quad (ABCD): light-blue translucent surface + solid inner border line
  const floorQuad = new THREE.Mesh(
    new THREE.PlaneGeometry(lM, wM),
    new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.14,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  )
  floorQuad.rotation.x = -Math.PI / 2
  floorQuad.position.set(lM / 2, 0.0008, 0)
  cavityFrame.add(floorQuad)

  const innerFloorLoop = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0.0014, -hW), // A
    new THREE.Vector3(0, 0.0014, +hW), // B
    new THREE.Vector3(lM, 0.0014, +hW), // C
    new THREE.Vector3(lM, 0.0014, -hW), // D
    new THREE.Vector3(0, 0.0014, -hW), // A
  ])
  cavityFrame.add(
    new THREE.Line(innerFloorLoop, new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.95 })),
  )

  // 2. Passable open entrance (hollow green dashed rectangle — strictly NOT a collision panel)
  const openingLoop = buildDashedLoop(
    [
      new THREE.Vector3(-0.0005, thH, openMinZ),
      new THREE.Vector3(-0.0005, thH, openMaxZ),
      new THREE.Vector3(-0.0005, openTopY, openMaxZ),
      new THREE.Vector3(-0.0005, openTopY, openMinZ),
    ],
    0x34d399,
    0.011,
    0.007,
  )
  cavityFrame.add(openingLoop)

  // 3. Separate solid panels (used for both visual rendering and exact 3D mesh-to-panel distance)
  const solidPanels: LightboxSolidPanel[] = [
    {
      id: 'floor',
      label: '底板实体',
      min: new THREE.Vector3(0, -ft, -(hW + wt)),
      max: new THREE.Vector3(lM + wt, 0, hW + wt),
    },
    {
      id: 'left_wall',
      label: '左侧壁',
      min: new THREE.Vector3(0, 0, -(hW + wt)),
      max: new THREE.Vector3(lM + wt, hM, -hW),
    },
    {
      id: 'right_wall',
      label: '右侧壁',
      min: new THREE.Vector3(0, 0, hW),
      max: new THREE.Vector3(lM + wt, hM, hW + wt),
    },
    {
      id: 'back_wall',
      label: '后壁',
      min: new THREE.Vector3(lM, 0, -hW),
      max: new THREE.Vector3(lM + wt, hM, hW),
    },
    {
      id: 'top_plate',
      label: '顶板',
      min: new THREE.Vector3(-thD, hM, -(hW + wt)),
      max: new THREE.Vector3(lM + wt, hM + wt, hW + wt),
    },
    {
      id: 'threshold',
      label: '入口下沿门槛(AB)',
      min: new THREE.Vector3(-thD, -ft, -(hW + wt)),
      max: new THREE.Vector3(0, thH, hW + wt),
    },
    {
      id: 'left_frame',
      label: '入口左框条',
      min: new THREE.Vector3(-thD, thH, -(hW + wt)),
      max: new THREE.Vector3(0, hM, openMinZ),
    },
    {
      id: 'right_frame',
      label: '入口右框条',
      min: new THREE.Vector3(-thD, thH, openMaxZ),
      max: new THREE.Vector3(0, hM, hW + wt),
    },
    {
      id: 'top_curtain',
      label: '入口上方横帘',
      min: new THREE.Vector3(-thD, openTopY, openMinZ),
      max: new THREE.Vector3(0, hM, openMaxZ),
    },
  ]

  const uncalibratedDashed = !cfg.calibrated
  const wallMat = new THREE.MeshStandardMaterial({
    color: 0x1e293b,
    roughness: 0.78,
    metalness: 0.12,
    transparent: true,
    opacity: 0.32,
    depthWrite: false,
  })
  const thresholdMat = new THREE.MeshStandardMaterial({
    color: 0xe2e8f0,
    roughness: 0.5,
    metalness: 0.1,
    transparent: true,
    opacity: 0.78,
  })
  const frameMat = new THREE.MeshStandardMaterial({
    color: 0x0f172a,
    roughness: 0.85,
    metalness: 0.1,
    transparent: true,
    opacity: 0.62,
    depthWrite: false,
  })
  const floorSolidMat = new THREE.MeshStandardMaterial({
    color: 0x0f172a,
    roughness: 0.85,
    metalness: 0.15,
    transparent: true,
    opacity: 0.45,
    depthWrite: false,
  })

  for (const p of solidPanels) {
    if (p.id === 'threshold') {
      addSolidBoxMesh(cavityFrame, p.min, p.max, thresholdMat, 0xf8fafc, false)
    } else if (p.id === 'left_frame' || p.id === 'right_frame' || p.id === 'top_curtain') {
      addSolidBoxMesh(cavityFrame, p.min, p.max, frameMat, uncalibratedDashed ? 0x94a3b8 : 0x64748b, uncalibratedDashed)
    } else if (p.id === 'floor') {
      addSolidBoxMesh(cavityFrame, p.min, p.max, floorSolidMat, uncalibratedDashed ? 0x64748b : 0x38bdf8, uncalibratedDashed)
    } else {
      addSolidBoxMesh(cavityFrame, p.min, p.max, wallMat, uncalibratedDashed ? 0x94a3b8 : 0x475569, uncalibratedDashed)
    }
  }

  // Outer shell silhouette outline (distinct from inner cavity, grey dashed when uncalibrated)
  const outerGeo = new THREE.BoxGeometry(lM + wt + thD, hM + wt + ft, wM + 2 * wt)
  const outerEdges = new THREE.EdgesGeometry(outerGeo)
  const outerMat = uncalibratedDashed
    ? new THREE.LineDashedMaterial({ color: 0x94a3b8, dashSize: 0.014, gapSize: 0.009, transparent: true, opacity: 0.5 })
    : new THREE.LineBasicMaterial({ color: 0x64748b, transparent: true, opacity: 0.6 })
  const outerWire = new THREE.LineSegments(outerEdges, outerMat)
  if (uncalibratedDashed) outerWire.computeLineDistances()
  outerWire.position.set((lM + wt - thD) / 2, (hM + wt - ft) / 2, 0)
  cavityFrame.add(outerWire)

  // 4. Desktop fixed distance arrows & corner markers (R0=底座右侧中点, O, P, M, A, B, C, D)
  const deskZ = 3.0 // 3mm above workshop floor for crisp rendering
  const r0Pos = urdfMmToThree(baseRightX, baseRightY, deskZ)
  const oPos = urdfMmToThree(Ox, Oy, deskZ)
  const pPos = urdfMmToThree(Px, Py, deskZ)
  const mPos = urdfMmToThree(Mx, My, deskZ)
  const aPos = urdfMmToThree(Ax, Ay, z0 + 4)
  const bPos = urdfMmToThree(Bx, By, z0 + 4)
  const cPos = urdfMmToThree(Cx, Cy, z0 + 4)
  const dPos = urdfMmToThree(Dx, Dy, z0 + 4)

  // Visible unified origin marker on base right-edge midpoint (0, 0, 0)
  const r0Ring = new THREE.Mesh(
    new THREE.RingGeometry(0.007, 0.012, 24),
    new THREE.MeshBasicMaterial({ color: 0x34d399, side: THREE.DoubleSide }),
  )
  r0Ring.rotation.x = -Math.PI / 2
  r0Ring.position.copy(r0Pos)
  root.add(r0Ring)
  const r0Label = makeTextSprite('原点(0,0) 底座右侧中点', '#6ee7b7', 'rgba(6, 78, 59, 0.82)')
  r0Label.scale.set(0.095, 0.022, 1)
  r0Label.position.copy(r0Pos).add(new THREE.Vector3(0, 0.022, 0.018))
  root.add(r0Label)

  // If user shifted origin_x_mm / origin_y_mm away from R0, draw dashed offset guide from R0 -> O
  const hasOriginOffset = Math.hypot(cfg.origin_x_mm, cfg.origin_y_mm) > 1.0
  if (hasOriginOffset) {
    const offsetLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([r0Pos.clone(), oPos.clone()]),
      new THREE.LineDashedMaterial({ color: 0x34d399, dashSize: 0.008, gapSize: 0.005, transparent: true, opacity: 0.85 }),
    )
    offsetLine.computeLineDistances()
    root.add(offsetLine)
    const fmt = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(0)}`
    const offLabel = makeTextSprite(`偏移(${fmt(cfg.origin_x_mm)},${fmt(cfg.origin_y_mm)})`, '#6ee7b7', 'rgba(6, 78, 59, 0.82)')
    offLabel.scale.set(0.088, 0.019, 1)
    offLabel.position.copy(r0Pos).lerp(oPos, 0.5).add(new THREE.Vector3(0, 0.015, 0))
    root.add(offLabel)

    // Lightbox shifted reference marker O
    const oRing = new THREE.Mesh(
      new THREE.RingGeometry(0.006, 0.01, 24),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide }),
    )
    oRing.rotation.x = -Math.PI / 2
    oRing.position.copy(oPos)
    root.add(oRing)
  }

  // O -> M double arrow ("底座右侧中点 -> 灯箱入口横轴中点 M")
  root.add(buildDoubleArrow(oPos, mPos, 0xf59e0b))
  const opLabel = makeTextSprite(
    cfg.calibrated ? `OM ${g.toFixed(0)}mm` : `OM≈${cfg.g_over_l_ratio.toFixed(2)}L(未标定)`,
    '#fcd34d',
  )
  opLabel.position.copy(oPos).lerp(mPos, 0.5).add(new THREE.Vector3(0, 0.014, -0.016))
  root.add(opLabel)

  // Base right-edge -> threshold front distance (since O starts at base right-edge midpoint!)
  const thresholdFrontMm = cfg.origin_x_mm + g * nx - cfg.threshold_depth_mm
  const baseEdgeToThresholdMm = Math.max(0, thresholdFrontMm)

  // Corner sprites A, B, C, D, M (and O only when offset from R0)
  const cornerMarkers: [string, THREE.Vector3, string][] = [
    ['A', aPos, '#7dd3fc'],
    ['B', bPos, '#7dd3fc'],
    ['C', cPos, '#94a3b8'],
    ['D', dPos, '#94a3b8'],
    ['M', mPos, '#c4b5fd'],
  ]
  if (hasOriginOffset) {
    cornerMarkers.push(['O', oPos, '#fcd34d'])
  }
  for (const [txt, pt, col] of cornerMarkers) {
    const sp = makeTextSprite(txt, col, 'rgba(15, 23, 42, 0.72)')
    sp.scale.set(0.024, 0.014, 1)
    sp.position.copy(pt).add(new THREE.Vector3(0, 0.016, 0))
    root.add(sp)
  }

  // Synchronized camera presets rotated by yaw_deg
  const n3 = urdfMmToThree(nx * 1000, ny * 1000, 0).normalize()
  const t3 = urdfMmToThree(tx * 1000, ty * 1000, 0).normalize()
  const floorCenter3 = urdfMmToThree(Mx + 0.5 * L * nx, My + 0.5 * L * ny, z0 + H * 0.42)
  const entranceCenter3 = urdfMmToThree(Mx, My, z0 + H * 0.45)
  const midScene3 = urdfMmToThree(Ox + (g + L * 0.35) * nx, Oy + (g + L * 0.35) * ny, z0 + H * 0.42)

  const cameraPreset = {
    pos: entranceCenter3.clone().addScaledVector(n3, -0.34).addScaledVector(t3, 0.28).add(new THREE.Vector3(0, 0.18, 0)),
    target: floorCenter3.clone(),
  }
  // Side view looking strictly along -t3 so lower white threshold & upper black curtain gap is unmistakably visible
  const sideCameraPreset = {
    pos: entranceCenter3.clone().addScaledVector(t3, 0.56).add(new THREE.Vector3(0, 0.03, 0)),
    target: midScene3.clone(),
  }
  const topCameraPreset = {
    pos: midScene3.clone().add(new THREE.Vector3(0, 0.72, 0.008)),
    target: new THREE.Vector3(midScene3.x, 0.02, midScene3.z),
  }

  cavityFrame.updateMatrixWorld(true)
  root.updateMatrixWorld(true)

  return {
    root,
    cavityFrame,
    solidPanels,
    metrics: {
      calibrated: cfg.calibrated,
      apRatio: 0.5,
      pmRatio: 0,
      gOverLRatio: cfg.calibrated ? g / L : cfg.g_over_l_ratio,
      apRatioCi: cfg.ap_ratio_ci,
      gOverLRatioCi: cfg.g_over_l_ratio_ci,
      gMm: g,
      apMm: ap,
      pmMm: pm,
      widthMm: W,
      depthMm: L,
      heightMm: H,
      openingWidthMm: Math.max(0, (openMaxZ - openMinZ) * 1000),
      openingHeightMm: Math.max(0, (openTopY - thH) * 1000),
      baseEdgeToThresholdMm,
      yawDeg: cfg.yaw_deg,
      originXMm: cfg.origin_x_mm,
      originYMm: cfg.origin_y_mm,
    },
    cameraPreset,
    sideCameraPreset,
    topCameraPreset,
  }
}

/** Extract a fast, representative local vertex cloud (strided + extremal vertices) from a link mesh. */
export function sampleLinkVertices(mesh: THREE.Mesh, maxSamples = 180): THREE.Vector3[] {
  const posAttr = mesh.geometry.getAttribute('position')
  if (!posAttr || posAttr.count === 0) return []
  const count = posAttr.count
  const stride = Math.max(1, Math.floor(count / maxSamples))
  const pts: THREE.Vector3[] = []

  // Track exact 6 axis-extremal vertices so fingertips/edges are never missed by striding
  let minX = Infinity
  let maxX = -Infinity
  let minY = Infinity
  let maxY = -Infinity
  let minZ = Infinity
  let maxZ = -Infinity
  let iMinX = 0
  let iMaxX = 0
  let iMinY = 0
  let iMaxY = 0
  let iMinZ = 0
  let iMaxZ = 0

  for (let i = 0; i < count; i++) {
    const x = posAttr.getX(i)
    const y = posAttr.getY(i)
    const z = posAttr.getZ(i)
    if (x < minX) { minX = x; iMinX = i }
    if (x > maxX) { maxX = x; iMaxX = i }
    if (y < minY) { minY = y; iMinY = i }
    if (y > maxY) { maxY = y; iMaxY = i }
    if (z < minZ) { minZ = z; iMinZ = i }
    if (z > maxZ) { maxZ = z; iMaxZ = i }
    if (i % stride === 0) {
      pts.push(new THREE.Vector3(x, y, z))
    }
  }
  for (const idx of new Set([iMinX, iMaxX, iMinY, iMaxY, iMinZ, iMaxZ])) {
    pts.push(new THREE.Vector3(posAttr.getX(idx), posAttr.getY(idx), posAttr.getZ(idx)))
  }
  return pts
}

const _tmpWorld = new THREE.Vector3()
const _tmpLocal = new THREE.Vector3()
const _tmpClamp = new THREE.Vector3()
const _invLightbox = new THREE.Matrix4()

/**
 * Compute exact minimum 3D Euclidean distance from sampled robot link meshes (arms, wrist camera,
 * gripper, jaw tips) to all solid lightbox panels. Passing through the hollow entrance does NOT collide.
 */
export function computeRobotLightboxClearance(
  linkSamples: RobotLinkSample[],
  built: BuiltLightboxScene | null,
): ClearanceResult | null {
  if (!built || !linkSamples.length || !built.solidPanels.length) return null

  built.cavityFrame.updateMatrixWorld(true)
  _invLightbox.copy(built.cavityFrame.matrixWorld).invert()

  let bestDistSq = Infinity
  let bestLink: RobotLinkSample | null = null
  let bestPanel: LightboxSolidPanel | null = null
  const bestRobotLocal = new THREE.Vector3()
  const bestPanelLocal = new THREE.Vector3()

  for (const sample of linkSamples) {
    sample.mesh.updateMatrixWorld(false)
    const matW = sample.mesh.matrixWorld
    const pts = sample.localPoints
    for (let i = 0; i < pts.length; i++) {
      _tmpWorld.copy(pts[i]).applyMatrix4(matW)
      _tmpLocal.copy(_tmpWorld).applyMatrix4(_invLightbox)

      for (let p = 0; p < built.solidPanels.length; p++) {
        const panel = built.solidPanels[p]
        _tmpClamp.copy(_tmpLocal).clamp(panel.min, panel.max)
        const dSq = _tmpLocal.distanceToSquared(_tmpClamp)
        if (dSq < bestDistSq) {
          bestDistSq = dSq
          bestLink = sample
          bestPanel = panel
          bestRobotLocal.copy(_tmpLocal)
          bestPanelLocal.copy(_tmpClamp)
          if (bestDistSq === 0) break
        }
      }
      if (bestDistSq === 0) break
    }
    if (bestDistSq === 0) break
  }

  if (!bestLink || !bestPanel) return null
  const distM = Math.sqrt(bestDistSq)
  return {
    distanceMm: distM * 1000,
    colliding: distM <= 0.0005,
    linkName: bestLink.linkName,
    linkLabel: bestLink.label,
    panelId: bestPanel.id,
    panelLabel: bestPanel.label,
    robotPointWorld: bestRobotLocal.clone().applyMatrix4(built.cavityFrame.matrixWorld),
    panelPointWorld: bestPanelLocal.clone().applyMatrix4(built.cavityFrame.matrixWorld),
  }
}
