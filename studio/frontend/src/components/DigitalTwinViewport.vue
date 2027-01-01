<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import URDFLoader, { type URDFRobot } from 'urdf-loader'
import {
  Box,
  Maximize,
  Minimize,
  PanelRightOpen,
  Scan,
  TriangleAlert,
  Crosshair,
  Eraser,
  Pause,
  Play,
  RotateCcw,
  Route,
  X,
} from 'lucide-vue-next'
import {
  computeTcpThreeMeters,
  isFactoryControl,
  DEFAULT_LIGHTBOX_CONFIG,
  type LightboxConfig,
  type PhotoPlan,
  type TelemetrySnapshot,
  type TrajectoryDetail,
} from '../types/studio'
import {
  buildLightboxScene,
  computeRobotLightboxClearance,
  LINK_LABELS,
  MOUNT_THICKNESS_MM,
  sampleLinkVertices,
  type BuiltLightboxScene,
  type ClearanceResult,
  type RobotLinkSample,
} from '../utils/lightboxGeometry'
import { buildMountPlate, buildTableScene } from '../utils/openTableGeometry'
import { printSpec } from '../utils/tableLayout'
import type { SortRisk, TableConfig } from '../services/colorSort'

const props = withDefaults(
  defineProps<{
    risk?: SortRisk
    armVisible: boolean
    photo: boolean
    plan?: PhotoPlan
    table?: TableConfig|null
    telemetry: TelemetrySnapshot
    realJoints: Record<string, number>
    hasLastRealPose: boolean
    reference: Record<string, number>
    fresh: boolean
    selected: number
    live: boolean
    panel: boolean
    presenting: boolean
    ghostUrdfJoints: Record<string, number> | null
    ghostActive: boolean
    previewTrajectory: TrajectoryDetail | null
    singlePreview?: boolean
    lightboxConfig?: LightboxConfig
  }>(),
  {
    lightboxConfig: () => DEFAULT_LIGHTBOX_CONFIG,
  },
)

const emit = defineEmits<{
  (e: 'reviewed'): void
  (e: 'toggle-present'): void
  (e: 'show-panel'): void
  (e: 'fps', value: number): void
}>()

const containerRef = ref<HTMLDivElement | null>(null)
const loading = ref(true)
const loadError = ref('')
const loadedMeshCount = ref(0)
const cube = ref<HTMLElement>()
const axes = ref<SVGSVGElement>()
const showLightbox = ref(true)
const showTable = ref(true)
let board:THREE.Group|null=null
const inspection = ref(false)
const ghostMaterials = new Set<THREE.MeshStandardMaterial>()
let environment: THREE.WebGLRenderTarget | null = null
let autoFit = true
const views = { iso: '透视', front: '正视', side: '侧视', top: '俯视', lightbox: '灯箱' }
type View = keyof typeof views | 'back' | 'left'
const view = ref<View | 'free'>('iso')
const showTrail = ref(true)

// Trajectory 3D preview player state
const previewPlaying = ref(true)
const previewFrameIdx = ref(0)
let previewAccum = 0

// Three.js objects kept in shallowRef to avoid Vue deep reactivity overhead
const rendererRef = shallowRef<THREE.WebGLRenderer | null>(null)
const sceneRef = shallowRef<THREE.Scene | null>(null)
const cameraRef = shallowRef<THREE.PerspectiveCamera | null>(null)
const controlsRef = shallowRef<OrbitControls | null>(null)
const realRobotRef = shallowRef<URDFRobot | null>(null)
const ghostRobotRef = shallowRef<URDFRobot | null>(null)
const lightboxBuiltRef = shallowRef<BuiltLightboxScene | null>(null)
const realClearanceLineRef = shallowRef<THREE.Line | null>(null)
const realClearanceStartDotRef = shallowRef<THREE.Mesh | null>(null)
const realClearanceEndDotRef = shallowRef<THREE.Mesh | null>(null)
const previewClearanceLineRef = shallowRef<THREE.Line | null>(null)
const trailLineRef = shallowRef<THREE.Line | null>(null)
const plannedLineRef = shallowRef<THREE.Line | null>(null)
const tcpMarkerRef = shallowRef<THREE.Group | null>(null)
const ghostTcpMarkerRef = shallowRef<THREE.Mesh | null>(null)

const realLinkSamples: RobotLinkSample[] = []
const ghostLinkSamples: RobotLinkSample[] = []
const realClearance = ref<ClearanceResult | null>(null)
const previewClearance = ref<ClearanceResult | null>(null)
let lastClearanceUiAt = 0

const JOINT_KEYS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'left_jaw_joint', 'right_jaw_joint'] as const

const currentJointValues: Record<string, number> = {
  joint1: 0,
  joint2: 0,
  joint3: 0,
  joint4: 0,
  joint5: 0,
  left_jaw_joint: 0,
  right_jaw_joint: 0,
}

const targetJointValues: Record<string, number> = { ...currentJointValues }
const realLinkMaterials = new Map<string, THREE.MeshStandardMaterial[]>()

// Live TCP trail ring buffer
const MAX_TRAIL_POINTS = 260
function setPolyline(line: THREE.Line, points: THREE.Vector3[]) {
  // setFromPoints cannot grow an existing position attribute.
  if (line.geometry.getAttribute('position')?.count !== points.length) {
    line.geometry.dispose()
    line.geometry = new THREE.BufferGeometry()
  }
  line.geometry.setFromPoints(points)
}
const trailPoints: THREE.Vector3[] = []

let animId = 0
let resizeObserver: ResizeObserver | null = null
let lastFrameTime = performance.now()
let fpsFrames = 0
let fpsLastSample = performance.now()

const anyLimitWarning = computed(() => props.telemetry.limit_status.some((s) => s === 'warn' || s === 'limit'))

const liveCommandedGhostActive = computed(
  () =>
    !props.previewTrajectory &&
    !(props.ghostActive && props.ghostUrdfJoints) &&
    props.fresh &&
    Boolean(props.telemetry.commanded_urdf_joints),
)

const stateBadge = computed(() => {
  const s = props.telemetry.state
  switch (s) {
    case 'IDLE_MONITOR':
      if (isFactoryControl(props.telemetry.firmware)) return '原厂控制'
      if (props.telemetry.firmware?.mode !== 'following') return '实时位置'
      return props.telemetry.firmware.aligning ? '正在平滑对齐' : '正在跟随主臂'
    case 'JOG_CONTROL':
      return '实机调整中'
    case 'TELEOP_RECORD':
      return '抓取示教中'
    case 'TRAJ_PLAYBACK':
      return '轨迹执行中'
    case 'EXTERNAL_TASK':
      return '任务运行中'
    case 'ESTOP':
      return props.telemetry.firmware?.mode === 'locked' ? '已锁定' : '急停未确认'
    default:
      return '从臂未连接'
  }
})

// Sync incoming WebSocket telemetry (or frozen pre-disconnect pose) to target joint angles
watch(
  () => (props.fresh || props.hasLastRealPose ? props.realJoints : props.reference),
  (joints) => {
    if (!joints) return
    if (loading.value) Object.assign(currentJointValues, joints)
    for (const key of JOINT_KEYS) {
      if (typeof joints[key] === 'number' && Number.isFinite(joints[key])) {
        targetJointValues[key] = joints[key]
      }
    }
  },
  { deep: true, immediate: true },
)

watch(
  [() => props.telemetry.limit_status, () => props.selected, () => props.fresh, loading, () => props.plan?.collision],
  ([statuses, selected, fresh]) => {
    for (const [name, materials] of realLinkMaterials) {
      const idx =
        name.includes('jaw') || name.includes('gripper')
          ? 5
          : ['link1', 'link2', 'link3', 'link4', 'link5'].indexOf(name)
      const status = fresh ? statuses[idx] : 'ok'
      const color =
        props.risk?.first===name || props.risk?.second===name || status === 'limit' || props.plan?.collision?.includes(name)
          ? 0xef3333
          : status === 'warn'
            ? 0xf5a524
            : selected >= 0 && idx === selected
              ? 0x237bff
              : 0
      for (const m of materials) {
        m.emissive.setHex(color)
        if (props.risk && color) m.color.setHex(0xb91528)
        m.emissiveIntensity = color ? 0.6 : 0
      }
    }
  },
)

watch([liveCommandedGhostActive, loading], ([commanded]) => {
  const hex = commanded ? 0xffa323 : 0x438bff
  for (const m of ghostMaterials) {
    m.color.setHex(hex)
    m.emissive.setHex(hex)
  }
  const marker = ghostTcpMarkerRef.value
  if (marker) (marker.material as THREE.MeshBasicMaterial).color.setHex(hex)
})

watch(showTable,visible=>{
  if(board)board.visible=visible
  if(autoFit)fitRobot()
})
watch(()=>props.table,()=>{
  rebuildLightboxInScene(props.lightboxConfig)
  if(view.value==='lightbox'&&props.table)setCameraPreset('iso')
  else if(autoFit)fitRobot()
})
watch(showLightbox, (visible) => {
  if (lightboxBuiltRef.value) lightboxBuiltRef.value.root.visible = visible
  if (!visible) {
    if (realClearanceLineRef.value) realClearanceLineRef.value.visible = false
    if (realClearanceStartDotRef.value) realClearanceStartDotRef.value.visible = false
    if (realClearanceEndDotRef.value) realClearanceEndDotRef.value.visible = false
    if (previewClearanceLineRef.value) previewClearanceLineRef.value.visible = false
  }
})

watch(
  () => props.lightboxConfig,
  (cfg) => {
    rebuildLightboxInScene(cfg)
  },
  { deep: true },
)

watch(
  () => props.fresh,
  (ok) => {
    if (!ok) {
      inspection.value = false
      return
    }
    // Never draw a motion from the example pose or across a gap in feedback.
    clearTrail()
    Object.assign(currentJointValues, targetJointValues)
    const robot = realRobotRef.value
    if (robot && autoFit) {
      for (const key of JOINT_KEYS) robot.setJointValue(key, currentJointValues[key])
      fitRobot()
    }
  },
  { flush: 'post' },
)

// The arm can extend beyond the initial framing during handover. Keep manual camera angles intact.
watch(
  () => props.fresh && props.telemetry.firmware?.mode === 'following' && !props.telemetry.firmware.aligning,
  (following) => {
    if (following && autoFit) fitRobot()
  },
)

let previousLamp = false
watch(
  () => props.photo,
  (active) => {
    if (active) previousLamp = showLightbox.value
    showLightbox.value = active || previousLamp
    inspection.value = false
    autoFit = true
  },
)
watch([() => props.photo, () => props.plan?.plan_id, () => props.plan?.collision], () => {
  rebuildLightboxInScene(props.lightboxConfig)
  if (autoFit) fitRobot()
})

const lightboxMetrics = computed(() => lightboxBuiltRef.value?.metrics ?? null)
const isPlanPreview = computed(
  () => props.singlePreview || !!(props.plan?.state === 'ready' && props.plan.trajectory && props.previewTrajectory === props.plan.trajectory),
)
const PREVIEW_SPEED_MULTIPLIER = 1.68

watch(showTrail, (visible) => {
  if (trailLineRef.value) trailLineRef.value.visible = visible
})

watch(
  () => props.previewTrajectory,
  (traj) => {
    previewFrameIdx.value = 0
    previewPlaying.value = true
    previewAccum = 0
    rebuildPlannedTrajectoryLine(traj ?? (props.plan?.state === 'executing' ? (props.plan.trajectory ?? null) : null))
  },
)

watch(
  () => props.plan?.state,
  (state) => {
    if (state === 'executing') rebuildPlannedTrajectoryLine(props.plan?.trajectory ?? null)
    else if (!props.previewTrajectory) rebuildPlannedTrajectoryLine(null)
  },
)

function togglePhoto() {
  if (previewFrameIdx.value === (props.previewTrajectory?.sampled_urdf.length ?? 0) - 1) previewFrameIdx.value = 0
  previewPlaying.value = !previewPlaying.value
}

function openInspection() {
  inspection.value = true
  showLightbox.value = true
}

function clearTrail() {
  trailPoints.length = 0
  if (trailLineRef.value) {
    setPolyline(trailLineRef.value, [])
  }
}

// A sphere enclosing the whole sheet leaves the rig tiny in top view.
// Fit the two boxes separately, reserving space below for the view controls.
function fitPrintedTable(cam: THREE.PerspectiveCamera, direction: THREE.Vector3,
                         target: THREE.Vector3, robotBox: THREE.Box3, boardBox: THREE.Box3) {
  const right = new THREE.Vector3().crossVectors(cam.up, direction).normalize()
  const up = new THREE.Vector3().crossVectors(direction, right)
  const slope = Math.tan(THREE.MathUtils.degToRad(cam.fov / 2))
  const top = .91 * slope
  const bottom = slope * (1 - Math.min(.55, 150 / (containerRef.value?.clientHeight || 540)))
  const side = slope * cam.aspect * .84
  let high = -Infinity, low = Infinity, distance = 0
  for (const {min,max} of [robotBox,boardBox]) {
    for (const x of [min.x,max.x]) for (const y of [min.y,max.y]) for (const z of [min.z,max.z]) {
      const point = new THREE.Vector3(x,y,z).sub(target)
      const depth = point.dot(direction)
      distance = Math.max(distance, depth + Math.abs(point.dot(right)) / side)
      high = Math.max(high, point.dot(up) + depth * top)
      low = Math.min(low, point.dot(up) - depth * bottom)
    }
  }
  target.addScaledVector(up, (high * bottom + low * top) / (top + bottom))
  cam.position.copy(target).addScaledVector(direction, Math.max(distance, (high - low) / (top + bottom)))
}

const boardSpec = computed(() => printSpec(props.table))

function fitRobot() {
  const cam = cameraRef.value,
    ctrl = controlsRef.value,
    robot = realRobotRef.value
  if (!cam || !ctrl || !robot || loading.value) return
  const box = new THREE.Box3().setFromObject(robot)
  if (ghostRobotRef.value?.visible) box.expandByObject(ghostRobotRef.value)
  if (lightboxBuiltRef.value?.root.visible) box.expandByObject(lightboxBuiltRef.value.cavityFrame)
  const printed = board?.visible && !props.risk && boardSpec.value
  const robotBox = printed ? box.clone() : null
  if (board?.visible && !props.risk) box.expandByObject(board)
  // Keep the problem area large enough to see even with an oversized board.
  if (props.risk && board?.visible) {
    for (const p of [props.risk.first_xyz,props.risk.second_xyz]) {
      if(p) box.expandByPoint(board.children[0].localToWorld(new THREE.Vector3(p[0],p[2],-p[1])))
    }
  }
  if (box.isEmpty()) return
  const direction = cam.position.clone().sub(ctrl.target).normalize()
  if (view.value === 'iso') {
    if (printed) direction.set(.32,.92,1).normalize()
    else if (props.photo) direction.set(-.45,.4,1).normalize()
  }
  const center = box.getCenter(new THREE.Vector3())
  ctrl.target.copy(center)
  if (robotBox && board) {
    fitPrintedTable(cam,direction,ctrl.target,robotBox,new THREE.Box3().setFromObject(board))
  } else {
    const radius = box.getSize(new THREE.Vector3()).length() / 2
    const halfFov = THREE.MathUtils.degToRad(cam.fov / 2)
    const fov = Math.min(halfFov, Math.atan(Math.tan(halfFov) * cam.aspect))
    cam.position
      .copy(center)
      .addScaledVector(direction, (radius * (view.value === 'iso' && cam.aspect > 1.3 ? 0.94 : 1.06)) / Math.sin(fov))
  }
  ctrl.update()
  autoFit = true
}

function setCameraPreset(preset: View) {
  const cam = cameraRef.value,
    ctrl = controlsRef.value
  if (!cam || !ctrl) return
  view.value = preset
  if (preset === 'lightbox' && lightboxBuiltRef.value) {
    showLightbox.value = true
    inspection.value = props.fresh
    autoFit = false
    const p = lightboxBuiltRef.value.cameraPreset
    ctrl.target.copy(p.target)
    cam.position.copy(p.pos)
    ctrl.update()
    return
  }
  const directions: Record<string, [number, number, number]> = {
    iso: [0.54, 0.39, 1],
    front: [1, 0, 0],
    side: [0, 0, 1],
    top: [0, 1, 0.001],
    back: [-1, 0, 0],
    left: [0, 0, -1],
  }
  cam.position.copy(ctrl.target).add(new THREE.Vector3(...directions[preset]))
  fitRobot()
}

function addPhotoTarget(root: THREE.Group) {
  if (!props.photo || !props.plan?.target) return
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.014, 0.002, 10, 36),
    new THREE.MeshBasicMaterial({ color: props.plan.collision ? 0xff3848 : 0x37f899, depthTest: false, transparent: true }),
  )
  ring.renderOrder = 9
  ring.position.set(...computeTcpThreeMeters(props.plan.target))
  root.add(ring)
}

function disposeWorkArea() {
  const old = lightboxBuiltRef.value?.root ?? board
  if (old) {
    old.removeFromParent()
    old.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Sprite) {
        obj.geometry.dispose()
        for (const mat of [obj.material].flat()) {
          mat.map?.dispose()
          mat.dispose()
        }
      }
    })
  }
  board=null
  lightboxBuiltRef.value=null
}

function rebuildLightboxInScene(cfg: LightboxConfig) {
  const scene = sceneRef.value
  if (!scene) return
  disposeWorkArea()
  if(props.table) {
    inspection.value=false
    realClearance.value=previewClearance.value=null
    for(const mesh of [realClearanceLineRef,realClearanceStartDotRef,realClearanceEndDotRef,previewClearanceLineRef]){
      if(mesh.value)mesh.value.visible=false
    }
    // The board mesh is in mm with a base offset. Keep the target in world metres.
    board = new THREE.Group()
    board.add(buildTableScene(props.table,props.risk))
    addPhotoTarget(board)
    board.visible=showTable.value
    scene.add(board)
    return
  }
  const built = buildLightboxScene(cfg)
  if (props.photo) {
    for (const child of built.root.children) child.visible = child === built.cavityFrame
    for (const panel of built.solidPanels) {
      if (!props.plan?.collision?.includes(panel.id)) continue
      const block = new THREE.Mesh(
        new THREE.BoxGeometry(...panel.max.clone().sub(panel.min).toArray()),
        new THREE.MeshBasicMaterial({ color: 0xff3848, transparent: true, opacity: 0.72 }),
      )
      block.position.copy(panel.min).lerp(panel.max, 0.5)
      built.cavityFrame.add(block)
    }
    addPhotoTarget(built.root)
  }
  built.root.visible = showLightbox.value
  scene.add(built.root)
  lightboxBuiltRef.value = built
}

function rebuildPlannedTrajectoryLine(traj: TrajectoryDetail | null) {
  const line = plannedLineRef.value
  if (!line) return
  if (!traj || !traj.sampled_urdf.length) {
    setPolyline(line, [])
    line.visible = false
    return
  }
  const pts = traj.sampled_urdf.map((u) => {
    const [x, y, z] = computeTcpThreeMeters(u)
    return new THREE.Vector3(x, y, z)
  })
  setPolyline(line, pts)
  line.visible = true
}

function materialForLink(name: string) {
  const rubber = name.includes('jaw')
  const polymer = name === 'camera_link' || name === 'gripper_link'
  const steel = ['base_link', 'link1', 'link4', 'gripper_base_link'].includes(name)
  return new THREE.MeshStandardMaterial({
    color: rubber ? 0x252b32 : polymer ? 0x394452 : steel ? 0x778391 : 0xc1cdda,
    roughness: rubber ? 0.86 : polymer ? 0.57 : steel ? 0.3 : 0.36,
    metalness: rubber ? 0 : polymer ? 0.08 : steel ? 0.78 : 0.38,
    envMapIntensity: 0.85,
  })
}

function createGhostMaterial(): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x0284c7,
    emissiveIntensity: 0.5,
    transparent: true,
    opacity: 0.34,
    roughness: 0.25,
    metalness: 0.15,
    depthWrite: false,
  })
}

function initScene() {
  const el = containerRef.value
  if (!el) return

  const width = Math.max(el.clientWidth, 320)
  const height = Math.max(el.clientHeight, 240)

  const scene = new THREE.Scene()
  scene.background = new THREE.Color(0x20262e)
  scene.fog = new THREE.FogExp2(0x20262e, 0.36)

  const camera = new THREE.PerspectiveCamera(42, width / height, 0.01, 15)
  camera.position.set(0.37, 0.335, 0.5)

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5))
  renderer.setSize(width, height)
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1.02
  const studio = new RoomEnvironment()
  const pmrem = new THREE.PMREMGenerator(renderer)
  environment = pmrem.fromScene(studio, 0.04)
  scene.environment = environment.texture
  studio.dispose()
  pmrem.dispose()
  el.appendChild(renderer.domElement)

  const controls = new OrbitControls(camera, renderer.domElement)
  controls.addEventListener('start', () => {
    autoFit = false
    view.value = 'free'
  })
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.target.set(0.1, 0.14, 0.0)
  controls.minDistance = 0.16
  controls.maxDistance = 2.2
  controls.maxPolarAngle = Math.PI * 0.495
  controls.update()

  // Studio 3-point industrial lighting
  const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95)
  scene.add(hemiLight)

  const keyLight = new THREE.DirectionalLight(0xfff6e8, 2.15)
  keyLight.position.set(0.7, 1.25, 0.85)
  keyLight.castShadow = true
  keyLight.shadow.mapSize.set(2048, 2048)
  keyLight.shadow.camera.near = 0.1
  keyLight.shadow.camera.far = 4.0
  const d = 0.75
  keyLight.shadow.camera.left = -d
  keyLight.shadow.camera.right = d
  keyLight.shadow.camera.top = d
  keyLight.shadow.camera.bottom = -d
  keyLight.shadow.bias = -0.0005
  scene.add(keyLight)

  const rimLight = new THREE.DirectionalLight(0xb7d7ff, 1.35)
  rimLight.position.set(-0.8, 0.65, -0.7)
  scene.add(rimLight)

  // The workbench supports the plate. Keep both overlays below base_link.
  const benchY = -MOUNT_THICKNESS_MM / 1000
  const benchGeo = new THREE.CircleGeometry(6, 96)
  const benchMat = new THREE.MeshStandardMaterial({
    color: props.risk?.first==='table'||props.risk?.second==='table'?0x712a37:0x14191f,
    roughness: 0.85,
    metalness: 0.1,
    envMapIntensity: 0.17,
  })
  const bench = new THREE.Mesh(benchGeo, benchMat)
  bench.rotation.x = -Math.PI / 2
  bench.position.y = benchY
  bench.receiveShadow = true
  scene.add(bench)

  const gridMajor = new THREE.GridHelper(4, 80, 0x8c9db3, 0x697c92)
  gridMajor.material.transparent = true
  gridMajor.material.opacity = 0.23
  gridMajor.position.y = benchY + 0.0002
  scene.add(gridMajor)

  // A soft footprint grounds the base without altering the manufacturer's mesh.
  const shade = document.createElement('canvas')
  shade.width = shade.height = 128
  const ctx = shade.getContext('2d')!
  const gradient = ctx.createRadialGradient(64, 64, 8, 64, 64, 64)
  gradient.addColorStop(0, 'rgba(2,4,8,0.8)')
  gradient.addColorStop(1, 'rgba(2,4,8,0)')
  ctx.fillStyle = gradient
  ctx.fillRect(0, 0, 128, 128)
  const footprint = new THREE.Mesh(
    new THREE.PlaneGeometry(0.23, 0.21),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(shade), transparent: true, depthWrite: false }),
  )
  footprint.rotation.x = -Math.PI / 2
  footprint.position.y = benchY + 0.0004
  scene.add(footprint)

  // Real-time 3D minimum mesh-to-panel clearance connectors (separate Real vs Preview layers)
  const realClrLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.95 }),
  )
  realClrLine.frustumCulled = false
  realClrLine.visible = false
  scene.add(realClrLine)
  realClearanceLineRef.value = realClrLine

  const dotGeo = new THREE.SphereGeometry(0.0045, 12, 12)
  const realDotStart = new THREE.Mesh(dotGeo, new THREE.MeshBasicMaterial({ color: 0x34d399 }))
  const realDotEnd = new THREE.Mesh(dotGeo, new THREE.MeshBasicMaterial({ color: 0xf59e0b }))
  realDotStart.visible = false
  realDotEnd.visible = false
  scene.add(realDotStart, realDotEnd)
  realClearanceStartDotRef.value = realDotStart
  realClearanceEndDotRef.value = realDotEnd

  const previewClrLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineDashedMaterial({
      color: 0x38bdf8,
      dashSize: 0.007,
      gapSize: 0.005,
      transparent: true,
      opacity: 0.85,
    }),
  )
  previewClrLine.frustumCulled = false
  previewClrLine.visible = false
  scene.add(previewClrLine)
  previewClearanceLineRef.value = previewClrLine

  // Real TCP marker triad
  const tcpMarker = new THREE.Group()
  const tcpBall = new THREE.Mesh(
    new THREE.SphereGeometry(0.007, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0x34d399 }),
  )
  tcpMarker.add(tcpBall)
  tcpMarker.add(new THREE.AxesHelper(0.045))
  scene.add(tcpMarker)
  tcpMarkerRef.value = tcpMarker

  // Ghost TCP marker
  const ghostTcp = new THREE.Mesh(
    new THREE.SphereGeometry(0.008, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 }),
  )
  ghostTcp.visible = false
  scene.add(ghostTcp)
  ghostTcpMarkerRef.value = ghostTcp

  // Real-time TCP trail (green)
  const trailLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.78 }),
  )
  trailLine.frustumCulled = false
  scene.add(trailLine)
  trailLineRef.value = trailLine

  // Planned trajectory curve (glowing sky cyan)
  const plannedLine = new THREE.Line(
    new THREE.BufferGeometry(),
    new THREE.LineBasicMaterial({ color: 0x39ebea, transparent: true, opacity: 0.96, depthTest: false }),
  )
  plannedLine.frustumCulled = false
  plannedLine.visible = false
  scene.add(plannedLine)
  plannedLineRef.value = plannedLine

  sceneRef.value = scene
  cameraRef.value = camera
  rendererRef.value = renderer
  controlsRef.value = controls

  // Build open-front lightbox from current config (uncalibrated preview ratios or measured mm)
  rebuildLightboxInScene(props.lightboxConfig)

  // Shared STL geometry cache so Real & Ghost robots download the 11 STL files ONLY ONCE
  const stlLoader = new STLLoader()
  const geometryCache = new Map<string, Promise<THREE.BufferGeometry>>()

  function loadStlGeometryCached(url: string): Promise<THREE.BufferGeometry> {
    const existing = geometryCache.get(url)
    if (existing) return existing
    const promise = new Promise<THREE.BufferGeometry>((resolve, reject) => {
      stlLoader.load(
        url,
        (geo) => {
          geo.computeVertexNormals()
          loadedMeshCount.value += 1
          resolve(geo)
        },
        undefined,
        (err) => reject(err),
      )
    })
    geometryCache.set(url, promise)
    return promise
  }

  function loadRobotInstance(isGhost: boolean): Promise<URDFRobot> {
    return new Promise((resolve, reject) => {
      const loader = new URDFLoader()
      loader.workingPath = '/urdf/'
      loader.loadMeshCb = (path, _manager, onComplete) => {
        const cleanUrl = path.startsWith('/') || path.startsWith('http') ? path : `/urdf/${path.replace(/^\.\//, '')}`
        loadStlGeometryCached(cleanUrl)
          .then((geo) => {
            const fileName = cleanUrl.split('/').pop() ?? ''
            const linkGuess = fileName.replace(/\.stl$/i, '')
            const mat = isGhost ? createGhostMaterial() : materialForLink(linkGuess)
            if (isGhost) ghostMaterials.add(mat)
            const mesh = new THREE.Mesh(geo, mat)
            const samplePts = linkGuess !== 'base_link' ? sampleLinkVertices(mesh) : []
            if (!isGhost) {
              mesh.castShadow = true
              mesh.receiveShadow = true
              const list = realLinkMaterials.get(linkGuess) ?? []
              list.push(mat)
              realLinkMaterials.set(linkGuess, list)
              if (samplePts.length > 0) {
                realLinkSamples.push({
                  linkName: linkGuess,
                  label: LINK_LABELS[linkGuess] ?? linkGuess,
                  mesh,
                  localPoints: samplePts,
                })
              }
            } else if (samplePts.length > 0) {
              ghostLinkSamples.push({
                linkName: linkGuess,
                label: LINK_LABELS[linkGuess] ?? linkGuess,
                mesh,
                localPoints: samplePts,
              })
            }
            // URDFLoader replaces a bare mesh's material with its URDF color.
            onComplete(new THREE.Group().add(mesh))
          })
          .catch((err) => onComplete(null, err))
      }
      loader.load(
        '/urdf/nexarm.urdf',
        (robot) => {
          // Disable URDF static limit clipping so real servo telemetry & prismatic jaws always move freely
          for (const j of Object.values(robot.joints)) {
            ;(j as unknown as { ignoreLimits?: boolean }).ignoreLimits = true
          }
          // Convert ROS Z-up URDF to Three.js Y-up
          robot.rotation.x = -Math.PI / 2
          robot.updateMatrixWorld(true)
          resolve(robot)
        },
        undefined,
        (err) => reject(err),
      )
    })
  }

  // Load real robot first, then instantiate ghost robot from cached STL geometries
  loadRobotInstance(false)
    .then((realRobot) => {
      realRobot.add(buildMountPlate(props.risk?.first==='固定座'||props.risk?.second==='固定座'))
      scene.add(realRobot)
      realRobotRef.value = realRobot
      return loadRobotInstance(true)
    })
    .then((ghostRobot) => {
      ghostRobot.visible = false
      scene.add(ghostRobot)
      ghostRobotRef.value = ghostRobot
      return Promise.all(geometryCache.values())
    })
    .then(() => {
      for (const key of JOINT_KEYS) realRobotRef.value?.setJointValue(key, targetJointValues[key])
      loading.value = false
      if (props.singlePreview) rebuildPlannedTrajectoryLine(props.previewTrajectory)
      setCameraPreset('iso')
    })
    .catch((err) => {
      loadError.value = `URDF 模型加载失败: ${String(err)}`
      loading.value = false
    })

  // Resize observer
  resizeObserver = new ResizeObserver((entries) => {
    for (const entry of entries) {
      const w = Math.max(entry.contentRect.width, 100)
      const h = Math.max(entry.contentRect.height, 100)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      renderer.setSize(w, h)
      if (autoFit) fitRobot()
    }
  })
  resizeObserver.observe(el)

  const lastCamera = new THREE.Matrix4()
  // 60 FPS Render & Digital Twin Interpolation Loop
  const animate = (now: number) => {
    animId = requestAnimationFrame(animate)
    const dt = Math.min((now - lastFrameTime) / 1000, 0.1)
    lastFrameTime = now

    fpsFrames += 1
    if (now - fpsLastSample >= 500) {
      emit('fps', Math.round((fpsFrames * 1000) / (now - fpsLastSample)))
      fpsFrames = 0
      fpsLastSample = now
    }

    // 1. Smoothly drive Real Robot towards live WebSocket joint targets
    const realRobot = realRobotRef.value
    if (realRobot) {
      const alpha = loading.value ? 1 : Math.min(1, dt * 22)
      for (const key of JOINT_KEYS) {
        currentJointValues[key] += (targetJointValues[key] - currentJointValues[key]) * alpha
        realRobot.setJointValue(key, currentJointValues[key])
      }
      const [tx, ty, tz] = computeTcpThreeMeters(currentJointValues)
      if (tcpMarkerRef.value) {
        tcpMarkerRef.value.position.set(tx, ty, tz)
      }
      if (showTrail.value && props.fresh) {
        const lastPt = trailPoints[trailPoints.length - 1]
        if (!lastPt || lastPt.distanceToSquared(new THREE.Vector3(tx, ty, tz)) > 0.000016) {
          trailPoints.push(new THREE.Vector3(tx, ty, tz))
          if (trailPoints.length > MAX_TRAIL_POINTS) trailPoints.shift()
          if (trailLineRef.value) setPolyline(trailLineRef.value, trailPoints)
        }
      }
    }

    // 2. Drive Ghost Preview Robot (Trajectory Preview takes precedence over Jog Ghost)
    const ghostRobot = ghostRobotRef.value
    if (ghostRobot) {
      let ghostJoints: Record<string, number> | null = null
      const traj = props.previewTrajectory
      if (traj && traj.sampled_urdf.length > 0) {
        if (
          previewPlaying.value &&
          (!isPlanPreview.value || (props.armVisible && !document.hidden)) &&
          traj.sampled_urdf.length > 1
        ) {
          const stepHz = props.singlePreview ? traj.fps :
            (traj.sampled_urdf.length / Math.max(0.1, traj.duration_s)) * PREVIEW_SPEED_MULTIPLIER
          previewAccum += dt * stepHz
          if (previewAccum >= 1) {
            const steps = Math.floor(previewAccum)
            previewAccum -= steps
            const n = traj.sampled_urdf.length
            if (isPlanPreview.value && previewFrameIdx.value + steps >= n - 1) {
              previewFrameIdx.value = n - 1
              previewPlaying.value = false
              emit('reviewed')
            } else previewFrameIdx.value = (previewFrameIdx.value + steps) % n
          }
        }
        const safeIdx = Math.max(0, Math.min(traj.sampled_urdf.length - 1, previewFrameIdx.value))
        ghostJoints = traj.sampled_urdf[safeIdx]
      } else if (props.ghostActive && props.ghostUrdfJoints) {
        ghostJoints = props.ghostUrdfJoints
      } else if (liveCommandedGhostActive.value && props.telemetry.commanded_urdf_joints) {
        // 运动执行时单独用琥珀色虚影渲染指令目标，实体模型始终仅由真实回读驱动
        ghostJoints = props.telemetry.commanded_urdf_joints
      }

      if (ghostJoints) {
        ghostRobot.visible = true
        for (const key of JOINT_KEYS) {
          if (typeof ghostJoints[key] === 'number') {
            ghostRobot.setJointValue(key, ghostJoints[key])
          }
        }
        if (ghostTcpMarkerRef.value) {
          const [gx, gy, gz] = computeTcpThreeMeters(ghostJoints)
          ghostTcpMarkerRef.value.position.set(gx, gy, gz)
          ghostTcpMarkerRef.value.visible = true
        }
      } else {
        ghostRobot.visible = false
        if (ghostTcpMarkerRef.value) ghostTcpMarkerRef.value.visible = false
      }
    }

    // 3. Real-time 3D minimum mesh-to-panel clearance (Measured Actual vs Trajectory/Ghost Preview layered separately)
    const builtLb = lightboxBuiltRef.value
    if (builtLb && now - lastClearanceUiAt >= 80) {
      realRobot?.updateMatrixWorld(true)
      ghostRobot?.updateMatrixWorld(true)
      const rClr = realRobot ? computeRobotLightboxClearance(realLinkSamples, builtLb) : null
      const rLine = realClearanceLineRef.value
      const rDotA = realClearanceStartDotRef.value
      const rDotB = realClearanceEndDotRef.value
      if (rClr && rLine && rDotA && rDotB) {
        rLine.geometry.setFromPoints([rClr.robotPointWorld, rClr.panelPointWorld])
        const clrHex = rClr.colliding ? 0xef4444 : rClr.distanceMm < 20 ? 0xf59e0b : 0x34d399
        ;(rLine.material as THREE.LineBasicMaterial).color.setHex(clrHex)
        ;(rDotA.material as THREE.MeshBasicMaterial).color.setHex(clrHex)
        rDotA.position.copy(rClr.robotPointWorld)
        rDotB.position.copy(rClr.panelPointWorld)
        rLine.visible = showLightbox.value
        rDotA.visible = showLightbox.value
        rDotB.visible = showLightbox.value
      } else if (rLine && rDotA && rDotB) {
        rLine.visible = false
        rDotA.visible = false
        rDotB.visible = false
      }

      const pClr = ghostRobot && ghostRobot.visible ? computeRobotLightboxClearance(ghostLinkSamples, builtLb) : null
      const pLine = previewClearanceLineRef.value
      if (pClr && pLine) {
        pLine.geometry.setFromPoints([pClr.robotPointWorld, pClr.panelPointWorld])
        pLine.computeLineDistances()
        ;(pLine.material as THREE.LineDashedMaterial).color.setHex(pClr.colliding ? 0xf43f5e : 0x38bdf8)
        pLine.visible = showLightbox.value
      } else if (pLine) {
        pLine.visible = false
      }

      realClearance.value = rClr
      previewClearance.value = pClr
      lastClearanceUiAt = now
    }

    controls.update()
    if (cube.value && !camera.matrixWorld.equals(lastCamera)) {
      lastCamera.copy(camera.matrixWorld)
      const m = camera.matrixWorldInverse.elements
      axes.value?.querySelectorAll('g').forEach((axis, i) => {
        const offset = [0, 8, 4][i]
        const x = m[offset] * (i === 1 ? -1 : 1)
        const y = m[offset + 1] * (i === 1 ? 1 : -1)
        const len = Math.max(0.25, Math.hypot(x, y))
        axis.children[0].setAttribute('x2', String(x * 25))
        axis.children[0].setAttribute('y2', String(y * 25))
        axis.children[1].setAttribute('x', String(x * (25 + 9 / len)))
        axis.children[1].setAttribute('y', String(y * (25 + 9 / len)))
      })
      cube.value.style.transform =
        'matrix3d(' + [m[0], -m[1], m[2], 0, -m[4], m[5], -m[6], 0, m[8], -m[9], m[10], 0, 0, 0, 0, 1].join(',') + ')'
    }
    renderer.render(scene, camera)
  }

  animId = requestAnimationFrame(animate)
}

onMounted(initScene)

onBeforeUnmount(() => {
  cancelAnimationFrame(animId)
  resizeObserver?.disconnect()
  controlsRef.value?.dispose()
  disposeWorkArea()
  environment?.dispose()
  rendererRef.value?.dispose()
})
</script>

<template>
  <div class="viewport" :class="{ photo, 'pose-stale': !fresh&&!risk }">
    <div ref="containerRef" class="scene-mount" />
    <div v-if="!risk" class="view-info">
      <span v-if="!photo" class="muted" data-testid="scene-label">
        {{ table ? (boardSpec ? '开放桌面 · '+boardSpec.label+' U 型卡口' : '开放桌面') + (table.surveyed ? ' · 已标定' : ' · 示意，未标定') :
          (lightboxConfig.calibrated ? '灯箱 · 已标定' : '灯箱 · 示意，未标定') }}
      </span>
      <div v-if="fresh" class="source-line">
        <i class="led on" />{{ stateBadge }}
        <span v-if="live" class="warn">实机控制 · {{ telemetry.follower_port }}</span>
        <span v-if="liveCommandedGhostActive" class="warn">目标姿态</span>
        <span v-if="ghostActive || previewTrajectory" class="blue">3D 预演</span>
      </div>
      <span v-if="telemetry.motion_label && fresh && !telemetry.estop"
        >{{ telemetry.motion_label }} {{ Math.round(telemetry.motion_progress * 100) }}%</span
      >
      <span v-if="telemetry.error && fresh && telemetry.firmware?.mode !== 'listening'" class="err" :title="telemetry.error">{{ telemetry.error }}</span>
      <span v-if="telemetry.firmware?.mode === 'unknown'" class="err">急停未确认，请重发急停并现场检查</span>
      <span v-else-if="telemetry.estop" class="err">请确认机械臂静止，再{{ telemetry.follower_connected ? '解除锁定' : '点「允许重新连接」' }}</span>
      <span v-if="fresh && anyLimitWarning" class="warn">关节接近或已达到限位</span>
      <span v-if="telemetry.last_motion_report && !telemetry.last_motion_report.ok" class="err"
        >{{ telemetry.last_motion_report.label }}未到位 · {{ telemetry.last_motion_report.reason }}</span
      >
      <button
        v-if="(fresh && realClearance?.colliding) || previewClearance?.colliding"
        class="warn"
        @click="openInspection"
      >
        <TriangleAlert /> {{ fresh && realClearance?.colliding ? '实机' : '预演 / 目标' }} ·
        {{ lightboxMetrics?.calibrated ? '灯箱干涉' : '示意干涉（未标定）' }}
      </button>
    </div>
    <svg ref="axes" class="axis-guide" viewBox="-42 -42 84 84" aria-label="基座坐标轴">
      <g v-for="(color, axis) in { X: '#ff858b', Y: '#5ad69b', Z: '#74aaff' }" :key="axis" :color="color">
        <line stroke="currentColor" stroke-width="1.6" />
        <text fill="currentColor" text-anchor="middle" dominant-baseline="central">{{ axis }}</text>
      </g>
      <circle r="3" fill="#e7edf7" />
    </svg>
    <div class="view-corner">
      <button v-if="!panel && !presenting" title="打开面板" @click="emit('show-panel')">
        <PanelRightOpen />
      </button>
      <div class="orientation">
        <div ref="cube" class="cube">
          <button class="cube-front" @click="setCameraPreset('side')">侧</button>
          <button class="cube-right" @click="setCameraPreset('front')">正</button>
          <button class="cube-left" @click="setCameraPreset('back')">后</button>
          <button class="cube-back" @click="setCameraPreset('left')">左</button>
          <button class="cube-top" @click="setCameraPreset('top')">上</button>
        </div>
      </div>
      <button title="适应视窗" @click="fitRobot"><Scan /></button>
      <button title="复位镜头" @click="setCameraPreset('iso')"><RotateCcw /></button>
      <button v-if="!risk" title="切换全屏观察" @click="emit('toggle-present')">
        <component :is="presenting ? Minimize : Maximize" />
      </button>
    </div>
    <div v-if="!previewTrajectory && !presenting" class="view-tools">
      <button
        v-for="(name, id) in views"
        v-show="id!=='lightbox'||!table"
        :key="id"
        :class="{ active: view === id }"
        @click="setCameraPreset(id)"
      >
        {{ name }}
      </button>
      <i />
      <button v-if="table" :title="boardSpec?boardSpec.label+' U 型卡口 · '+boardSpec.width+' × '+boardSpec.depth+' × '+boardSpec.thickness+' mm · 绿色取料框、三个彩色落点、橙红障碍物':table.corner?'左上角 L 形缺口 · 红色取料、紫色落盘、橙红障碍物':'开放桌面 · 绿色取料、橙色落盘、红色障碍物'" data-testid="table-overlay"
              :class="{active:showTable}" @click="showTable=!showTable"><Box/>桌面</button>
      <button v-else title="显示灯箱边界" :class="{ active: showLightbox }" @click="showLightbox = !showLightbox">
        <Box />边界
      </button>
      <button v-if="!table" :disabled="!fresh" :class="{ active: inspection }" @click="inspection = !inspection">
        <Crosshair />净距
      </button>
      <button v-if="!risk" :disabled="!fresh" :class="{ active: showTrail }" @click="showTrail = !showTrail"><Route />轨迹</button>
      <button v-if="!risk" title="清除轨迹残影" :disabled="!fresh" @click="clearTrail"><Eraser /></button>
    </div>
    <div v-if="inspection && !presenting" class="inspection">
      <button title="关闭检测面板" @click="inspection = false"><X /></button>
      <div
        v-if="lightboxMetrics"
        class="hud-pill px-3 py-2 text-[11px] font-mono leading-relaxed text-slate-300 max-w-[330px] space-y-1"
      >
        <div class="flex items-center justify-between gap-2 text-xs">
          <span class="uppercase tracking-wider text-slate-400">灯箱开口与实体净距</span>
          <span
            class="px-1.5 py-0.5 rounded border text-xs font-semibold"
            :class="
              lightboxMetrics.calibrated
                ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                : 'bg-amber-500/15 border-amber-500/40 text-amber-300'
            "
          >
            {{ lightboxMetrics.calibrated ? '已实测标定' : '未标定·示意' }}
          </span>
        </div>

        <!-- Fixed Desktop Distances: strictly ratio-only when uncalibrated -->
        <div v-if="!lightboxMetrics.calibrated" class="text-xs text-slate-300 space-y-0.5">
          <div>
            <span class="text-amber-300">O→M</span> 右侧中点→入口 ≈ {{ lightboxMetrics.gOverLRatio.toFixed(2) }}L
            <span class="text-slate-500"
              >({{ lightboxMetrics.gOverLRatioCi[0] }}–{{ lightboxMetrics.gOverLRatioCi[1] }}L)</span
            >
          </div>
          <div>
            <span class="text-emerald-300">横轴中点 M</span> 对齐底座中点 · 偏移 ({{
              lightboxMetrics.originXMm.toFixed(0)
            }}, {{ lightboxMetrics.originYMm.toFixed(0) }})mm
          </div>
          <div class="text-amber-300/90">仅预览示意，未确认 W/L 前不显示推测毫米，不用于避障放行</div>
        </div>
        <div v-else class="text-xs text-slate-300 space-y-0.5">
          <div>
            <span class="text-amber-300">O→M</span> {{ lightboxMetrics.gMm.toFixed(1) }}mm ·
            <span class="text-emerald-300">中点偏移</span> ({{ lightboxMetrics.originXMm.toFixed(0) }},
            {{ lightboxMetrics.originYMm.toFixed(0) }})mm
          </div>
          <div>
            底座外沿→门槛 {{ lightboxMetrics.baseEdgeToThresholdMm.toFixed(1) }}mm · 净开口
            {{ lightboxMetrics.openingWidthMm.toFixed(0) }}×{{ lightboxMetrics.openingHeightMm.toFixed(0) }}mm
          </div>
        </div>

        <!-- Real Measured Layer Clearance (Robot Mesh -> Solid Panels, hollow entrance excluded) -->
        <div
          v-if="realClearance"
          class="pt-1 border-t border-slate-700/70 text-xs"
          :class="realClearance.colliding ? 'text-rose-300 font-semibold' : 'text-emerald-300'"
        >
          <span
            >{{ fresh ? '实测最近' : '参考姿态' }} · {{ realClearance.linkLabel }} ↔
            {{ realClearance.panelLabel }}</span
          >
          <span v-if="realClearance.colliding" class="ml-1.5 text-rose-400">
            {{ lightboxMetrics.calibrated ? '实体干涉!' : '示意干涉(未标定)' }}
          </span>
          <span v-else-if="lightboxMetrics.calibrated" class="ml-1.5 font-semibold">
            {{ realClearance.distanceMm.toFixed(1) }} mm
          </span>
          <span v-else class="ml-1.5 text-slate-400">(未标定)</span>
        </div>

        <!-- Preview / Ghost Layer Clearance (strictly separated from Real Measured) -->
        <div
          v-if="previewClearance"
          class="text-xs"
          :class="previewClearance.colliding ? 'text-rose-300' : 'text-sky-300'"
        >
          <span>预演/目标: {{ previewClearance.linkLabel }} ↔ {{ previewClearance.panelLabel }}</span>
          <span v-if="previewClearance.colliding" class="ml-1.5 text-rose-400">
            {{ lightboxMetrics.calibrated ? '预演干涉' : '示意干涉' }}
          </span>
          <span v-else-if="lightboxMetrics.calibrated" class="ml-1.5">
            {{ previewClearance.distanceMm.toFixed(1) }} mm
          </span>
          <span v-else class="ml-1.5 text-slate-400">(未标定)</span>
        </div>

        <!-- Unmodeled cables / accessories warning -->
        <div class="text-xs text-slate-400 pt-0.5 border-t border-slate-800/80">
          线缆、右侧外壳与前方收纳盒未建模，请现场核实净空
        </div>
      </div>
    </div>
    <button v-if="(photo || isPlanPreview) && previewTrajectory" class="photo-player" @click="togglePhoto">
      <component :is="previewPlaying ? Pause : Play" />{{
        previewPlaying
          ? '暂停预演'
          : previewFrameIdx === previewTrajectory.sampled_urdf.length - 1
            ? '重播'
            : '继续预演'
      }}
      {{ Math.round((previewFrameIdx * 100) / (previewTrajectory.sampled_urdf.length - 1)) }}%
    </button>
    <!-- Loading / Error Overlay -->
    <div
      v-if="loading || loadError"
      class="absolute inset-0 flex flex-col items-center justify-center bg-[#0b111b]/85 backdrop-blur-sm z-20"
    >
      <template v-if="loadError">
        <div class="text-rose-400 text-sm font-semibold mb-1">3D 数字孪生初始化失败</div>
        <div class="text-xs text-slate-400 max-w-md text-center px-4">{{ loadError }}</div>
      </template>
      <template v-else>
        <div class="w-9 h-9 rounded-full border-2 border-sky-400 border-t-transparent animate-spin mb-3" />
        <div class="text-sm font-medium text-sky-200">正在加载 NexArm 官方 URDF 与 11 组高精度 CAD 模型...</div>
        <div class="text-xs text-slate-400 font-mono mt-1">已加载网格 {{ Math.min(loadedMeshCount, 11) }} / 11</div>
      </template>
    </div>
  </div>
</template>

<style scoped>
.photo .view-tools,
.photo .axis-guide,
.photo .orientation,
.photo .source-line {
  display: none;
}
.photo .view-info {
  left: 8px;
  top: 6px;
  max-width: 72%;
  font-size: 12px;
}
.photo .view-corner {
  right: 6px;
  top: 6px;
  gap: 1px;
  flex-direction: column;
}
.photo .view-corner button {
  min-height: 26px;
  width: 27px;
  padding: 0;
}
.photo-player {
  position: absolute;
  bottom: 8px;
  left: 8px;
  color: #a6cdff;
  background: #182432dd;
  font-size: 12px;
}
.viewport.pose-stale .scene-mount {
  filter: saturate(0.45) brightness(0.85);
}
</style>
