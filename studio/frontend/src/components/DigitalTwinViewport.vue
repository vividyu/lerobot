<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js'
import URDFLoader, { type URDFRobot } from 'urdf-loader'
import {
  Box,
  Camera,
  Eraser,
  Eye,
  Pause,
  Play,
  RotateCcw,
  Route,
  Send,
  X,
} from 'lucide-vue-next'
import {
  computeTcpThreeMeters,
  type TelemetrySnapshot,
  type TrajectoryDetail,
} from '../types/studio'

const props = defineProps<{
  telemetry: TelemetrySnapshot
  ghostUrdfJoints: Record<string, number> | null
  ghostActive: boolean
  previewTrajectory: TrajectoryDetail | null
}>()

const emit = defineEmits<{
  (e: 'close-preview'): void
  (e: 'execute-preview', payload: { name: string; reverse: boolean }): void
}>()

const containerRef = ref<HTMLDivElement | null>(null)
const loading = ref(true)
const loadError = ref('')
const loadedMeshCount = ref(0)
const fpsDisplay = ref(60)
const showLightbox = ref(true)
const showTrail = ref(true)

// Trajectory 3D preview player state
const previewPlaying = ref(true)
const previewReverse = ref(false)
const previewFrameIdx = ref(0)
let previewAccum = 0

// Three.js objects kept in shallowRef to avoid Vue deep reactivity overhead
const rendererRef = shallowRef<THREE.WebGLRenderer | null>(null)
const sceneRef = shallowRef<THREE.Scene | null>(null)
const cameraRef = shallowRef<THREE.PerspectiveCamera | null>(null)
const controlsRef = shallowRef<OrbitControls | null>(null)
const realRobotRef = shallowRef<URDFRobot | null>(null)
const ghostRobotRef = shallowRef<URDFRobot | null>(null)
const lightboxGroupRef = shallowRef<THREE.Group | null>(null)
const trailLineRef = shallowRef<THREE.Line | null>(null)
const plannedLineRef = shallowRef<THREE.Line | null>(null)
const tcpMarkerRef = shallowRef<THREE.Group | null>(null)
const ghostTcpMarkerRef = shallowRef<THREE.Mesh | null>(null)

const JOINT_KEYS = [
  'joint1',
  'joint2',
  'joint3',
  'joint4',
  'joint5',
  'left_jaw_joint',
  'right_jaw_joint',
] as const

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
const trailPoints: THREE.Vector3[] = []

let animId = 0
let resizeObserver: ResizeObserver | null = null
let lastFrameTime = performance.now()
let fpsFrames = 0
let fpsLastSample = performance.now()

const anyLimitWarning = computed(() =>
  props.telemetry.limit_status.some((s) => s === 'warn' || s === 'limit'),
)

const liveCommandedGhostActive = computed(
  () =>
    !props.previewTrajectory &&
    !(props.ghostActive && props.ghostUrdfJoints) &&
    Boolean(props.telemetry.commanded_urdf_joints),
)

const stateBadge = computed(() => {
  const s = props.telemetry.state
  switch (s) {
    case 'IDLE_MONITOR':
      return { text: '实时孪生追踪', cls: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' }
    case 'JOG_CONTROL':
      return { text: '点动控制中', cls: 'bg-sky-500/20 text-sky-300 border-sky-500/40' }
    case 'TELEOP_RECORD':
      return { text: '轨迹录制中', cls: 'bg-rose-500/25 text-rose-300 border-rose-500/50 animate-pulse' }
    case 'TRAJ_PLAYBACK':
      return { text: '100Hz 轨迹执行中', cls: 'bg-amber-500/20 text-amber-300 border-amber-500/40' }
    case 'EXTERNAL_TASK':
      return { text: '外部任务占用串口', cls: 'bg-violet-500/20 text-violet-300 border-violet-500/40' }
    case 'ESTOP':
      return { text: '已触发急停 E-STOP', cls: 'bg-red-600/35 text-red-200 border-red-500 animate-pulse' }
    default:
      return { text: '未连接硬件', cls: 'bg-slate-600/30 text-slate-300 border-slate-500/40' }
  }
})

// Sync incoming WebSocket telemetry to target joint angles & link limit highlights
watch(
  () => props.telemetry.urdf_joints,
  (joints) => {
    if (!joints) return
    for (const key of JOINT_KEYS) {
      if (typeof joints[key] === 'number' && Number.isFinite(joints[key])) {
        targetJointValues[key] = joints[key]
      }
    }
  },
  { deep: true, immediate: true },
)

watch(
  () => props.telemetry.limit_status,
  (statuses) => {
    const mapLinks = ['link1', 'link2', 'link3', 'link4', 'link5', 'gripper_link']
    mapLinks.forEach((linkName, idx) => {
      const mats = realLinkMaterials.get(linkName)
      if (!mats) return
      const st = statuses?.[idx] ?? 'ok'
      for (const m of mats) {
        if (st === 'limit') {
          m.emissive.setHex(0xdc2626)
          m.emissiveIntensity = 0.55
        } else if (st === 'warn') {
          m.emissive.setHex(0xd97706)
          m.emissiveIntensity = 0.35
        } else {
          m.emissive.setHex(0x000000)
          m.emissiveIntensity = 0
        }
      }
    })
  },
  { deep: true },
)

watch(showLightbox, (visible) => {
  if (lightboxGroupRef.value) lightboxGroupRef.value.visible = visible
})

watch(showTrail, (visible) => {
  if (trailLineRef.value) trailLineRef.value.visible = visible
})

watch(
  () => props.previewTrajectory,
  (traj) => {
    previewFrameIdx.value = 0
    previewReverse.value = false
    previewPlaying.value = true
    previewAccum = 0
    rebuildPlannedTrajectoryLine(traj)
  },
)

function clearTrail() {
  trailPoints.length = 0
  if (trailLineRef.value) {
    trailLineRef.value.geometry.setFromPoints([])
  }
}

function setCameraPreset(preset: 'iso' | 'front' | 'side' | 'top' | 'lightbox') {
  const cam = cameraRef.value
  const ctrl = controlsRef.value
  if (!cam || !ctrl) return

  const presets: Record<string, { pos: [number, number, number]; target: [number, number, number] }> = {
    iso: { pos: [0.46, 0.36, 0.44], target: [0.1, 0.14, 0.0] },
    front: { pos: [0.62, 0.18, 0.0], target: [0.05, 0.15, 0.0] },
    side: { pos: [0.12, 0.18, 0.58], target: [0.12, 0.14, 0.0] },
    top: { pos: [0.12, 0.72, 0.01], target: [0.12, 0.08, 0.0] },
    lightbox: { pos: [0.36, 0.28, 0.36], target: [0.22, 0.12, 0.0] },
  }
  const p = presets[preset]
  cam.position.set(...p.pos)
  ctrl.target.set(...p.target)
  ctrl.update()
}

function buildVirtualLightbox(): THREE.Group {
  const group = new THREE.Group()
  // Positioned in front of NexArm base (+X in Three.js)
  const w = 0.24
  const h = 0.22
  const d = 0.26
  const cx = 0.28
  const cy = h / 2 + 0.002
  const cz = 0.0

  const boxGeo = new THREE.BoxGeometry(w, h, d)
  const edges = new THREE.EdgesGeometry(boxGeo)
  const wireMat = new THREE.LineBasicMaterial({
    color: 0x38bdf8,
    transparent: true,
    opacity: 0.45,
  })
  const wire = new THREE.LineSegments(edges, wireMat)
  wire.position.set(cx, cy, cz)
  group.add(wire)

  // Translucent inspection stage floor inside lightbox
  const floorGeo = new THREE.PlaneGeometry(w * 0.92, d * 0.92)
  const floorMat = new THREE.MeshBasicMaterial({
    color: 0x0ea5e9,
    transparent: true,
    opacity: 0.07,
    side: THREE.DoubleSide,
  })
  const floor = new THREE.Mesh(floorGeo, floorMat)
  floor.rotation.x = -Math.PI / 2
  floor.position.set(cx, 0.003, cz)
  group.add(floor)

  // Targetjade pickup ring
  const ringGeo = new THREE.RingGeometry(0.022, 0.028, 32)
  const ringMat = new THREE.MeshBasicMaterial({
    color: 0x34d399,
    transparent: true,
    opacity: 0.65,
    side: THREE.DoubleSide,
  })
  const ring = new THREE.Mesh(ringGeo, ringMat)
  ring.rotation.x = -Math.PI / 2
  ring.position.set(cx, 0.004, cz)
  group.add(ring)

  group.visible = showLightbox.value
  return group
}

function rebuildPlannedTrajectoryLine(traj: TrajectoryDetail | null) {
  const line = plannedLineRef.value
  if (!line) return
  if (!traj || !traj.sampled_urdf.length) {
    line.geometry.setFromPoints([])
    line.visible = false
    return
  }
  const pts = traj.sampled_urdf.map((u) => {
    const [x, y, z] = computeTcpThreeMeters(u)
    return new THREE.Vector3(x, y, z)
  })
  line.geometry.setFromPoints(pts)
  line.visible = true
}

function materialForLink(linkName: string): THREE.MeshStandardMaterial {
  const darkLinks = new Set(['base_link', 'camera_link', 'gripper_base_link'])
  const accentLinks = new Set(['gripper_link', 'left_jaw_link', 'right_jaw_link'])
  if (darkLinks.has(linkName)) {
    return new THREE.MeshStandardMaterial({
      color: 0x263143,
      metalness: 0.58,
      roughness: 0.42,
    })
  }
  if (accentLinks.has(linkName)) {
    return new THREE.MeshStandardMaterial({
      color: 0x475569,
      metalness: 0.45,
      roughness: 0.36,
    })
  }
  return new THREE.MeshStandardMaterial({
    color: 0xdbe4ef,
    metalness: 0.42,
    roughness: 0.34,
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
  scene.background = new THREE.Color(0x0c1320)
  scene.fog = new THREE.FogExp2(0x0c1320, 0.45)

  const camera = new THREE.PerspectiveCamera(42, width / height, 0.01, 15)
  camera.position.set(0.46, 0.36, 0.44)

  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  renderer.setSize(width, height)
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1.15
  el.appendChild(renderer.domElement)

  const controls = new OrbitControls(camera, renderer.domElement)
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

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.55)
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

  const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.65)
  rimLight.position.set(-0.8, 0.65, -0.7)
  scene.add(rimLight)

  // Workshop bench floor + precision 50mm / 10mm grids
  const benchGeo = new THREE.CircleGeometry(1.1, 64)
  const benchMat = new THREE.MeshStandardMaterial({
    color: 0x101929,
    roughness: 0.85,
    metalness: 0.1,
  })
  const bench = new THREE.Mesh(benchGeo, benchMat)
  bench.rotation.x = -Math.PI / 2
  bench.receiveShadow = true
  scene.add(bench)

  const gridMajor = new THREE.GridHelper(1.2, 24, 0x334155, 0x1e293b)
  gridMajor.position.y = 0.001
  scene.add(gridMajor)

  const baseAxes = new THREE.AxesHelper(0.11)
  baseAxes.position.y = 0.002
  scene.add(baseAxes)

  // Virtual Lightbox
  const lightbox = buildVirtualLightbox()
  scene.add(lightbox)
  lightboxGroupRef.value = lightbox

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
    new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.92 }),
  )
  plannedLine.frustumCulled = false
  plannedLine.visible = false
  scene.add(plannedLine)
  plannedLineRef.value = plannedLine

  sceneRef.value = scene
  cameraRef.value = camera
  rendererRef.value = renderer
  controlsRef.value = controls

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
            const mesh = new THREE.Mesh(geo, mat)
            if (!isGhost) {
              mesh.castShadow = true
              mesh.receiveShadow = true
              const list = realLinkMaterials.get(linkGuess) ?? []
              list.push(mat)
              realLinkMaterials.set(linkGuess, list)
            }
            onComplete(mesh)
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
      scene.add(realRobot)
      realRobotRef.value = realRobot
      return loadRobotInstance(true)
    })
    .then((ghostRobot) => {
      ghostRobot.visible = false
      scene.add(ghostRobot)
      ghostRobotRef.value = ghostRobot
      loading.value = false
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
    }
  })
  resizeObserver.observe(el)

  // 60 FPS Render & Digital Twin Interpolation Loop
  const animate = (now: number) => {
    animId = requestAnimationFrame(animate)
    const dt = Math.min((now - lastFrameTime) / 1000, 0.1)
    lastFrameTime = now

    fpsFrames += 1
    if (now - fpsLastSample >= 500) {
      fpsDisplay.value = Math.round((fpsFrames * 1000) / (now - fpsLastSample))
      fpsFrames = 0
      fpsLastSample = now
    }

    // 1. Smoothly drive Real Robot towards live WebSocket joint targets
    const realRobot = realRobotRef.value
    if (realRobot) {
      const alpha = Math.min(1, dt * 22)
      for (const key of JOINT_KEYS) {
        currentJointValues[key] += (targetJointValues[key] - currentJointValues[key]) * alpha
        realRobot.setJointValue(key, currentJointValues[key])
      }
      const [tx, ty, tz] = computeTcpThreeMeters(currentJointValues)
      if (tcpMarkerRef.value) {
        tcpMarkerRef.value.position.set(tx, ty, tz)
      }
      if (showTrail.value && props.telemetry.follower_connected) {
        const lastPt = trailPoints[trailPoints.length - 1]
        if (!lastPt || lastPt.distanceToSquared(new THREE.Vector3(tx, ty, tz)) > 0.000016) {
          trailPoints.push(new THREE.Vector3(tx, ty, tz))
          if (trailPoints.length > MAX_TRAIL_POINTS) trailPoints.shift()
          trailLineRef.value?.geometry.setFromPoints(trailPoints)
        }
      }
    }

    // 2. Drive Ghost Preview Robot (Trajectory Preview takes precedence over Jog Ghost)
    const ghostRobot = ghostRobotRef.value
    if (ghostRobot) {
      let ghostJoints: Record<string, number> | null = null
      const traj = props.previewTrajectory
      if (traj && traj.sampled_urdf.length > 0) {
        if (previewPlaying.value && traj.sampled_urdf.length > 1) {
          const stepHz = Math.max(8, traj.sampled_urdf.length / Math.max(0.8, traj.duration_s))
          previewAccum += dt * stepHz
          if (previewAccum >= 1) {
            const steps = Math.floor(previewAccum)
            previewAccum -= steps
            const n = traj.sampled_urdf.length
            if (previewReverse.value) {
              previewFrameIdx.value = (previewFrameIdx.value - steps + n) % n
            } else {
              previewFrameIdx.value = (previewFrameIdx.value + steps) % n
            }
          }
        }
        const safeIdx = Math.max(0, Math.min(traj.sampled_urdf.length - 1, previewFrameIdx.value))
        ghostJoints = traj.sampled_urdf[safeIdx]
      } else if (props.ghostActive && props.ghostUrdfJoints) {
        ghostJoints = props.ghostUrdfJoints
      } else if (props.telemetry.commanded_urdf_joints) {
        // 运动执行时单独用青色虚影渲染指令目标，实体模型始终仅由真实回读驱动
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

    controls.update()
    renderer.render(scene, camera)
  }

  animId = requestAnimationFrame(animate)
}

onMounted(initScene)

onBeforeUnmount(() => {
  cancelAnimationFrame(animId)
  resizeObserver?.disconnect()
  controlsRef.value?.dispose()
  rendererRef.value?.dispose()
})
</script>

<template>
  <div class="relative w-full h-full overflow-hidden bg-[#0c1320] rounded-lg border border-studio-border">
    <!-- Three.js Mount -->
    <div ref="containerRef" class="w-full h-full cursor-grab active:cursor-grabbing" />

    <!-- Top-left HUD: State + TCP Coordinates -->
    <div class="pointer-events-none absolute top-3 left-3 flex flex-col gap-2">
      <div class="flex items-center gap-2">
        <span class="px-2.5 py-1 rounded-md border text-xs font-semibold tracking-wide" :class="stateBadge.cls">
          {{ stateBadge.text }}
        </span>
        <span
          v-if="telemetry.motion_label"
          class="hud-pill px-2.5 py-1 text-xs text-sky-300 font-mono"
        >
          {{ telemetry.motion_label }}
          <span v-if="telemetry.motion_progress > 0">
            ({{ Math.round(telemetry.motion_progress * 100) }}%)
          </span>
        </span>
        <span
          v-if="telemetry.telemetry_stale"
          class="px-2 py-1 rounded-md border border-rose-500/60 bg-rose-500/20 text-rose-200 text-xs font-semibold animate-pulse"
        >
          ⚠ 串口遥测超时/过期
        </span>
        <span
          v-if="anyLimitWarning"
          class="px-2 py-1 rounded-md border border-amber-500/60 bg-amber-500/20 text-amber-200 text-xs font-semibold"
        >
          ⚠ 关节接近软限位
        </span>
        <span
          v-if="telemetry.last_test_report && !telemetry.last_test_report.ok && !telemetry.last_test_report.aborted"
          class="px-2 py-1 rounded-md border border-rose-500/70 bg-rose-600/25 text-rose-100 text-xs font-semibold max-w-md truncate"
          :title="telemetry.last_test_report.reason"
        >
          ✕ 自检失败 [{{ telemetry.last_test_report.failed_stage }}]: {{ telemetry.last_test_report.failed_axis_labels.join(', ') || telemetry.last_test_report.reason }}
        </span>
        <span
          v-else-if="telemetry.last_motion_report && !telemetry.last_motion_report.ok"
          class="px-2 py-1 rounded-md border border-rose-500/70 bg-rose-600/25 text-rose-100 text-xs font-semibold max-w-md truncate"
          :title="telemetry.last_motion_report.reason"
        >
          ✕ {{ telemetry.last_motion_report.label }}未到位: {{ telemetry.last_motion_report.reason }}
        </span>
      </div>

      <!-- Live TCP Coordinate Readout -->
      <div class="hud-pill px-3 py-2 text-[11px] font-mono leading-relaxed text-slate-300">
        <div class="text-[10px] uppercase tracking-wider text-slate-400 mb-0.5 flex items-center justify-between gap-4">
          <span>末端 TCP 实时空间坐标 (URDF Base)</span>
          <span class="text-emerald-400">{{ fpsDisplay }} FPS</span>
        </div>
        <div class="grid grid-cols-3 gap-x-3 gap-y-0.5">
          <div><span class="text-rose-400">X</span> {{ telemetry.tcp.x_mm.toFixed(1) }} mm</div>
          <div><span class="text-emerald-400">Y</span> {{ telemetry.tcp.y_mm.toFixed(1) }} mm</div>
          <div><span class="text-sky-400">Z</span> {{ telemetry.tcp.z_mm.toFixed(1) }} mm</div>
          <div><span class="text-slate-400">R</span> {{ telemetry.tcp.roll_deg.toFixed(1) }}°</div>
          <div><span class="text-slate-400">P</span> {{ telemetry.tcp.pitch_deg.toFixed(1) }}°</div>
          <div><span class="text-slate-400">Y</span> {{ telemetry.tcp.yaw_deg.toFixed(1) }}°</div>
        </div>
      </div>
    </div>

    <!-- Top-right Camera & Scene Controls -->
    <div class="absolute top-3 right-3 flex flex-col items-end gap-1.5">
      <div class="hud-pill p-1 flex items-center gap-1">
        <Camera class="w-3.5 h-3.5 text-slate-400 mx-1" />
        <button class="btn-industrial px-2 py-1 bg-slate-800/80 hover:bg-slate-700 text-slate-200" @click="setCameraPreset('iso')">透视</button>
        <button class="btn-industrial px-2 py-1 bg-slate-800/80 hover:bg-slate-700 text-slate-200" @click="setCameraPreset('front')">正视</button>
        <button class="btn-industrial px-2 py-1 bg-slate-800/80 hover:bg-slate-700 text-slate-200" @click="setCameraPreset('side')">侧视</button>
        <button class="btn-industrial px-2 py-1 bg-slate-800/80 hover:bg-slate-700 text-slate-200" @click="setCameraPreset('top')">俯视</button>
        <button class="btn-industrial px-2 py-1 bg-sky-900/60 hover:bg-sky-800/80 text-sky-200" @click="setCameraPreset('lightbox')">灯箱</button>
      </div>
      <div class="hud-pill p-1 flex items-center gap-1">
        <button
          class="btn-industrial px-2 py-1"
          :class="showLightbox ? 'bg-sky-600/30 text-sky-200 border border-sky-500/40' : 'bg-slate-800/70 text-slate-400'"
          @click="showLightbox = !showLightbox"
        >
          <Box class="w-3.5 h-3.5" /> 灯箱框
        </button>
        <button
          class="btn-industrial px-2 py-1"
          :class="showTrail ? 'bg-emerald-600/30 text-emerald-200 border border-emerald-500/40' : 'bg-slate-800/70 text-slate-400'"
          @click="showTrail = !showTrail"
        >
          <Route class="w-3.5 h-3.5" /> 轨迹线
        </button>
        <button
          class="btn-industrial px-2 py-1 bg-slate-800/70 hover:bg-slate-700 text-slate-300"
          title="清除实时轨迹残影"
          @click="clearTrail"
        >
          <Eraser class="w-3.5 h-3.5" /> 清除
        </button>
      </div>
    </div>

    <!-- Ghost Preview Indicator Badge (when jogging in ghost mode or live commanded target active) -->
    <div
      v-if="ghostActive && !previewTrajectory"
      class="pointer-events-none absolute bottom-3 left-3 hud-pill px-3 py-1.5 flex items-center gap-2 border-sky-500/50 text-sky-200 text-xs"
    >
      <Eye class="w-4 h-4 text-sky-400" />
      <span>3D 虚影预演模式已激活 — 确认无碰撞后可在右侧一键下发真机</span>
    </div>
    <div
      v-else-if="liveCommandedGhostActive"
      class="pointer-events-none absolute bottom-3 left-3 hud-pill px-3 py-1.5 flex items-center gap-2 border-sky-500/40 text-sky-200 text-xs"
    >
      <Eye class="w-4 h-4 text-sky-400" />
      <span>目标虚影（下发指令）vs 实体（实测回读）已分离显示</span>
    </div>

    <!-- Trajectory 3D Ghost Preview Scrubber Overlay -->
    <div
      v-if="previewTrajectory"
      class="absolute bottom-3 left-3 right-3 hud-pill px-3.5 py-2.5 border-sky-500/50 flex flex-wrap items-center gap-3"
    >
      <div class="flex items-center gap-2 min-w-0">
        <Eye class="w-4 h-4 text-sky-400 shrink-0" />
        <div class="text-xs">
          <span class="font-semibold text-sky-200">3D 轨迹虚影预演：{{ previewTrajectory.name }}</span>
          <span class="text-slate-400 ml-2 font-mono">
            {{ previewTrajectory.frame_count }} 帧 · {{ previewTrajectory.duration_s.toFixed(1) }}s
          </span>
        </div>
      </div>

      <div class="flex items-center gap-1.5">
        <button
          class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-100"
          @click="previewPlaying = !previewPlaying"
        >
          <Pause v-if="previewPlaying" class="w-3.5 h-3.5" />
          <Play v-else class="w-3.5 h-3.5" />
          {{ previewPlaying ? '暂停' : '播放' }}
        </button>
        <button
          class="btn-industrial"
          :class="previewReverse ? 'bg-amber-600/35 text-amber-200 border border-amber-500/50' : 'bg-slate-800 text-slate-300'"
          @click="previewReverse = !previewReverse"
        >
          <RotateCcw class="w-3.5 h-3.5" /> {{ previewReverse ? '反向退回' : '正向预览' }}
        </button>
      </div>

      <input
        v-model.number="previewFrameIdx"
        type="range"
        class="studio-slider flex-1 min-w-[120px]"
        :min="0"
        :max="Math.max(0, previewTrajectory.sampled_urdf.length - 1)"
      />

      <div class="flex items-center gap-1.5">
        <button
          class="btn-industrial bg-emerald-600 hover:bg-emerald-500 text-white font-semibold"
          @click="emit('execute-preview', { name: previewTrajectory.name, reverse: previewReverse })"
        >
          <Send class="w-3.5 h-3.5" /> 下发真机执行 ({{ previewReverse ? '反向' : '正向' }})
        </button>
        <button
          class="btn-industrial bg-slate-800 hover:bg-slate-700 text-slate-300"
          @click="emit('close-preview')"
        >
          <X class="w-3.5 h-3.5" />
        </button>
      </div>
    </div>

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
