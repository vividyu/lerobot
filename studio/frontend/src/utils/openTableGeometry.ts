import * as THREE from 'three'
import { BASE_RIGHT_MID_X_MM, MOUNT_HALF_X_MM, MOUNT_HALF_Y_MM, MOUNT_THICKNESS_MM } from './lightboxGeometry'
import { colorsFor, type TableConfig, type SortRisk } from '../services/colorSort'
import { resolvedTray, trayProblem } from './printedTray'
import { printSpec, onRobot, outline } from './tableLayout'
import r1Print from '../assets/board-r1.png'
import r2Print from '../assets/board-r2.png'

export const boardArtwork = {r1:r1Print,r2:r2Print}

// Local coordinates of the real robot root, in metres and Z-up. The plate
// touches the underside of base_link without moving the calibrated origin.
export function buildMountPlate(warn = false) {
  const geometry = new THREE.BoxGeometry(
    2 * MOUNT_HALF_X_MM / 1000, 2 * MOUNT_HALF_Y_MM / 1000, MOUNT_THICKNESS_MM / 1000,
  )
  const plate = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    color: warn?0xff374d:0x374351, roughness: 0.45, metalness: 0.6,
  }))
  plate.name = 'mount_plate'
  plate.position.z = -MOUNT_THICKNESS_MM / 2000
  plate.castShadow = plate.receiveShadow = true
  plate.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry), new THREE.LineBasicMaterial({ color: 0xffbd73 })))
  return plate
}

// Page 1 is the uncut print sheet. Map the original, Z-up cap to the full
// sheet before rotating it into Three's Y-up world, including the left wing.
function printBoard(panel: THREE.BufferGeometry, table: TableConfig, layout: keyof typeof boardArtwork, warn: boolean) {
  const [left, bottom, right, top] = table.board_bounds
  const pos = panel.getAttribute('position')
  const normal = panel.getAttribute('normal')
  const uv = panel.getAttribute('uv')
  for (let i = 0; i < pos.count; i++) {
    if (normal.getZ(i) > 0) {
      uv.setXY(i, (pos.getX(i) - left) / (right - left), (pos.getY(i) - bottom) / (top - bottom))
    } else {
      // ExtrudeGeometry shares the cap material on both faces. Sample only
      // the blank grey margin underneath, never a mirrored second print.
      uv.setXY(i, .95, .5)
    }
  }
  const texture = new THREE.TextureLoader().load(boardArtwork[layout])
  texture.colorSpace = THREE.SRGBColorSpace
  texture.anisotropy = 8
  const face = new THREE.MeshStandardMaterial({
    // Balance the studio's three lights without crushing the white margins.
    map: texture, color: warn ? 0xff3848 : 0xa0a0a0, roughness: .92, envMapIntensity: .12,
    toneMapped: false, fog: false,
  })
  const edge = new THREE.MeshStandardMaterial({ color: warn ? 0xff3848 : 0x78818b, roughness: .82 })
  const board = new THREE.Mesh(panel, [face, edge])
  board.name = 'board-'+layout
  board.receiveShadow = true
  return board
}

// Millimetres from the right edge of the base, +Y points away from the operator.
// This overlay visualises the saved calibration. Motion clearance is computed by the gateway.
export function buildTableScene(table: TableConfig, risk?:SortRisk) {
  const hits = [risk?.first,risk?.second]
  const warning = 0xff3848
  const plateWarn = hits.some(n=>n?.startsWith('底板'))
  const printed = printSpec(table)
  const root = new THREE.Group()
  root.position.x = BASE_RIGHT_MID_X_MM / 1000
  root.scale.setScalar(.001)
  function region([x0,y0,x1,y1]:number[],color:number,z0:number,z1:number,opacity:number) {
    const box=new THREE.BoxGeometry(x1-x0,z1-z0,y1-y0)
    const solid=new THREE.Mesh(box,new THREE.MeshBasicMaterial({
      color,transparent:true,opacity,depthWrite:false,
    }))
    solid.position.set((x0+x1)/2,(z0+z1)/2,-(y0+y1)/2)
    const edge=new THREE.LineSegments(new THREE.EdgesGeometry(box),new THREE.LineBasicMaterial({color}))
    edge.position.copy(solid.position)
    root.add(solid,edge)
  }
  const z=table.corner?.surface_z_mm??0
  if(table.corner){
    const points=outline(table).map(([u,v])=>{
      const [x,y]=onRobot(table,u,v)
      return new THREE.Vector2(x,y)
    })
    const shape = new THREE.Shape(points)
    const depth = z + MOUNT_THICKNESS_MM
    // At the bare bench height draw one face, never a zero-depth extrusion.
    const panel = depth > 0
      ? new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false })
      : new THREE.ShapeGeometry(shape)
    const solid = printed ? printBoard(panel,table,printed.layout,plateWarn) : new THREE.Mesh(panel,new THREE.MeshBasicMaterial({
      color:plateWarn?warning:0x6588a4,transparent:true,opacity:plateWarn?.42:.12,depthWrite:false,
      polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1,
    }))
    panel.translate(0,0,-MOUNT_THICKNESS_MM)
    panel.rotateX(-Math.PI/2)
    root.add(solid)
    if (!printed) root.add(new THREE.LineSegments(new THREE.EdgesGeometry(panel),new THREE.LineBasicMaterial({color:0x89a9c6})))
  } else region(table.board_bounds,plateWarn?warning:0x6588a4,.15,.3,plateWarn?.42:.12)
  region(table.pick_bounds,printed?0x057663:table.corner?0xff6982:0x40d6ac,z+.55,z+.8,printed ? .1 : .23)
  if (!printed) region(table.place_bounds,table.corner?0xbb96ff:0xffbb66,z+.55,z+.8,.23)
  const destinations = table.destinations??(table.fixed_drop?[{xy:table.fixed_drop.xy,color:null}]:[])
  for(const {xy:[x,y],color} of destinations){
    const swatch=color?new THREE.Color(colorsFor(table)[color].swatch).getHex():0x74e6ff
    if (printed) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(printed.circleRadius-1.25,printed.circleRadius+1.25,64),
        new THREE.MeshBasicMaterial({color:swatch,toneMapped:false}),
      )
      ring.rotation.x = -Math.PI/2
      ring.position.set(x,z+.5,-y)
      root.add(ring)
    }
    region([x-14,y-1.5,x+14,y+1.5],swatch,z+1,z+1.5,.95)
    region([x-1.5,y-14,x+1.5,y+14],swatch,z+1,z+1.5,.95)
  }
  // Match the planner's measured tapers rather than extruding the printed 91 mm circles.
  if (printed?.layout==='r2' && table.colored_trays && !trayProblem(table)) {
    for(const slot of table.destinations??[]){
      const {tray_radius_mm:outer,inner_radius_mm:inner,bottom_radius_mm:bottom,
        rim_height_mm:rim,floor_height_mm:floor}=resolvedTray(table,slot)
      if(floor==null)continue
      const points=[[0,0],[outer,0],[outer,rim],[inner,rim],[bottom,floor],[0,floor]]
      const bowl=new THREE.Mesh(
        new THREE.LatheGeometry(points.map(([r,h])=>new THREE.Vector2(r,h)),64),
        new THREE.MeshStandardMaterial({color:colorsFor(table)[slot.color].swatch,roughness:.72,side:THREE.DoubleSide}),
      )
      bowl.name='tray-'+slot.id
      bowl.position.set(slot.xy[0],z,-slot.xy[1])
      bowl.castShadow=bowl.receiveShadow=true
      root.add(bowl)
    }
  }
  table.obstacles.forEach(([x,y,z,x1,y1,z1],i)=>{
    const hit=hits.includes('固定障碍物 '+(i+1))
    region([x,y,x1,y1],hit?warning:0xfb7a63,z,z1,hit?.8:.32)
  })
  for(const obj of risk?.objects??[]){
    const [x,y,z]=obj.xyz
    const marker=new THREE.Mesh(
      new THREE.CylinderGeometry(obj.radius_mm,obj.radius_mm,obj.height_mm,36),
      new THREE.MeshBasicMaterial({color:hits.includes(obj.name)?warning:0xffc867,transparent:true,opacity:.8}),
    )
    marker.position.set(x,z,-y)
    root.add(marker)
  }
  if(risk?.first_xyz && risk.second_xyz){
    const points=[risk.first_xyz,risk.second_xyz].map(([x,y,z])=>new THREE.Vector3(x,z,-y))
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),
      new THREE.LineBasicMaterial({color:0xff413f,transparent:true,depthTest:false}))
    line.renderOrder=100
    root.add(line)
    for(const [i,p] of points.entries()){
      const dot=new THREE.Mesh(new THREE.SphereGeometry(6,14,12),
        new THREE.MeshBasicMaterial({color:i?0xffac32:0xffffff,transparent:true,depthTest:false}))
      dot.position.copy(p)
      dot.renderOrder=101
      root.add(dot)
    }
  }
  const d=table.marker_size_mm/2
  if (!printed) table.marker_xy.forEach(([x,y],i)=>{
    const corners=table.marker_corners?.[i]??[[x-d,y+d],[x+d,y+d],[x+d,y-d],[x-d,y-d]]
    const pts=corners.map(([a,b])=>new THREE.Vector3(a,z+1,-b))
    root.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({color:i<6?0x6faaff:0xc59df8})))
  })
  return root
}
