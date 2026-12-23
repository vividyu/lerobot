import * as THREE from 'three'
import { BASE_RIGHT_MID_X_MM } from './lightboxGeometry'
import type { TableConfig } from '../services/colorSort'

// Millimetres from the right edge of the base, +Y points away from the operator.
// This overlay visualises the saved calibration. Motion clearance is computed by the gateway.
export function buildTableScene(table: TableConfig) {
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
  region(table.board_bounds,0x6588a4,.15,.3,.12)
  region(table.pick_bounds,0x40d6ac,.55,.8,.23)
  region(table.place_bounds,0xffbb66,.55,.8,.23)
  for(const [x,y,z,x1,y1,z1] of table.obstacles) region([x,y,x1,y1],0xfb7a63,z,z1,.32)
  const d=table.marker_size_mm/2
  table.marker_xy.forEach(([x,y],i)=>{
    const corners=table.marker_corners?.[i]??[[x-d,y+d],[x+d,y+d],[x+d,y-d],[x-d,y-d]]
    const pts=corners.map(([a,b])=>new THREE.Vector3(a,1,-b))
    root.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({color:i<6?0x6faaff:0xc59df8})))
  })
  return root
}
