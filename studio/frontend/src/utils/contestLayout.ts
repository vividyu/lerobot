import { contestColors, type Color, type NumberedDrop, type TableConfig } from '../services/colorSort'
import { dimensions, FIXED_CLEARANCE_MM, isPrinted, onBoard, paperCorners } from './tableLayout'

type Rect = number[]
const pad = FIXED_CLEARANCE_MM + 8
const box = ([x,y]:number[], delta:number) => [x-delta,y-delta,x+delta,y+delta]
// R1 1 号和取料区的预留边在板面 X=319 mm 相切，允许边界接触。
const intersects = ([x,y,X,Y]:Rect, [u,v,U,V]:Rect, allowTouch=false) => allowTouch
  ? Math.min(X,U)-Math.max(x,u)>1e-6 && Math.min(Y,V)-Math.max(y,v)>1e-6
  : x<=U && u<=X && y<=V && v<=Y
const centerBounds = (entries:NumberedDrop[], margin:number) => {
  const xs = entries.map(r=>r.xy[0]), ys = entries.map(r=>r.xy[1])
  return [Math.min(...xs)-margin,Math.min(...ys)-margin,Math.max(...xs)+margin,Math.max(...ys)+margin]
}

// An old B is a useful anchor, not a measured three-position layout. Do not
// invent two more centres or use the old 110 × 100 mm box to clamp new clicks.
export function initialDrops(table:TableConfig): NumberedDrop[] {
  return table.destinations?.length
    ? table.destinations.map(d=>({...d, xy:[...d.xy]}))
    : [{id:1, color:'green', xy:[...table.fixed_drop!.xy]}]
}

export function withDrops(table:TableConfig, entries:NumberedDrop[]):TableConfig {
  const bounds = entries.every(d=>d.xy[0]>=table.place_bounds[0] && d.xy[0]<=table.place_bounds[2] &&
    d.xy[1]>=table.place_bounds[1] && d.xy[1]<=table.place_bounds[3])
    ? [...table.place_bounds] : centerBounds(entries,1)
  return {...table, fixed_drop:{xy:[...entries[0].xy]}, destinations:entries, place_bounds:bounds}
}

export function dropProblem(table:TableConfig, entries:NumberedDrop[]):string {
  const {width,depth}=dimensions(table)
  const [left,bottom,right,top]=table.pick_bounds
  const edge=table.stone_radius_mm+8
  const pickArea=[left-edge,bottom-edge,right+edge,top+edge]
  const footprint=table.marker_xy.map((_,i)=>{
    const paper=paperCorners(table,i), xs=paper.map(p=>p[0]), ys=paper.map(p=>p[1])
    return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]
  })
  for (const [i,entry] of entries.entries()) {
    const p=entry.xy, tag=entry.id+' 号'
    const [u,v]=onBoard(table,p)
    const c=table.corner
    if(u<pad||v<pad||u>width-pad||v>depth-pad||(c&&u<c.width_mm+pad&&v<c.depth_mm+pad))
      return tag+'太靠近边缘或卡口，请往板内移动。'
    const region=box(p,pad)
    if(intersects(region,pickArea,isPrinted(table)))return tag+'会挡住取料区，请移远一点。'
    const hit=footprint.findIndex(r=>intersects(region,r))
    if(hit!==-1)return tag+'与定位码 '+String(hit+1).padStart(2,'0')+' 的白边或图案重叠。'
    if(table.obstacles.some(([x,y,,X,Y])=>intersects(box(p,FIXED_CLEARANCE_MM),[x,y,X,Y])))
      return tag+'与已登记的障碍物重叠。'
    for(const prev of entries.slice(0,i)) {
      const gap=Math.hypot(prev.xy[0]-p[0],prev.xy[1]-p[1])
      if(gap<2*FIXED_CLEARANCE_MM) return tag+'与 '+prev.id+' 号过近，请至少相隔 90 mm。'
    }
  }
  if(intersects(table.place_bounds,table.pick_bounds))return '两个区域重叠，请将落点移至取料区同一侧。'
  return ''
}

export const initialColors: Color[] = ['green','red','brown']

export function setContestStones(table:TableConfig, enabled:boolean){
  if (!enabled || !isPrinted(table)) {
    delete table.contest_stones
    delete table.contest_third
    return
  }
  table.contest_stones = true
  const drops = table.destinations
  if (drops?.some(d => !Object.hasOwn(contestColors,d.color))) {
    // A previous six-colour survey may have used blue, white or yellow.
    for (const d of drops) d.color = initialColors[d.id-1]
  }
}
