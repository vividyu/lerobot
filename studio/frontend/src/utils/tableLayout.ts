import type { OpenConfig, TableConfig } from '../services/colorSort'
import { BASE_RIGHT_MID_X_MM as base } from './lightboxGeometry'
import { MOUNT_HALF_X_MM, MOUNT_HALF_Y_MM, MOUNT_THICKNESS_MM } from '../types/studio'

// The board's measurement origin is its missing upper-left corner. Persist all
// points in the existing robot frame (+X right, +Y away from the operator).
const mm=(v:number)=>Number(v.toFixed(6))

export function dimensions(table:TableConfig) {
  const [x0,y0,x1,y1]=table.board_bounds
  return {width:mm(x1-x0),depth:mm(y1-y0),left:mm(-base-x0),top:y1}
}

export function onBoard(table:TableConfig,[x,y]:number[]) {
  const b=table.board_bounds
  return [mm(x-b[0]),mm(b[3]-y)]
}

export function onRobot(table:TableConfig,x:number,y:number) {
  const b=table.board_bounds
  return [mm(b[0]+x),mm(b[3]-y)]
}

export const FIXED_CLEARANCE_MM = 45

export function fixedHeights(config:OpenConfig) {
  config.pick_z=Math.max(5,mm((config.table.corner?.surface_z_mm??0)+5))
  config.place_z=mm(config.pick_z+10)
}

// Switching from a custom tray survey keeps its measured camera and markers.
// A newly created board instead uses the gateway's fixed-point template.
export function fixedDraft(source:OpenConfig) {
  const cfg=JSON.parse(JSON.stringify(source)) as OpenConfig
  const t=cfg.table
  const [x,y,X,Y]=t.place_bounds
  t.fixed_drop={xy:[mm((x+X)/2),mm((y+Y)/2)]}
  t.surveyed=false
  delete t.unfold
  t.stone_height_mm=20
  t.stone_radius_mm=23
  cfg.open_tick=1195
  cfg.close_tick=2833
  fixedHeights(cfg)
  for(const [key,p] of Object.entries(t.profiles)){
    delete p.gray_board_mm
    p.gray_roi=key.startsWith('front')?[520,130,16,16]:[516,140,16,16]
    p.target_gray=128
  }
  return cfg
}

export function restoreSurvey(table:TableConfig, defaults:TableConfig) {
  if (!table.fixed_drop || !table.corner || table.marker_corners || !defaults.fixed_drop ||
      !defaults.corner || defaults.marker_xy.length !== 9) {
    throw new Error('无法载入实测九码，请核对板型和四角标定。')
  }
  table.marker_xy=defaults.marker_xy.map(point=>{
    const [right,down]=onBoard(defaults,point)
    return onRobot(table,right,down)
  })
  table.marker_size_mm=defaults.marker_size_mm
  table.trial_markers=defaults.trial_markers
  table.camera=structuredClone(defaults.camera)
}

export function dropAllowed(table:TableConfig,[x,y]:number[]) {
  const [left,bottom,right,top]=table.place_bounds
  return Number.isFinite(x)&&Number.isFinite(y)&&x>=left&&x<=right&&y>=bottom&&y<=top
}

export function describeDrop(table:TableConfig) {
  if(!table.fixed_drop)return ''
  const [right,down]=onBoard(table,table.fixed_drop.xy)
  return `从板左上角向右 ${right}、向下 ${down} mm`
}

export function resizeBoard(table:TableConfig,key:keyof ReturnType<typeof dimensions>,value:number) {
  const size=dimensions(table)
  size[key]=value
  const x0=mm(-base-size.left), y1=size.top
  const dx=mm(x0-table.board_bounds[0]), dy=mm(y1-table.board_bounds[3])
  table.board_bounds=[x0,mm(y1-size.depth),mm(x0+size.width),y1]
  if(!dx&&!dy)return
  // Re-register the same physical marks and zones. Fixed obstacles are surveyed
  // in the robot frame and must be checked separately if the mount has moved.
  function shift(point:number[],i=0) {
    point[i]=mm(point[i]+dx)
    point[i+1]=mm(point[i+1]+dy)
  }
  for(const rect of [table.pick_bounds,table.place_bounds]) {
    shift(rect)
    shift(rect,2)
  }
  if(table.fixed_drop)shift(table.fixed_drop.xy)
  for(const point of table.marker_xy)shift(point)
  for(const corners of table.marker_corners??[])for(const point of corners)shift(point)
}

export function outline(table:TableConfig) {
  const {width:w,depth:d}=dimensions(table)
  const c=table.corner
  if(!c)return [[0,0],[w,0],[w,d],[0,d]]
  return [[c.width_mm,0],[w,0],[w,d],[0,d],[0,c.depth_mm],[c.width_mm,c.depth_mm]]
}

// Include the white border (one cell on each side of a six-cell black frame).
export function paperCorners(table:TableConfig,i:number){
  const measured=table.marker_corners?.[i]
  if(!measured){
    const [x,y]=table.marker_xy[i],r=table.marker_size_mm*2/3
    return [[x-r,y+r],[x+r,y+r],[x+r,y-r],[x-r,y-r]]
  }
  const [cx,cy]=[0,1].map(k=>measured.reduce((sum,p)=>sum+p[k],0)/4)
  return measured.map(([x,y])=>[x+(x-cx)/3,y+(y-cy)/3])
}

export function layoutProblem(table:TableConfig,pickZ:number) {
  const c=table.corner
  const {width,depth,left,top}=dimensions(table)
  const fits=(x:number,y:number,X:number,Y:number)=>
    x>=0&&y>=0&&X<=width&&Y<=depth&&(!c||x>=c.width_mm||y>=c.depth_mm)
  const drop=table.fixed_drop
  if(table.unfold!==undefined){
    if(!drop||!c)return '折叠展开仅适用于左上角 L 形缺口的定点抓放。'
    const {left_mm,height_mm}=table.unfold??{}
    if(!Number.isFinite(left_mm)||left_mm<50||left_mm>500||!Number.isFinite(height_mm)||height_mm<200||height_mm>800)
      return '请填写实测展开净空，左侧宽 50–500 mm，高 200–800 mm。无法核实时请关闭折叠展开。'
  }
  if(drop){
    if(!dropAllowed(table,drop.xy))return 'B 点超出落点范围。请在俯视图的落点框内重新选择。'
    const [right,down]=onBoard(table,drop.xy)
    const pad=FIXED_CLEARANCE_MM+8
    if(!fits(right-pad,down-pad,right+pad,down+pad))return 'B 点靠近板边或缺口，请向板内移动。'
    if(table.profiles.front_pick.gray_board_mm||table.profiles.front_place.gray_board_mm)
      return '定点抓放使用免灰卡识别，请移除底板灰块设置。'
  }
  for (const key of ['front_pick','front_place'] as const) {
    const box=table.profiles[key].gray_board_mm
    if(!box)continue
    const [x,y,w,h]=box
    if(box.length!==4||!box.every(Number.isFinite)||w<=0||h<=0||!fits(x,y,x+w,y+h))
      return (key==='front_pick'?'全景取料':'全景放盘')+'灰块尺寸无效、超出板面或进入缺口，请在「照明校色」中核对。'
  }
  if (!c)return ''
  if (![width,depth,left,top,c.width_mm,c.depth_mm,c.surface_z_mm].every(Number.isFinite) ||
      width<=0||depth<=0||c.width_mm<=0||c.depth_mm<=0||c.width_mm>=width||c.depth_mm>=depth)
    return '请填写有效的底板和缺口尺寸。缺口宽、深必须分别小于板宽、板深。'
  if (c.surface_z_mm < -MOUNT_THICKNESS_MM || c.surface_z_mm>100)
    return `板面高差应在 -${MOUNT_THICKNESS_MM} 到 100 mm 之间。`
  if (!Number.isFinite(pickZ)||pickZ<=c.surface_z_mm)return '抓取 Z 必须高于板面。请在「抓取参数」核对各高度，均从底座安装面量起。'
  if (Math.min(left,c.width_mm-left) < MOUNT_HALF_X_MM-1e-6)
    return `缺口需容纳整个固定座，中心距左右两边均须至少 ${MOUNT_HALF_X_MM} mm。`
  if (Math.min(top,c.depth_mm-top) < MOUNT_HALF_Y_MM-1e-6)
    return `缺口需容纳整个固定座，中心距上下两边均须至少 ${MOUNT_HALF_Y_MM} mm。`
  for(const k of ['pick','place'] as const){
    const [x,y,X,Y]=k==='pick'?table.pick_bounds:table.place_bounds
    const [u,v]=onBoard(table,[x,Y]), [U,V]=onBoard(table,[X,y])
    if(k==='place'&&drop){
      if(!(u<U&&v<V&&fits(u,v,U,V)))return '请核对 B 点可选范围和底板边界。'
      continue
    }
    const r=k==='pick'?table.stone_radius_mm:table.tray_radius_mm
    const pad=r+8, label=k==='pick'?'玉石':'放盘'
    if(!(u<U&&v<V&&Number.isFinite(r)&&r>0))return '请核对'+label+'中心范围及半径。'
    if(!fits(u-pad,v-pad,U+pad,V+pad))
      return label+'搜索区超出底板或进入缺口，中心区域各边至少预留 '+mm(pad)+' mm。'
  }
  if(!Number.isFinite(table.marker_size_mm)||table.marker_size_mm<=0)return '请核对标记黑框边长。'
  for(let i=0;i<table.marker_xy.length;i++){
    const paper=paperCorners(table,i).map(p=>onBoard(table,p))
    const xs=paper.map(p=>p[0]),ys=paper.map(p=>p[1])
    if(!fits(Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)))
      return '标记 '+String(i+1).padStart(2,'0')+' 超出底板或进入缺口，请在「标记与相机」核对中心和白边。'
  }
  return ''
}
