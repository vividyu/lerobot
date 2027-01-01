import type { NumberedDrop, TableConfig } from '../services/colorSort'

// Draft values for the known curved bowls. Only an explicit action copies these into a draft.
export const curvedBowl = {
  tray_radius_mm:40, inner_radius_mm:35, bottom_radius_mm:22.5,
  rim_height_mm:20, floor_height_mm:3, max_drop_mm:40,
}
export type TrayField = keyof typeof curvedBowl
export const trayFields = Object.keys(curvedBowl) as TrayField[]
export const hasOverrides = (slot:NumberedDrop) => trayFields.some(k=>slot[k]!=null)

export function resolvedTray(t:TableConfig, slot:NumberedDrop) {
  const inner=slot.inner_radius_mm??t.inner_radius_mm
  return {
    tray_radius_mm:slot.tray_radius_mm??t.tray_radius_mm,
    inner_radius_mm:inner,
    bottom_radius_mm:slot.bottom_radius_mm??t.bottom_radius_mm??inner,
    rim_height_mm:slot.rim_height_mm??t.rim_height_mm,
    floor_height_mm:slot.floor_height_mm??t.floor_height_mm,
    max_drop_mm:slot.max_drop_mm??t.max_drop_mm,
  }
}

// Mirror the gateway's tray dimensions. Release height, tool clearances and
// collision sweeps are checked in the gateway with the actual stone and arm.
export function trayProblem(t:TableConfig):string {
  if(t.board_model!=='u_r2'||!t.colored_trays)return ''
  if(![t.tray_radius_mm,t.inner_radius_mm,t.rim_height_mm].every(Number.isFinite))return '请填写共用外半径、有效内半径和盘沿高度。'
  if(t.destinations?.length!==3)return '请先恢复 R2 的三个印刷落点。'
  for(const [i,d] of t.destinations.entries()){
    const title=d.id+' 号实体盘'
    const spec=resolvedTray(t,d)
    const {tray_radius_mm:outer,inner_radius_mm:inner,bottom_radius_mm:bottom,
      floor_height_mm:floor,rim_height_mm:rim,max_drop_mm:drop}=spec
    if(!Object.values(spec).every(Number.isFinite)||floor==null||drop==null)
      return title+'缺少有效尺寸，请核对承料面高度和最大落差。'
    if(!(0<bottom&&bottom<=inner&&inner<outer&&outer<=250))
      return title+'需满足 0 < 盘底半径 ≤ 有效内半径 < 外半径 ≤ 250 mm。'
    if(!(0.1<=rim&&rim<=100&&0<=floor&&floor<rim))
      return title+'承料面须低于盘沿，盘沿高度应在 0.1 至 100 mm 之间。'
    if(drop<=0||drop>250)return title+'允许落差须大于 0 且不超过 250 mm。'
    for(const prev of t.destinations.slice(0,i)){
      const sum=outer+resolvedTray(t,prev).tray_radius_mm
      if(Math.hypot(prev.xy[0]-d.xy[0],prev.xy[1]-d.xy[1])<sum)
        return title+'与 '+prev.id+' 号盘重叠，请核对外半径。'
    }
  }
  return ''
}
