<script setup lang="ts">
import { computed, useId } from 'vue'
import { colorsFor } from '../services/colorSort'
import type { TableConfig, Combination, BoardCheck, Context } from '../services/colorSort'
import { BASE_RIGHT_MID_X_MM as base, MOUNT_HALF_X_MM as halfX, MOUNT_HALF_Y_MM as halfY, MOUNT_THICKNESS_MM } from '../utils/lightboxGeometry'
import { FIXED_CLEARANCE_MM, dimensions, dropAllowed, printSpec, onBoard, onRobot, outline, paperCorners, uSlot } from '../utils/tableLayout'
import { resolvedTray } from '../utils/printedTray'
import { boardArtwork } from '../utils/openTableGeometry'

const props = defineProps<{
  table: TableConfig
  grayContext?: Context
  board?: BoardCheck
  picks?: number[][]
  selected?: number[]
  placements?: Combination[]
  current?: Combination
  editDrop?: boolean
  editNumber?: number
  trialPositions?: boolean
}>()
const colors = computed(() => colorsFor(props.table))
const emit = defineEmits<{ pick: [point:number[]]; place: [pair:Combination]; drop:[point:number[]] }>()
const gridId=useId()
const cutId=useId()
const printed=computed(()=>printSpec(props.table))
const polygon=computed(()=>outline(props.table).map(point=>point.join(',')).join(' '))
const paper=computed(()=>props.table.marker_xy.map((_,i)=>
  paperCorners(props.table,i).map(p=>onBoard(props.table,p).join(',')).join(' ')))
const markers=computed(()=>props.table.marker_corners?.map(corners=>
  [0,1].map(i=>corners.reduce((sum,p)=>sum+p[i],0)/4)
)??props.table.marker_xy)
const size=computed(()=>dimensions(props.table))
const width = computed(() => size.value.width)
const height = computed(() => size.value.depth)
const viewBox = computed(() => {
  // Show protruding edges even while the operator is sizing the notch.
  const { left, top, width, depth } = size.value
  const x = Math.min(0, left - halfX)
  const y = Math.min(0, top - halfY)
  return [x - 16, y - 16, Math.max(width, left + halfX) - x + 32, Math.max(depth, top + halfY) - y + 32].join(' ')
})
const corner=computed(()=>props.table.corner)
const drop=computed(()=>props.table.fixed_drop?.xy)
function selectDrop(event:MouseEvent){
  const matrix=(event.currentTarget as SVGRectElement).ownerSVGElement?.getScreenCTM()
  if(!matrix||(!props.editDrop&&!props.editNumber)||!drop.value)return
  const {x,y}=new DOMPoint(event.clientX,event.clientY).matrixTransform(matrix.inverse())
  const p=onRobot(props.table,Math.round(x*10)/10,Math.round(y*10)/10)
  if(props.editNumber||dropAllowed(props.table,p))emit('drop',p)
}
const grayPatches=computed(()=>{
  const keys=props.grayContext?[props.grayContext]:['front_pick','front_place'] as const
  const boxes=new Map<string,number[]>()
  for(const key of keys){
    const box=props.table.profiles[key].gray_board_mm
    if(box?.every(Number.isFinite)&&box[2]>0&&box[3]>0)boxes.set(box.join(','),box)
  }
  return [...boxes.values()]
})
const canDraw=computed(()=>width.value>0&&height.value>0&&(!corner.value||
  (corner.value.width_mm>0&&corner.value.width_mm<width.value&&corner.value.depth_mm>0&&corner.value.depth_mm<height.value)))
const regions = computed(() => [
  { bounds:props.table.pick_bounds, name:drop.value?'A 取料':'取料', color:printed.value?'#057663':corner.value?'#ff6982':'#40d6ac', pad:+props.table.stone_radius_mm+8 },
  { bounds:props.table.place_bounds, name:drop.value?'B 落点':'落盘', color:corner.value?'#bb96ff':'#ffbb66', pad:drop.value?0:+props.table.tray_radius_mm+8 },
].filter(region=>!printed.value||region.pad>0))
function regionLabel([x,y,X,Y]:number[],pad:number) {
  if(!corner.value)return {x:0,y:-15}
  // Keep names off the interactive points. Narrow search margins have no
  // space for a caption, so put the name just outside their right edge.
  if(props.picks?.length){
    if(pad<36)return {x:X-x+pad+9,y:(Y-y)/2+6}
    return {x:(X-x)/2,y:6-pad/2,'text-anchor':'middle'}
  }
  return {x:(X-x)/2,y:(Y-y)/2+6,'text-anchor':'middle'}
}
const loc = (p:number[]) => 'translate(' + onBoard(props.table,p).join(' ') + ')'
const equal = (a:number[], b?:number[]) => b && a[0] === b[0] && a[1] === b[1]
const label = (p:number[]) => p.map(v=>v.toFixed(1)).join(', ')
</script>

<template>
  <svg class="board" v-if="canDraw" :viewBox="viewBox"
       role="group" aria-label="开放式桌面俯视图">
    <defs>
      <pattern :id="gridId" width="50" height="50" patternUnits="userSpaceOnUse">
        <rect width="50" height="50" fill="#1b2734" stroke="#2a3949" stroke-width="1"/>
      </pattern>
      <clipPath v-if="printed" :id="cutId"><polygon :points="polygon"/></clipPath>
    </defs>
    <polygon data-testid="table-outline" :points="polygon" stroke="#74879b" :stroke-width="printed?0.5:2" :fill="printed?'#dedede':'url(#'+gridId+')'"/>
    <image v-if="printed" :clip-path="'url(#'+cutId+')'" :href="boardArtwork[printed.layout]" :width="width" :height="height"
           preserveAspectRatio="none" :data-testid="printed.layout+'-artwork'" pointer-events="none"/>
    <path v-else-if="corner" :d="'M0 '+corner.depth_mm+'V0H'+corner.width_mm" stroke="#ffbd73" stroke-width="2" stroke-dasharray="6 6" fill="none"/>
    <g :transform="loc([-base,0])">
      <title>固定座 {{ 2*halfX }} × {{ 2*halfY }} × {{ MOUNT_THICKNESS_MM }} mm，与机械臂底座同心</title>
      <rect data-testid="mount-plate" :x="-halfX" :y="-halfY" :width="2*halfX" :height="2*halfY"
            fill="#374351" stroke="#ffbd73" :stroke-width="printed?0.5:2" />
      <rect :x="-base" :y="-base" :width="2*base" :height="2*base" rx="12"
            :fill="corner?'#684528':'#49586a'" :stroke="corner?'#ffbd73':'#91a3b5'" />
      <circle r="41" fill="#1b2734" :stroke="corner?'#ffbd73':'#91a3b5'" stroke-width="6" />
      <text y="6" text-anchor="middle">底座</text>
    </g>
    <g v-if="!corner" :transform="loc([0,0])">
      <path d="M0 -68V0H47" stroke="#93baff" stroke-width="3" fill="none" />
      <text x="5" y="-54">+Y</text>
      <text x="52" y="6">+X</text>
    </g>
    <g v-for="([x,y,w,h],idx) in grayPatches" :key="'gray'+idx" data-testid="gray-patch">
      <title>底板灰块（{{ x }}, {{ y }}）· {{ w }} × {{ h }} mm</title>
      <rect :x="x" :y="y" :width="w" :height="h" fill="#717986" stroke="#abbdcb" stroke-width="1.5"/>
      <rect :x="x+w/4" :y="y+h/4" :width="w/2" :height="h/2" fill="none" stroke="#68f6ea" stroke-width="1.5"/>
    </g>
    <g v-if="corner&&!printed" stroke="#d9e5f6" fill="#d9e5f611" stroke-width="1">
      <polygon v-for="(points,i) in paper" :key="i" :points="points"/>
    </g>
    <g v-for="(mark, i) in markers" :key="i" :transform="loc(mark)" v-show="!printed||!!board">
      <title>ArUco {{ String(i+1).padStart(2,'0') }}</title>
      <rect :x="-table.marker_size_mm/2" :y="-table.marker_size_mm/2" :width="table.marker_size_mm"
            :height="table.marker_size_mm" :rx="printed?0:4" stroke-width="2" :fill="printed?'none':'#1b2734'"
            :stroke="board && !board.ids.includes(i+1) ? '#ef6565' : i<6 ? '#6faaff' : '#c59df8'" />
      <text v-if="!printed" y="7" text-anchor="middle">{{ String(i+1).padStart(2,'0') }}</text>
    </g>
    <g v-for="{bounds,name,color,pad} in regions" :key="name" :transform="loc([bounds[0],bounds[3]])">
      <rect v-if="corner&&pad&&!printed" :x="-pad" :y="-pad"
            :width="Math.max(0,bounds[2]-bounds[0]+pad*2)" :height="Math.max(0,bounds[3]-bounds[1]+pad*2)"
            fill="none" :stroke="color" stroke-width="2" stroke-dasharray="6 5"/>
      <rect :width="Math.max(0,bounds[2]-bounds[0])" :height="Math.max(0,bounds[3]-bounds[1])"
            :fill="color" fill-opacity=".11" :stroke="color" stroke-width="2" :stroke-dasharray="corner?'none':'6 5'" />
      <text v-if="pad&&!printed" v-bind="regionLabel(bounds,pad)" :style="{fill:color}" pointer-events="none">{{ name }}</text>
    </g>
    <g v-if="printed && trialPositions" :data-testid="printed.layout+'-trial-points'">
      <circle v-for="[u,v] in printed.samples" :key="u" :cx="u" :cy="v" r="7" fill="#00615b" stroke="white" stroke-width="2">
        <title>试摆中心 {{u}}, {{v}} mm</title>
      </circle>
    </g>
    <rect v-for="(obs,i) in table.obstacles" :key="i" :transform="loc([obs[0],obs[4]])"
          :width="Math.max(0,obs[3]-obs[0])" :height="Math.max(0,obs[4]-obs[1])" fill="#f85e5540" stroke="#ff8b81" />
    <rect v-if="drop&&editDrop" class="target-area" data-testid="drop-area"
          :transform="loc([table.place_bounds[0],table.place_bounds[3]])"
          :width="Math.max(0,table.place_bounds[2]-table.place_bounds[0])"
          :height="Math.max(0,table.place_bounds[3]-table.place_bounds[1])"
          @click="selectDrop"><title>点击选择 B 点，也可在表单输入位置</title></rect>
    <g v-if="table.destinations?.length" pointer-events="none">
      <g v-for="entry in table.destinations" :key="entry.id" data-testid="numbered-drop" :transform="loc(entry.xy)" :color="colors[entry.color].swatch">
        <title>{{entry.id}} 号 · {{colors[entry.color].name}}</title>
        <circle :r="printed?.circleRadius??FIXED_CLEARANCE_MM" fill="currentColor" :fill-opacity="printed ? .28 : .14" stroke="currentColor" :stroke-width="editNumber===entry.id?4:2" :stroke-dasharray="editNumber===entry.id?'':'6 4'"/>
        <g v-if="printed && table.colored_trays" fill="currentColor" stroke="currentColor" data-testid="physical-tray">
          <circle :r="Math.max(0,resolvedTray(table,entry).tray_radius_mm)" fill-opacity=".45"/>
          <circle :r="Math.max(0,resolvedTray(table,entry).inner_radius_mm)" fill="white" fill-opacity=".36"/>
          <circle :r="Math.max(0,resolvedTray(table,entry).bottom_radius_mm)" fill-opacity=".2"/>
        </g>
        <path v-if="printed" d="M-10 0H10 M0 -10V10" stroke="#16272c" stroke-width="2"/>
        <template v-else>
          <circle r="18" fill="currentColor"/>
          <text y="7" text-anchor="middle" style="fill:#101925;font-size:21px">{{entry.id}}</text>
        </template>
      </g>
    </g>
    <rect v-if="editNumber" data-testid="number-area" width="100%" height="100%" class="target-area" @click="selectDrop">
      <title>点击调整 {{ editNumber }} 号位置</title>
    </rect>
    <g v-if="drop&&!table.destinations?.length" data-testid="drop-marker" :transform="loc(drop)" pointer-events="none">
      <circle :r="FIXED_CLEARANCE_MM" fill="#5bc6ff16" stroke="#74e6ff" stroke-dasharray="5 4" stroke-width="2"/>
      <path d="M-15 0H15M0-15V15" stroke="#74e6ff" stroke-width="3"/>
      <text x="12" y="-10" style="fill:#9aeaff">B</text>
    </g>
    <g v-for="p in picks" :key="'p'+label(p)" :transform="loc(p)" role="button" tabindex="0"
       class="dot" :aria-label="'取料点 '+label(p)" @click="emit('pick',p)" @keydown.enter="emit('pick',p)">
      <title>{{ label(p) }}</title>
      <circle :r="equal(p,selected)?11:8" fill="#71b9fa" :stroke="equal(p,selected)?'#fff':'#183930'" stroke-width="3" />
    </g>
    <g v-for="pair in placements" :key="'t'+label(pair.place)" :transform="loc(pair.place)" class="dot"
       role="button" tabindex="0" :aria-label="(drop?'B 点 ':'落盘点 ')+label(pair.place)"
       @click="emit('place',pair)" @keydown.enter="emit('place',pair)">
      <title>{{ label(pair.place) }} · {{ pair.reason || '通过' }}</title>
      <circle :r="current === pair ? 11 : 8" :fill="pair.ok ? '#47d294' : '#ff7676'" :stroke="current === pair?'white':'#1b2734'" stroke-width="3" />
    </g>
    <g v-if="printed" pointer-events="none" text-anchor="middle">
      <text :x="width/2" :y="height-41" style="fill:#2a434b">{{ printed.label }} · {{ width }} × {{ height }} × {{ printed.thickness }} mm</text>
      <text :x="width/2" :y="height-17" style="fill:#2a434b">U 型卡口 {{ uSlot.right-uSlot.left }} × {{ uSlot.depth }} mm</text>
    </g>
    <g v-else pointer-events="none" text-anchor="end">
      <text :x="width-14" :y="height-16">{{ width }} × {{ height }} mm</text>
      <text v-if="corner" :x="width-14" :y="height-45" style="fill:#ffbd73">缺口 {{ corner.width_mm }} × {{ corner.depth_mm }}</text>
    </g>
  </svg>
  <p v-else class="warn">请检查板面边界。</p>
</template>

<style scoped>
.board { display:block; width:100%; min-height:0; height:100%; background:#10171f; border-radius:6px; }
.board text { fill:#d6e3f5; font: 600 18px var(--mono), sans-serif; }
.dot { cursor:pointer; }
.target-area { fill:transparent; cursor:crosshair; }
.target-area:hover { fill:#80edff19; }
.dot:hover circle, .dot:focus-visible circle { stroke:white; }
</style>
