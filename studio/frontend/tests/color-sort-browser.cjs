// node tests/color-sort-browser.cjs [dist] [optional-screenshot-folder]
// All network, sockets, frames and arm responses are simulated in this process.
const assert = require('node:assert/strict')
const path = require('node:path')
const { chromium } = require('playwright')
const dist = path.resolve(process.argv[2] || 'dist')
const out = process.argv[3]
const root = '/api/color-sort'
const errors = [], writes = []
const ticks = [900, 1800, 1601, 2066, 2100, 2400]
const telemetry = {
  ts: 1, state: 'IDLE_MONITOR', sync_mode: 'pc', estop: false,
  follower_connected: true, leader_connected: false, torque_requested: true,
  follower_port: 'SIM_F', leader_port: 'SIM_L', poll_hz: 40, latency_ms: 5, torque_enabled: true,
  firmware: { version: 1, session: 42, mode: 'pc', authorized: true, fault: 0, fresh: true },
  pulse_owner: true, pulse_token: 'sim', limit_status: Array(6).fill('ok'),
  follower_ticks: ticks, commanded_ticks: ticks,
  joint_limits: Array(6).fill([0,4095]), urdf_joints: { joint1: 0 },
  tcp: { x_mm: 0, y_mm: 0, z_mm: 0, roll_deg: 0, pitch_deg: 0, yaw_deg: 0 },
  job: { running: false, kind: '', pid: null },
  error: '', motion_label: '', motion_progress: 0, record_frames: 0, record_fps: 0,
}
const health = {
  scene_type: 'lightbox', sort_table: null, scene_preview: null,
  job: telemetry.job, telemetry, yaml: { front_cam: '0', wrist_cam: '1' }, sorting_config: {}, policies: [], datasets: [],
  calibration: {
    zero_ticks: Array(6).fill(2048), sign: Array(6).fill(1), offset_deg: Array(6).fill(0),
    gripper_open_ticks: 1195, gripper_closed_ticks: 2833, jaw_max_travel_m: 0.025,
  },
}

const config = {
  collision_only_mode: false,
  pick: [[15,30,100,-70], [280,30,250,-70], [280,442,250,70], [15,442,100,70], [147.5,236,175,0]],
  place: [[350,30,100,80], [600,30,250,80], [600,442,250,220], [350,442,100,220], [475,236,175,150]],
  wrist: { center:[320,240], hold_box:[280,205,80,70], matrix:[[0.1,0],[0,0.15]], yaw_deg:12 },
  pick_z: 18, place_z: 45, transit_z: 110, hover_mm: 35, open_tick: 1450, close_tick: 2400, roll_tick: 2048,
}
const contexts=['front_pick','front_place','wrist_pick','wrist_place']
const releasePlane={center:[320,240],matrix:[[0.25,0],[0,-0.25]]}
const open = {
  ...config,pick:[],place:[],
  table:{
    surveyed:false,board_bounds:[-250,-300,450,300],pick_bounds:[75,60,215,170],place_bounds:[65,-160,205,-60],
    stone_radius_mm:9,stone_height_mm:18,rim_height_mm:12,tray_radius_mm:45,inner_radius_mm:35,reserve_mm:0,uncertainty_mm:2,
    start_ticks:ticks,obstacles:[[-220,130,0,-150,190,80]],
    marker_xy:[[-190,245],[60,245],[390,245],[390,-245],[60,-245],[-190,-245],[-180,0],[320,-110],[320,110]],
    marker_size_mm:48,board_tol_mm:3,drift_tol_mm:2,camera:{fx:465,fy:465,cx:320,cy:240,dist:[0,0,0,0,0]},
    camera_controls:{front:{},wrist:{}},
    profiles:Object.fromEntries(contexts.map(k=>[k,{gray_roi:[12,12,24,24],target_gray:100,gain_bgr:[1,1,1],max_clip_pct:7,min_sharpness:5,max_cast_pct:25}])),
    release:{hover:releasePlane,lower:releasePlane,max_step_mm:4,max_total_mm:8,max_steps:3,tolerance_mm:2,yaw_deg:0},
  },
}
const corner = structuredClone(open)
for(const name of ['front_pick','front_place'])corner.table.profiles[name].gray_board_mm=[489,282,72,72]
Object.assign(corner.table,{
  board_bounds:[-139.7,-540,660.3,60],corner:{width_mm:168,depth_mm:120,surface_z_mm:0},
  pick_bounds:[148.6,-174.3,218.6,-84.3],place_bounds:[-41.4,-229.3,68.6,-129.3],
  start_ticks:[1252,1730,2089,2803,2048,1550],obstacles:[],
  marker_xy:[[215,46],[310,46],[460,48],[460,460],[260,460],[50,460],[355,365],[125,385],[436,208]]
    .map(([u,v])=>[u-139.7,60-v]),
})
const measured=structuredClone(corner)
const paper=[[241,35],[365,35],[482,35],[485,427],[225,435],[67,432],[320,323],[150,434],[476,276]]
Object.assign(measured,{open_tick:1195,close_tick:2833,pick_z:5,place_z:15})
Object.assign(measured.table,{
  fixed_drop:{xy:[13.6,-179.3]},trial_markers:true,marker_size_mm:46,stone_height_mm:20,stone_radius_mm:23,
  camera:{fx:272.18,fy:272.18,cx:320,cy:240,dist:[.010001,0,0,0,0]},
  marker_xy:paper.map(([u,v])=>[u-139.7,60-v]),
})
for(const p of Object.values(measured.table.profiles))delete p.gray_board_mm
const r1=structuredClone(measured)
r1.wrist.hold_box=[164,242,307,215]
const printedCodes=[[321,42],[446,42],[571,42],[571,435],[307,435],[147,435],[400,323],[227,435],[571,276]]
Object.assign(r1.table,{
  board_model:'u_r1',board_bounds:[-219.7,-540,580.3,60],corner:{width_mm:248,depth_mm:120,surface_z_mm:0},
  pick_bounds:[130.3,-185,240.3,-70],place_bounds:[-72.7,-287,49.3,-169],
  marker_xy:printedCodes.map(([u,v])=>[Number((u-219.7).toFixed(1)),60-v]),trial_markers:false,
  fixed_drop:{xy:[46.3,-234]},unfold:{left_mm:200,height_mm:450},
  destinations:[{id:1,color:'green',xy:[46.3,-234]},{id:2,color:'red',xy:[-63.7,-172]},{id:3,color:'brown',xy:[-69.7,-284]}],
})
const r2=structuredClone(r1)
Object.assign(r2,{pick_z:6,place_z:16,transit_z:81})
Object.assign(r2.table,{
  board_model:'u_r2',board_bounds:[-219.7,-490,410.3,60],corner:{width_mm:248,depth_mm:120,surface_z_mm:1},
  pick_bounds:[100.3,-185,240.3,-50],place_bounds:[-87.7,-288,18.3,-157],
  fixed_drop:{xy:[15.3,-230]},
  destinations:[{id:1,color:'green',xy:[15.3,-230]},{id:2,color:'red',xy:[-84.7,-160]},{id:3,color:'brown',xy:[-84.7,-285]}],
})
for (const key of ['front_pick','front_place'])r2.table.profiles[key].gray_roi=[440,272,16,16]
const board={ids:[1,2,3,4,5,6,7,8,9],fit_ids:[1,2,3,4,5,6],errors_mm:{7:0.5,8:0.9,9:1.3},max_error_mm:1.3}
const quality={context:'front_pick',ok:true,gray_bgr:[91,92,94],corrected_gray_bgr:[98,99,100],cast_pct:2,clip_pct:0,sharpness:40}
const quad=[[493,278],[520,277],[522,303],[492,305]]
function qualityAt(table,context) {
  return {...quality,context,gray_quad_uv:table.profiles[context].gray_board_mm?quad:undefined}
}
const job={id:'c'.repeat(32),phase:'running',message:'试算中',results:[],total:2}
let mapDone=true
const surveys=new Map()
const surveyKey=table=>(table.board_model==='u_r2'?'r2':table.board_model==='u_r1'?'r1':table.corner?'corner':'rect')+'-'+!!table.fixed_drop
const state = {
  // The load-acknowledgement cases below exercise the strict runtime policy.
  collision_only_mode: false, control_version: 0x123456789abc,
  scene_type: health.scene_type, calibration_id:'',
  phase:'idle', config:null, message:'请先完成双摄标定。', scene:null, scan_id:'', plan_id:'', image:'', wrist_image:'',
  steps:['张开夹爪','接近玉石','移至预抓高度','夹爪视觉纠偏','下降抓取','合爪','提起核验','搬运至同色盘','下降至释放高度','松爪','垂直撤离','复核落点'],
  corrections:[], color:'green', step:'',
}
const stone = { kind:'stone', color:'green', uv:[154,221], xy:[183,-14], radius_mm:15, box:[137,204,34,34] }
const unfoldSteps = ['展开 · 抬肘','展开 · 抬肩','展开 · 对正底座','展开 · 转入板内','展开 · 预定位']
const unfoldWarning = /请确认夹爪空置.*先自动张开夹爪，再抬肘、抬肩展开/
const fixedSteps = ['张开夹爪','接近玉石','移至预抓高度','夹爪视觉纠偏','下降至观察高度','近距复核',
  '下降抓取','合爪前预检','合爪','试提核验','提起核验','搬运至 B 点','释放前缓降','下降至释放高度',
  '松爪前复核','松爪','夹爪复核落点','垂直撤离','移出落点','复核落点']
const contact = {target:2833, actual:1781, hold:2833}
const graspPlan = {roll_tick:2220,angle_deg:15.1,width_mm:22.7,clearance_mm:6.8,offset_mm:[1.2,-0.9],point_count:5,candidates:[
  {roll_tick:2048,width_mm:45.8,reason:'夹取宽度超限'},
  {roll_tick:2220,width_mm:22.7,clearance_mm:6.8,neighbor_mm:16.45,reason:'已选用'},
  {roll_tick:1880,reason:'相机罩净距不足'},
]}
const retry = {recovery_count:1, recovery_message:'首次空抓，复核通过后重新夹取。'}
let stress,holdStress=false,stressLookupError=false
function mockStress({mode,scenario,seed,rounds}) {
  const success={rounds:1,passed:1,first_ok:3,attempts:3,retries:0,unavailable:0,assistance:0,recognized:3,stones:3,mean_ms:45}
  const failure={rounds:1,passed:0,first_ok:0,attempts:1,retries:1,unavailable:1,assistance:1,recognized:2,stones:3,mean_ms:85}
  const combined={rounds:2,passed:1,first_ok:3,attempts:4,retries:1,unavailable:1,assistance:1,recognized:5,stones:6,mean_ms:65}
  const ok={seed,scenario:'normal',passed:true,recognized:3,completed:3,attempts:3,first_ok:3,retries:0,unavailable:false,
    ms:45,reason:'',order:[3,1,2],stones:[{color:'green',xy:[156,-111],angle_deg:12.3,width_mm:30},
      {color:'red',xy:[194,-132],angle_deg:97,width_mm:35},{color:'brown',xy:[220,-172],angle_deg:40,width_mm:32}]}
  const failed={...ok,seed:seed+rounds-1,scenario:'combined',passed:false,recognized:2,completed:0,attempts:1,
    first_ok:0,retries:1,unavailable:true,ms:85,reason:'相邻玉石没有足够夹取空间',order:[1,3],
    shift_px:[-8,3],shadow_strength:0.38}
  const data={id:'f'.repeat(32),phase:'running',message:'筛查中',simulated:true,mode,scenario,seed,
    total:rounds,done:1,elapsed_ms:45,stats:success,groups:{normal:success},results:[ok]}
  const final={...data,phase:'completed',message:'测试完成',done:rounds,elapsed_ms:rounds===1?85:130,
    groups:rounds===1?{combined:failure}:{normal:success,combined:failure},
    stats:rounds===1?failure:combined,results:rounds===1?[failed]:[ok,failed]}
  return {initial:rounds===1?final:data,final}
}
function fixedScene(table) {
  const destination={kind:'fixed',uv:[125,192],xy:table.fixed_drop.xy,radius_mm:45,outer_radius_mm:45,box:[89,156,72,72]}
  const a={...stone,xy:[184,-128],uv:[260,150],box:[243,133,34,34]}
  return {stone:a, tray:null, destination, items:[a],reason:''}
}
const tray = { kind:'tray', color:'green', uv:[480,200], xy:[186,139], radius_mm:42, box:[420,140,120,120] }
const items = [stone, {...stone, color:'red', uv:[90,95], box:[73,78,34,34]}, {...stone, color:'white', uv:[228,356], box:[211,339,34,34]}, tray,
  {...tray, color:'blue', uv:[410,88], box:[366,44,88,88]}, {...tray, color:'yellow', uv:[522,354], box:[467,299,110,110]}]
let image, wrist, holdPlan = false
const captureState={
  settings:{enabled:false,round_start:true,before_pick:true,after_pick:true,wrist:true,
    failure:true,deduplicate:true,to_yolo:true,session:''},
  root:'C:/offline/auto_capture',day:'2026-12-26',active_session:'auto-20261226',
  today:{front:38,wrist:17,duplicates:13,pending:26,dropped:0,failures:2},
  queued:0,paused:false,last_error:'',
}
const capturedSample=(n,meta={},revision=0,reviewed=false)=>({
  id:n.toString().padStart(32,'0'),width:640,height:480,name:'R1-'+n+'.png',split:'train',
  session:'比赛 A-01',meta:{source:'auto_sort',camera:'front',event:'before_pick',step:'取料确认',...meta},
  revision,reviewed,polygons:[],
})
const captureSamples=[
  capturedSample(1,{source:'import'}),capturedSample(2,{},1,true),capturedSample(3,{},1),
  capturedSample(4,{camera:'wrist'}),capturedSample(5,{event:'failure',reason:'目标贴靠'}),
]
let sampleReads=0
const pickDraft = {points: [[348.16,99.27,347,48],[445.9,134.91,349,-170],[404.94,181.45,190,-165],
  [305.5,133.81,192,40],[379.09,133.58,280,-65]], error_mm:5.248}
let planToken = 0
const nextPlanningToken = () => (++planToken).toString(16).padStart(32,'0')
function mockPick(table, source='preset') {
  const green=table.destinations.find(d=>d.color==='green')
  const preset=source==='preset'
  return {available:true,source,ready:false,taught:!preset,plan_id:'',planning_token:nextPlanningToken(),reason:'请先生成并预演抓放路径。',
    number:green.id,place_xy:green.xy,pick_xy:preset?[200.3,-145]:[180,-100],
    board_xy:preset?[420,205]:undefined,inset_mm:preset?[40,40]:undefined}
}
let planDriftOnce = false
async function mock(route) {
  const request = route.request()
  const { hostname, pathname: url } = new URL(request.url())
  if (hostname !== 'studio.invalid') return route.abort()
  const json = data => route.fulfill({ json: data })
  if (url === '/' || url.startsWith('/assets/')) return route.fulfill({ path: path.join(dist, url === '/' ? 'index.html' : url) })
  // Render the risk snapshot against bundled model assets. All I/O stays inside this fixture.
  if ((state.risk || state.fixed_pick?.ready) && (url === '/urdf/nexarm.urdf' || /^\/urdf\/meshes\/[a-z0-9_]+\.STL$/i.test(url))) {
    return route.fulfill({ path:path.join(__dirname,'../../assets',url),
      contentType:url.endsWith('.urdf')?'text/xml':'application/octet-stream' })
  }
  if (url === '/urdf/nexarm.urdf') return route.fulfill({ contentType:'text/xml', body:'<robot name="sim"><link name="base_link"/></robot>' })
  if (url === '/api/health') return json(health)
  if (url === '/api/photo-pose') return json({available:false})
  if (url === '/api/follower/pairing') return json({mac:''})
  if (url === '/api/follower/pulse') return json({ok:true})
  if (url === '/api/pick/status') return json({phase:'idle'})
  if (/^\/api\/cameras\/(front|wrist)\/stream$/.test(url))
    return route.fulfill({body:Buffer.from(image.split(',')[1],'base64'),contentType:'image/png'})
  if(request.method()==='GET'&&url===root+'/auto-capture')return json(captureState)
  if(url==='/api/seg/status')return json({available:true,weights:[],devices:[],active:'opencv',previous:'opencv',models:[],runs:[]})
  if(url==='/api/seg/samples'&&request.method()==='GET'){
    sampleReads++
    return json({samples:captureSamples,versions:[]})
  }
  if(url.startsWith('/api/seg/samples/')&&url.endsWith('/image'))
    return route.fulfill({body:Buffer.from(image.split(',')[1],'base64'),contentType:'image/png'})
  if (url === root + '/template') {
    const query=new URL(request.url()).searchParams
    const shaped=query.get('layout')==='corner'
    if(query.get('fixed')!=='true')return json(shaped?corner:open)
    if(query.get('layout')==='r2')return json(r2)
    if(query.get('layout')==='r1')return json(r1)
    if(shaped)return json(measured)
    const rect=structuredClone(open)
    Object.assign(rect,{open_tick:1195,close_tick:2833,pick_z:5,place_z:15})
    Object.assign(rect.table,{fixed_drop:{xy:[135,-110]},marker_size_mm:46})
    return json(rect)
  }
  if (url === root + '/saved-layout') {
    const query=new URL(request.url()).searchParams
    return json({config:surveys.get(query.get('layout')+'-'+query.get('fixed'))??null})
  }
  if (url === root + '/reachability/'+job.id) return json(mapDone ?
    {...job,phase:'completed',message:'已试算',results:[
      {pick:[75,60],place:[65,-160],ok:true,min_mm:3.4},
      {pick:[75,60],place:[205,-60],ok:false,min_mm:-2,reason:'盘沿干涉'},
    ]}:job)
  if (url === root + '/draft/pick' && request.method() === 'GET') return json(pickDraft)
  if (url === root + '/draft/place' && request.method() === 'GET')
    return route.fulfill({status:409, json:{detail:'还没有这个平面的草稿。'}})
  if(request.method()==='GET'&&url===root+'/stress'){
    if(stressLookupError)return route.fulfill({status:503,json:{detail:'暂时无法获取离线任务'}})
    return json(holdStress&&stress?{job:stress.initial,config:stress.config}:{job:null})
  }
  if (stress && request.method()==='GET' && url===root+'/stress/'+stress.initial.id)
    return json(holdStress?stress.initial:stress.final)
  if (url === root + '/status') {
    if (state.phase === 'planning' && !state.auto_run && !holdPlan) Object.assign(state, {
      phase:'ready', plan_id:'b'.repeat(32), expires_in_ms:state.config?.table&&!state.fixed_pick?1300:60000, message:'预检通过。'
    })
    return json({...state, auto_capture:captureState.paused?'paused':captureState.settings.enabled?'on':'off'})
  }
  if (url === root+'/fixed/preview' && request.method()==='GET') {
    return json({plan_id:state.fixed_pick.plan_id, fps:20,
      frames:Array.from({length:21},(_,i)=>[ticks[0]+Math.min(i,20-i)*12,...ticks.slice(1)])})
  }
  if (request.method() !== 'POST' || !url.startsWith(root)) {
    if (url !== '/favicon.ico') errors.push('Unexpected request ' + url)
    return route.abort()
  }
  const body = request.postDataJSON()
  const action = url.slice(root.length + 1)
  writes.push({action, body, headers:request.headers()})
  if (['fixed/start','auto','start'].includes(action)) {
    if (!Number.isSafeInteger(body.control_version) || body.control_version !== state.control_version)
      return route.fulfill({status:409,json:{detail:'本次启动请求已失效，请重新确认。'}})
    if (body.load_id !== undefined && (!state.possible_load || body.load_id !== state.load_id))
      return route.fulfill({status:409,json:{detail:'持物记录已变化，请重新确认。'}})
  }
  if (action==='fixed/teach'||action==='fixed/preset') {
    state.fixed_pick=mockPick(state.config.table,action==='fixed/teach'?'taught':'preset')
    return json(state.fixed_pick)
  }
  if (action==='fixed/plan') {
    const token = body.planning_token
    if (!token || token !== state.fixed_pick.planning_token || body.calibration_id !== state.calibration_id)
      return route.fulfill({status:409, json:{detail:'规划请求已失效。'}})
    state.fixed_pick.planning = true
    await new Promise(resolve=>setTimeout(resolve,850))
    if (token !== state.fixed_pick.planning_token) return route.fulfill({status:409, json:{detail:'已取消规划。'}})
    state.fixed_pick.planning = false
    state.fixed_pick.planning_token = nextPlanningToken()
    const planId = (state.fixed_pick.taught?'a':'d').repeat(32)
    Object.assign(state.fixed_pick,{ready:true,plan_id:planId,
      duration_s:12.5,min_clearance_mm:6.354,reason:''})
    const reply = {...state.fixed_pick}
    if (planDriftOnce) {
      planDriftOnce = false
      state.fixed_pick.plan_id = '9'.repeat(32)
    }
    return json(reply)
  }
  if (action==='fixed/cancel') {
    if (body.planning_token === state.fixed_pick.planning_token) {
      state.fixed_pick.planning = false
      state.fixed_pick.planning_token = nextPlanningToken()
    }
    return json(state)
  }
  if (action==='fixed/start') {
    if (state.possible_load) return route.fulfill({status:409, json:{detail:'上轮可能仍持物，请先处理并人工确认空爪。'}})
    if (body.calibration_id !== state.calibration_id) return route.fulfill({status:409, json:{detail:'工位标定已变化。'}})
    if (!body.confirmed || !body.confirmed_empty || body.fixed_plan_id !== state.fixed_pick?.plan_id)
      return route.fulfill({status:409, json:{detail:'抓放路径已变化，请重新核对。'}})
    state.control_version++
    const green = state.config.table.destinations.find(d => d.color === 'green')
    const batch = {id:'fixedA', current:green.id, items:[{number:green.id, color:'green', state:'pending', reason:'', rechecks:0}]}
    Object.assign(state, {phase:'planning', message:'正在核对双摄和工位。', auto_run:true, fixed_pick_run:true, color:'green', batch,
      risk:null, plan_id:'', scan_id:'', image:'', wrist_image:'', step:'识别玉石与落点', scene:null, corrections:[], contact:null,
      recovery_count:0, recovery_message:'', verification:null})
    return json({...state})
  }
  if(action==='auto-capture'){
    if(body.session==='验证场')return route.fulfill({status:409,json:{detail:'该场次不属于训练集'}})
    Object.assign(captureState,{settings:body,active_session:body.session||'auto-20261226'})
    return json(captureState)
  }
  if(action==='auto-capture/open')return json(captureState)
  if(action==='stress'){
    stress=mockStress(body)
    stress.config=structuredClone(body.config)
    return json(stress.initial)
  }
  if(stress&&action==='stress/'+stress.initial.id+'/stop'){
    holdStress=false
    return json({...stress.initial,phase:'stopped',message:'已停止测试'})
  }
  if (action === 'board/check') {
    const t=body.config.table
    const [left,,,top]=t.board_bounds
    const scale=.8, origin=t.corner?[-left*scale,top*scale]:[240,240]
    return json({
      all_slots:t.destinations?.map(d=>({id:d.id,xy:d.xy,uv:[origin[0]+scale*d.xy[0],origin[1]-scale*d.xy[1]],state:d.id===1?'unknown':'empty'})),
      image,raw_image:image,board:{...board,preview:{origin,scale}},
      quality:{front_pick:qualityAt(t,'front_pick')},simulated:body.simulate})
  }
  if (action === 'lighting/check') return json({image,raw_image:image,quality:qualityAt(body.config.table,body.context),simulated:body.simulate})
  if (action === 'reachability/build') return json(job)
  if (action === 'reachability/'+job.id+'/cancel') return json({...job,phase:'stopped',message:'已取消试算'})
  if (action === 'simulate') {
    if(body.config.table.fixed_drop) {
      const scene=fixedScene(body.config.table)
      const failure={occupied:'B 点有物体，未执行',blocked:'夹爪过早受阻',empty:'重抓后仍为空爪',
        sticky:'B 点夹爪复核失败 · 未观察到玉石落在 B 点'}[body.scenario]
      const ok=!failure
      const opened=ok||body.scenario==='sticky'
      const steps=body.scenario==='unfold'?[...unfoldSteps,...fixedSteps]:fixedSteps
      return json({...state,config:body.config,simulated:true,phase:ok?'completed':'error',steps,
        grasp_plan:body.scenario==='angle'?graspPlan:null,
        scene,initial:{scene,image},image,raw_image:image,mask_image:image,wrist_image:wrist,
        step:opened?(ok?'复核落点':'夹爪复核落点'):'',
        contact:opened?contact:null,...(['miss_once','empty'].includes(body.scenario)?retry:{}),
        simulation:{destination_xy:scene.destination.xy,tray_xy:null,writes:body.scenario==='occupied'?0:100,release_count:opened?1:0,release_error_mm:ok?1:null},
        verification:opened?{source:'wrist',jaw_open:true,cleared:ok,tray_frames:ok?2:0,landed_xy:ok?scene.destination.xy:undefined}:null,
        message:failure||'模拟已确认 B 点落地'})
    }
    const ok=['normal','random','shift','loaded'].includes(body.scenario)
    const released=ok||['sticky','outside','rim','covered'].includes(body.scenario)
    const verification=released?{jaw_open:true,cleared:true,tray_frames:ok?2:0}:undefined
    return json({...state,config:body.config,image,raw_image:image,mask_image:image,wrist_image:wrist,
      verification,step:released?'复核落点':'',
      simulated:true,simulation:{writes:released?120:0,release_count:released?1:0,release_error_mm:ok?1.2:null,seed:42,pick_xy:[154,100],tray_xy:[174,-150]},
      phase:ok?'completed':'error',message:ok?'已完成模拟抓放':'模拟拒绝 · '+body.scenario,board,
      quality,alignment:released?{stage:'释放高度',margin_mm:15,error_mm:1.2,delta:[1.2,0],stone_uv:[322,238],tray_uv:[327,238]}:null,
      drop_corrections:ok?[[3.1,1.8]]:[]})
  }
  if (action === 'draft/pick') return json(pickDraft)
  if (action === 'snapshot') return json({image:body.camera === 'front' ? image : wrist})
  if (action === 'calibrate') {
    const scene_type = body.config.table ? 'open_table' : 'lightbox'
    if (body.config.table) surveys.set(surveyKey(body.config.table),body.config)
    Object.assign(health, {scene_type, sort_table:body.config.table ?? null, scene_preview:null})
    Object.assign(state, {scene_type, config:body.config, collision_only_mode:body.config.collision_only_mode, needs_review:false,phase:'idle',scene:null,scan_id:'',plan_id:'',image:'',wrist_image:'',corrections:[],
      message:'已保存标定',calibration_id:(body.config.table?.destinations?'d':'a').repeat(32),step:'',steps:body.config.table?.fixed_drop?fixedSteps:state.steps})
  } else if (action === 'mode') {
    Object.assign(state, {collision_only_mode:body.collision_only_mode,config:{...state.config,...body},calibration_id:'e'.repeat(32)})
  } else if (action === 'scan') {
    const valid = body.color === 'green'
    Object.assign(state, {phase:'scanned', fixed_pick_run:false, image, color:body.color, scan_id: valid ? 'a'.repeat(32) : '', plan_id:'', message:'请核对识别结果。', scene:state.config.table?.fixed_drop?fixedScene(state.config.table):{
      stone:valid ? stone : null, tray:valid ? tray : null, items, reason:valid ? '' : '未找到同色盘子',
    }})
  } else if (action === 'plan') Object.assign(state, {phase:'planning',auto_run:false,message:'正在预检'})
  else if (action === 'confirm-empty') {
    if (!state.possible_load || !body.load_id || body.load_id!==state.load_id)
      return route.fulfill({status:409,json:{detail:'持物记录已变化，请重新确认。'}})
    state.control_version++
    Object.assign(state, {possible_load:false, load_jammed:false, load_id:''})
  }
  else if (action === 'auto') {
    assert.equal(body.fixed_plan_id, undefined)
    if (state.load_jammed && (body.confirmed_empty !== true || body.load_id !== state.load_id))
      return route.fulfill({status:409,json:{detail:'上轮夹持后未确认释放，请人工核实空爪并绑定当前中断编号确认后再启动。'}})
    if(state.possible_load&&body.confirmed_empty!==true) return route.fulfill({status:409,json:{detail:'上轮中断，核对夹爪后再试。'}})
    if (body.calibration_id!==state.calibration_id) return route.fulfill({status:409,json:{detail:'请重新确认标定。'}})
    state.control_version++
    Object.assign(state, {possible_load:false, load_jammed:false, load_id:''})
    const batch=body.colors?{id:'roundA',current:1,items:state.config.table.destinations
      .filter(d=>body.colors.includes(d.color)).map(d=>({number:d.id,color:d.color,state:'pending',reason:'',rechecks:0}))}:null
    Object.assign(state, {phase:'planning',message:'自动识别并预检路径',auto_run:true,fixed_pick_run:false,color:body.color??body.colors[0],batch,risk:null,
      plan_id:'',scan_id:'',image:'',wrist_image:'',step:'',scene:null,corrections:[],contact:null,recovery_count:0,
      recovery_message:'',verification:null})
  }
  else if (action === 'start') {
    state.control_version++
    Object.assign(state, {phase:'running', plan_id:'', scan_id:'', wrist_image:wrist, step:'夹爪视觉纠偏', message:'夹爪视觉纠偏',corrections:[[2.3,-1.4]]})
    Object.assign(telemetry, {state:'JOG_CONTROL',motion_label:'按颜色分拣'})
  } else if (action === 'stop') {
    state.control_version++
    Object.assign(state, {phase:'stopped', message:'停止分拣，不自动回位。', plan_id:'', scan_id:''})
    Object.assign(telemetry, {state:'IDLE_MONITOR',motion_label:''})
  } else errors.push('Unexpected request ' + url)
  return json(state)
}
async function run() {
  const browser = await chromium.launch({ executablePath:process.env.NEXARM_CHROMIUM, args:['--enable-unsafe-swiftshader'] })
  let timer, page
  try {
    const context = await browser.newContext({ viewport:{width:1366,height:768}, serviceWorkers:'block' })
    await context.route('**/*', mock)
    await context.routeWebSocket('**/*', ws => {
      if (!ws.url().includes('/ws/telemetry')) return
      clearInterval(timer)
      const current = setInterval(() => ws.send(JSON.stringify(telemetry)), 70)
      timer = current
      ws.onClose(() => clearInterval(current))
    })
    page = await context.newPage()
    page.setDefaultTimeout(5500)
    page.on('pageerror', err => errors.push(err.message))
    const id = name => page.getByTestId(name)
    const checkRelease = async frames => {
      await page.getByText('张爪回读',{exact:true}).locator('..').filter({hasText:'已张开'}).waitFor()
      await page.getByText(frames+' / 2 帧',{exact:true}).waitFor()
    }
    const btn = name => page.getByRole('button',{name,exact:true})
    const click = name => btn(name).click()
    async function checkSortPreview(wide) {
      const streams = ['front','wrist'].map(role =>
        page.waitForRequest(request => new URL(request.url()).pathname === '/api/cameras/'+role+'/stream'))
      await click('查看双摄')
      const [front,wrist] = (await Promise.all(streams)).map(request => new URL(request.url()).searchParams)
      assert.equal(front.get('wide_left'),wide ? 'true' : null)
      assert.equal(wrist.has('wide_left'),false)
      await click('退出双摄预览')
    }
    const shot = async name => { if (out) await page.screenshot({path:path.join(out, name + '.png')}) }
    if (process.env.NEXARM_TEST_BOARD_LIGHTING_UI === '1') {
      image = wrist = await page.evaluate(() => document.createElement('canvas').toDataURL())
      await require('./board-lighting.cjs')({page, id, click, shot, health, state, surveys, r1, r2, board, quality, writes})
      assert.deepEqual(errors, [])
      console.log('PASS R1/R2 lighting: raw frames, sampling overlays, geometry gates and survey save')
      return
    }
    if (process.env.NEXARM_TEST_R2_SETUP_UI === '1') {
      // The old survey remains available until a new sheet is reviewed and saved.
      Object.assign(health,{scene_type:'open_table',sort_table:null,scene_preview:null})
      Object.assign(state,{scene_type:'open_table',config:null,collision_only_mode:true})
      surveys.set('r1-true',r1)
      await page.goto('https://studio.invalid/')
      await id('nav-sorting').click()
      await id('open-r2').click()
      assert.match(await id('guide-sheet').innerText(),/R2.*5 \/ 1/s)
      await id('table-back').click()
      await id('sort-guide-open').click()
      assert.match(await id('guide-sheet').innerText(),/R1.*4 \/ 0/s)
      assert.equal(writes.length,0)
      health.scene_preview=r2.table
      await page.reload()
      await id('nav-sorting').click()
      await id('sort-guide-open').click()
      assert.match(await id('guide-sheet').innerText(),/R2.*5 \/ 1/s)
      image=wrist=await page.evaluate(()=>document.createElement('canvas').toDataURL('image/png'))
      await id('guide-snapshots').click()
      await id('guide-checked').check()
      await id('guide-next').click()
      assert.equal(await id('r2-slot-position').innerText(),'235 / 290 mm')
      await id('slot-3').click()
      assert.equal(await id('r2-slot-position').innerText(),'135 / 345 mm')
      await id('guide-contest-stones').check()
      await shot('r2-guide')
      await id('guide-next').click()
      await id('guide-confirm').check()
      await id('guide-next').click()
      await page.getByText(/R2 首次保存后使用严格复核模式.*连续运行模式/).waitFor()
      await id('confirm-action').click()
      await id('contest').waitFor()
      assert.equal(state.config.table.board_model,'u_r2')
      assert.equal(state.config.collision_only_mode,false)
      assert.ok(!state.config.table.colored_trays)
      assert.equal(surveys.get('r1-true'),r1)
      assert.equal(surveys.get('r2-true'),state.config)
      assert.deepEqual(writes.map(w=>w.action),['snapshot','snapshot','board/check','calibrate'])
      await id('sort-mode-toggle').filter({hasText:'严格复核模式'}).click()
      await id('sort-mode-toggle').filter({hasText:'连续运行模式'}).waitFor()
      assert.equal(writes.at(-1).action,'mode')
      assert.deepEqual(writes.at(-1).body,{collision_only_mode:true})
      assert.equal(state.config.table.board_model,'u_r2')
      assert.equal(surveys.get('r1-true'),r1)
      if(await id('sort-advanced').getAttribute('aria-expanded')==='false')await id('sort-advanced').click()
      await id('table-stress').click()
      await id('stress-workspace').waitFor()
      await page.getByLabel('测试轮数').fill('2')
      await id('stress-start').click()
      await id('stress-progress').filter({hasText:'已完成 2 / 2'}).waitFor()
      assert.equal(writes.at(-1).body.config.table.board_model,'u_r2')
      assert.equal(writes.at(-1).action,'stress')
      assert.deepEqual(errors,[])
      console.log('PASS R1/R2 startup previews, R2 strict setup, isolated surveys, dual capture, offline stress')
      return
    }
    if (process.env.NEXARM_TEST_FIXED_PICK_UI === '1') {
      // Chromium can be using software WebGL on machines without a GPU.
      page.setDefaultTimeout(30000)
      const station=structuredClone(process.env.NEXARM_TEST_BOARD==='r1'?r1:r2)
      const revision=station.table.board_model==='u_r1'?'R1':'R2'
      if(revision==='R2'){
        Object.assign(station.table,{colored_trays:true,tray_radius_mm:40,inner_radius_mm:35,
          bottom_radius_mm:22.5,rim_height_mm:20,floor_height_mm:3,max_drop_mm:40})
        station.place_z=35
      }
      station.table.surveyed=true
      station.table.contest_stones=true
      const pick=mockPick(station.table)
      Object.assign(health,{scene_type:'open_table',sort_table:station.table})
      const resumableBatch={id:'round-prev',current:null,can_resume:true,items:[
        {number:1,color:'green',state:'completed',reason:'',rechecks:0},
        {number:2,color:'red',state:'skipped',reason:'邻石贴靠',rechecks:1},
        {number:3,color:'brown',state:'completed',reason:'',rechecks:0},
      ]}
      Object.assign(state,{scene_type:'open_table',config:station,fixed_pick:pick,phase:'completed',
        fixed_pick_run:false,batch:resumableBatch,collision_only_mode:true,
        calibration_id:'mock-'+revision,seg_model_id:'opencv',wrist_seg_model_id:'opencv',message:'本轮完成，1 项跳过。'})
      await page.goto('https://studio.invalid/')
      await id('nav-sorting').click()
      await id('contest').waitFor()
      assert.ok((await id('contest').innerText()).includes(revision+' 实体板'))
      await id('color-sort').getByRole('heading',{name:'智能分拣',exact:true}).waitFor()
      await id('sort-mode-toggle').waitFor()
      const start=id('start-batch')
      const fixedBtn=id('fixed-pick-run')
      const setup=id('pick-setup')
      assert.equal(await setup.count(),0)
      assert.equal(await id('check-green').isChecked(),true)
      assert.equal(await id('check-red').isChecked(),true)
      assert.equal(await id('check-brown').isChecked(),true)
      assert.equal(await id('check-green').isDisabled(),false)
      assert.match(await start.innerText(),/开始新一轮 · 3 项/)
      await id('resume-batch').waitFor()
      await id('only-scan').waitFor()
      await fixedBtn.waitFor()
      assert.match(await fixedBtn.innerText(),/测试抓取浅绿/)
      assert.equal(await fixedBtn.isEnabled(),true)
      assert.equal(writes.length,0)

      // Missing version blocks every motion, while a missing token only blocks a new fixed plan.
      const initialVersion=state.control_version
      delete state.control_version
      await id('batch-reason').filter({hasText:'无法核对控制状态版本'}).waitFor()
      assert.ok(await fixedBtn.isDisabled() && await start.isDisabled() && await id('resume-batch').isDisabled())
      state.control_version=initialVersion
      state.fixed_pick.planning_token='bad-token'
      await id('fixed-pick-reason').filter({hasText:'无法核对规划请求'}).waitFor()
      assert.ok(await fixedBtn.isDisabled() && await start.isEnabled())
      state.fixed_pick.planning_token=nextPlanningToken()

      // Cancelling auto-planning must not clear the resumable visual batch or open a stale confirmation dialog.
      const initialToken=state.fixed_pick.planning_token
      const cancelledPlan=page.waitForResponse('**/api/color-sort/fixed/plan')
      await fixedBtn.click()
      await id('sort-stop').filter({hasText:'取消规划'}).waitFor()
      await id('sort-stop').click()
      await fixedBtn.waitFor()
      await id('resume-batch').waitFor()
      assert.equal((await cancelledPlan).status(),409)
      assert.equal(await id('confirm-action').count(),0)
      assert.deepEqual(writes.map(w=>w.action),['fixed/plan','fixed/cancel'])
      assert.deepEqual(writes[0].body,{calibration_id:state.calibration_id,planning_token:initialToken})
      assert.deepEqual(writes[1].body,{planning_token:initialToken})
      assert.notEqual(state.fixed_pick.planning_token,initialToken)
      assert.equal(state.control_version,initialVersion)
      writes.length=0

      // Another page may own the in-flight planner. Use its observed token and never /stop.
      const observedToken=state.fixed_pick.planning_token
      state.fixed_pick.planning=true
      await page.reload()
      await id('nav-sorting').click()
      await id('sort-stop').filter({hasText:'取消规划'}).click()
      await id('resume-batch').waitFor()
      assert.deepEqual(writes.map(w=>w.action),['fixed/cancel'])
      assert.deepEqual(writes[0].body,{planning_token:observedToken})
      writes.length=0

      // Plan ID drift between fixed/plan and subsequent /status must abort before confirmation.
      planDriftOnce = true
      await fixedBtn.click()
      await page.getByText(/工位、轨迹或控制状态已变化/).waitFor()
      assert.equal(await id('confirm-action').count(),0)
      assert.deepEqual(writes.map(w=>w.action),['fixed/plan'])
      writes.length=0
      state.fixed_pick=mockPick(station.table)
      await page.reload()
      await id('nav-sorting').click()
      await fixedBtn.waitFor()

      // The gateway already rotated its token but the browser is still waiting for /status.
      // Cancelling now must preserve the visual single-step approval and ignore the late reply.
      await id('sort-advanced').click()
      await id('sort-scan').click()
      await id('sort-plan').click()
      await id('sort-start').waitFor()
      const approval=state.plan_id
      const submittedToken=state.fixed_pick.planning_token
      let release
      const delayed=new Promise(resolve=>{release=resolve})
      await page.route('**/api/color-sort/status',async route=>{
        const snapshot=structuredClone(state)
        await delayed
        await route.fulfill({json:snapshot})
      },{times:1})
      const statusRequested=page.waitForRequest('**/api/color-sort/status')
      writes.length=0
      await fixedBtn.click()
      await statusRequested
      assert.ok(state.fixed_pick.ready)
      assert.notEqual(state.fixed_pick.planning_token,submittedToken)
      await id('sort-stop').filter({hasText:'取消规划'}).click()
      await id('sort-start').waitFor()
      const lateReply=page.waitForResponse('**/api/color-sort/status')
      release()
      await (await lateReply).finished()
      await page.waitForRequest('**/api/follower/pulse')
      assert.equal(await id('confirm-action').count(),0)
      assert.deepEqual(writes.map(w=>w.action),['fixed/plan','fixed/cancel'])
      assert.deepEqual(writes[1].body,{planning_token:submittedToken})
      assert.equal(state.control_version,initialVersion)
      assert.equal(state.plan_id,approval)
      assert.ok(await id('sort-start').isEnabled())
      Object.assign(state,{fixed_pick:mockPick(station.table),phase:'completed',batch:resumableBatch,scene:null,scan_id:'',plan_id:''})
      writes.length=0
      await page.reload()
      await id('nav-sorting').click()

      // First uncached click auto-plans offline while keeping heartbeat alive, then opens confirmation.
      await fixedBtn.click()
      await id('sort-stop').waitFor()
      await page.waitForRequest('**/api/follower/pulse')
      await page.getByText(new RegExp(
        '浅绿 → 1 号盘心（板面 ' + (revision==='R1'?'266 / 294':'235 / 290') +
        ' mm）.*12\\.5 s.*6\\.35 mm.*向左 40 mm、向上 40 mm（板面 420 / 205 mm）.*目标盘占用/缺失/移位/遮挡.*缺少定位码时无法核对目标盘.*未识别到绿玉时也仅告警.*人工核对'
      )).waitFor()
      await id('cancel-action').click()
      assert.deepEqual(writes.map(w=>w.action),['fixed/plan'])
      await shot('pick-ready')

      // A status refresh during confirmation cannot silently replace its original version.
      await fixedBtn.click()
      await id('confirm-action').waitFor()
      state.control_version++
      const newerStatus=await page.waitForResponse('**/api/color-sort/status')
      await newerStatus.finished()
      await page.waitForRequest('**/api/follower/pulse')
      await id('confirm-action').click()
      await page.getByText(/工位、任务或夹爪状态已变化/).first().waitFor()
      assert.deepEqual(writes.map(w=>w.action),['fixed/plan'])

      // A fresh confirmation reuses the cached plan directly and binds the new control_version.
      await fixedBtn.click()
      await id('confirm-action').click()
      await id('sort-stop').waitFor()
      assert.deepEqual(writes.map(w=>w.action),['fixed/plan','fixed/start'])
      assert.equal(writes.at(-1).headers['x-nexarm-session'],String(telemetry.firmware.session))
      assert.deepEqual(writes.at(-1).body,{confirmed:true,confirmed_empty:true,
        control_version:initialVersion+1,
        allow_folded_open:true,calibration_id:'mock-'+revision,seg_model_id:'opencv',wrist_seg_model_id:'opencv',
        fixed_plan_id:state.fixed_pick.plan_id})
      image=wrist=await page.evaluate(()=>document.createElement('canvas').toDataURL('image/png'))
      Object.assign(state,{phase:'running',step:'下降抓取',image,wrist_image:wrist,scene:fixedScene(station.table)})
      await page.getByLabel('夹爪摄像头快照').waitFor()
      Object.assign(state.batch.items[0],{state:'completed',delivery_status:'unverified'})
      Object.assign(state,{phase:'completed',fixed_pick_run:true,message:'抓放动作已完成，已回待命位。请核对实际落盘情况。',step:'回待命位',
        verification:{source:'fixed_pick',delivery_status:'unverified',cleared:false}})
      await id('contest').getByText('落盘待核实').waitFor()
      await id('color-sort').getByText('动作完成 · 落盘待核实').waitFor()
      assert.equal(await id('sort-mode-toggle').count(),1)
      assert.equal(await id('check-green').isChecked(),true)
      assert.equal(await id('check-red').isChecked(),true)
      assert.equal(await id('check-brown').isChecked(),true)
      assert.doesNotMatch(await id('contest').innerText(),/已放好/)
      await shot('pick-complete')

      // Advanced settings exposes placement diagram, 3D preview, optional teaching, and single-step visual control.
      await id('sort-advanced').click()
      await page.getByText('请人工核对玉石是否落盘。').waitFor()
      assert.equal(await id('release-check').count(),0)
      await id('sort-plan').waitFor()
      await setup.locator('summary').click()
      assert.match(await id('pick-position').innerText(),/取料框右下角向左 40 mm、向上 40 mm/)
      const coordinates=await id('pick-board-xy').innerText()
      assert.match(coordinates,/向右 420 mm、向下 205 mm/)
      assert.match(coordinates,revision==='R1'?/向右 266 mm、向下 294 mm/:/向右 235 mm、向下 290 mm/)
      assert.equal(await id('preset-pick').count(),0)
      await id('preview-pick').click()
      const preview=id('pick-preview')
      await preview.waitFor()
      await preview.getByText(/重播/).waitFor()
      assert.equal(await preview.getByText(/加载失败/).count(),0)
      await shot('pick-preview')
      await id('pick-preview-close').click()
      await id('sort-advanced').click()

      // Stop during fixed-pick execution.
      await fixedBtn.click()
      await id('confirm-action').click()
      await id('sort-stop').click()
      await fixedBtn.waitFor()
      assert.equal(writes.at(-1).action,'stop')

      // Normal visual sorting still works seamlessly on the same page without fixed_plan_id.
      const afterStop=state.control_version
      await start.click()
      await id('confirm-action').click()
      await id('sort-stop').waitFor()
      assert.equal(writes.at(-1).action,'auto')
      assert.equal(writes.at(-1).body.control_version,afterStop)
      assert.equal(writes.at(-1).body.fixed_plan_id,undefined)
      assert.deepEqual(writes.at(-1).body.colors,['green','red','brown'])
      await id('sort-stop').click()
      await start.waitFor()

      // Optional teaching survives reload and respects remapped green slot.
      station.table.destinations[0].color='red'
      station.table.destinations[1].color='green'
      Object.assign(state,{phase:'idle',fixed_pick_run:false,batch:null,verification:null,scene:null,image:'',wrist_image:'',
        fixed_pick:mockPick(station.table),calibration_id:'remapped-'+revision})
      await page.reload()
      await id('nav-sorting').click()
      await id('sort-advanced').click()
      await setup.locator('summary').click()
      await id('teach-pick').click()
      await setup.getByText('180.0 / -100.0 mm').waitFor()
      assert.equal(writes.at(-1).action,'fixed/teach')
      assert.equal(writes.at(-1).headers['x-nexarm-session'],String(telemetry.firmware.session))
      assert.equal(writes.at(-1).body.calibration_id,state.calibration_id)
      await setup.getByText(revision==='R2'?'-84.7 / -160.0 mm':'-63.7 / -172.0 mm').waitFor()
      await page.reload()
      await id('nav-sorting').click()
      await id('sort-advanced').click()
      await setup.locator('summary').click()
      await id('preset-pick').waitFor()
      assert.equal(await id('pick-position').count(),0)
      await id('plan-pick').click()
      await setup.getByText(/最小净距 6.35 mm/).waitFor()
      await fixedBtn.click()
      await page.getByText(/浅绿 → 2 号盘心.*示教位置.*人工核对/).waitFor()
      await id('cancel-action').click()
      await id('preset-pick').click()
      await id('pick-position').waitFor()
      assert.equal(writes.at(-1).action,'fixed/preset')
      assert.equal(writes.at(-1).body.calibration_id,state.calibration_id)
      assert.equal(await id('preview-pick').isDisabled(),true)
      assert.match(await id('pick-board-xy').innerText(),revision==='R1'?/向右 156 mm、向下 232 mm/:/向右 135 mm、向下 220 mm/)

      // A stale teaching record must not require re-teaching before restoration.
      state.fixed_pick={available:true,source:'taught',taught:false,ready:false,plan_id:'',reason:'工位已变化。'}
      await page.reload()
      await id('nav-sorting').click()
      assert.equal(await fixedBtn.isDisabled(),true)
      await id('sort-advanced').click()
      await setup.locator('summary').click()
      await id('preset-pick').waitFor()
      assert.equal(await id('plan-pick').isDisabled(),true)
      await id('preset-pick').click()
      await id('pick-position').waitFor()
      assert.equal(await id('plan-pick').isEnabled(),true)
      assert.deepEqual(writes.slice(-2).map(w=>w.action),['fixed/preset','fixed/preset'])

      // Unconfirmed load lock disables fixed-pick and binds load_id when confirmed on normal auto in continuous mode.
      Object.assign(state,{possible_load:true,load_jammed:true,load_id:'e'.repeat(32),collision_only_mode:true})
      await id('possible-load').waitFor()
      assert.ok(await fixedBtn.isDisabled())
      await start.click()
      await page.getByText(/上轮中断时夹爪可能仍夹有玉石/).waitFor()
      await id('confirm-action').click()
      await id('confirm-action').click()
      await id('sort-stop').waitFor()
      assert.equal(writes.at(-1).action,'auto')
      assert.equal(writes.at(-1).body.confirmed_empty,true)
      assert.equal(writes.at(-1).body.load_id,'e'.repeat(32))
      assert.equal(writes.at(-1).body.control_version,state.control_version-1)
      await id('sort-stop').click()
      await start.waitFor()

      // Clearing a lock on another console supersedes both confirmations already shown here.
      const beforeClear=writes.length
      Object.assign(state,{possible_load:true,load_jammed:true,load_id:'f'.repeat(32)})
      await id('possible-load').waitFor()
      await start.click()
      await btn('已处理，夹爪空置').click()
      await btn('确认并开始').waitFor()
      Object.assign(state,{possible_load:false,load_jammed:false,load_id:'',control_version:state.control_version+1})
      await id('possible-load').waitFor({state:'hidden'})
      await btn('确认并开始').click()
      await page.getByText(/工位、任务或夹爪状态已变化/).first().waitFor()
      assert.equal(writes.length,beforeClear)

      // A local acknowledgement does not launch motion. A subsequent fresh click uses its new version.
      const beforeAck=state.control_version
      Object.assign(state,{possible_load:true,load_jammed:true,load_id:'1'.repeat(32)})
      await id('confirm-empty').click()
      await btn('确认夹爪已空').click()
      await id('possible-load').waitFor({state:'hidden'})
      assert.deepEqual(writes.slice(beforeClear).map(w=>w.action),['confirm-empty'])
      assert.deepEqual(writes.at(-1).body,{load_id:'1'.repeat(32),confirmed_empty:true})
      await start.click()
      await btn('确认并开始').click()
      await id('sort-stop').waitFor()
      assert.equal(writes.at(-1).action,'auto')
      assert.equal(writes.at(-1).body.control_version,beforeAck+1)
      assert.equal(writes.at(-1).body.load_id,undefined)
      await id('sort-stop').click()
      await start.waitFor()

      // Planning and 3D preview stay usable offline without a controller or pose read.
      Object.assign(telemetry,{state:'DISCONNECTED',firmware:null,follower_connected:false,torque_requested:false,torque_enabled:false})
      Object.assign(state,{possible_load:false,load_jammed:false,load_id:''})
      const offlineWrites=writes.length
      await page.reload()
      await id('nav-sorting').click()
      assert.ok(await fixedBtn.isDisabled())
      await id('sort-advanced').click()
      await setup.locator('summary').click()
      await id('plan-pick').click()
      await id('preview-pick').click()
      await preview.getByText(/重播/).waitFor()
      assert.deepEqual(writes.slice(offlineWrites).map(w=>w.action),['fixed/plan'])
      assert.deepEqual(errors,[])
      console.log('PASS',revision,'version-bound starts, scoped cancellation, late status, preserved single-step and batch, stale and refreshed load confirmation, offline preview, teaching, remapped slot')
      return
    }
    if (process.env.NEXARM_TEST_VERTICAL_UI === '1') {
      const plan = {step:'接近玉石', legs:[
        {kind:'orient', start:0, end:98, from_xyz:[0,0,228], to_xyz:[0,0,110]},
        {kind:'vertical', start:98, end:120, from_xyz:[0,0,110], to_xyz:[0,0,80]},
        {kind:'level', start:120, end:155, from_xyz:[0,0,80], to_xyz:[164,-180,80],
          sample_gap_mm:8.9, nearest:['左夹指','底板']},
      ]}
      Object.assign(health, {scene_type:'open_table', sort_table:r1.table})
      r1.table.contest_stones = true
      Object.assign(state, {scene_type:'open_table', config:r1, scene:fixedScene(r1.table),
        phase:'planning', auto_run:true, path_summary:[plan], calibration_id:'mock-r1', seg_model_id:'opencv'})
      await page.goto('https://studio.invalid/')
      await id('nav-sorting').click()
      const engine = id('contest').locator('.engine')
      await engine.filter({hasText:'标准玉石 · OpenCV'}).waitFor()
      Object.assign(state, {wrist_seg_model_id:'e'.repeat(32),wrist_pick_colors:['green']})
      await engine.filter({hasText:'全局 OpenCV · 浅绿预抓 YOLO'}).waitFor()
      assert.ok((await engine.getAttribute('title')).includes(state.wrist_seg_model_id))
      await shot('r1-wrist-pregrasp')
      state.wrist_pick_colors = null
      await engine.filter({hasText:'全局 OpenCV · 腕摄 YOLO'}).waitFor()
      state.wrist_seg_model_id = 'opencv'
      await engine.filter({hasText:'标准玉石 · OpenCV'}).waitFor()
      const panel = id('sort-path')
      await panel.locator('summary').waitFor()
      assert.equal(await panel.getAttribute('open'), null)
      await panel.locator('summary').click()
      assert.match(await panel.innerText(), /分段预检.*高位接近与摆正.*垂直升降.*等高横移.*8.9 mm/s)
      Object.assign(state, {phase:'running', step:plan.step,
        motion_feedback:[{...plan,measured_xyz_mm:[163.9,-179.9,80.1]}]})
      await panel.getByText(/实测终点/).waitFor()
      assert.match(await panel.innerText(), /执行记录.*163.9 \/ -179.9 \/ 80.1/s)
      // Both the snapshot and the mock preview share a 640×480 wrist image plane.
      image = wrist = await page.evaluate(() => {
        const canvas = document.createElement('canvas')
        canvas.width = 640
        canvas.height = 480
        return canvas.toDataURL('image/png')
      })
      const aim = id('contact-aim')
      async function expectContactAim(u = 319, v = 395, label = '低位抓取参考点') {
        await aim.locator(`g[transform="translate(${u} ${v})"]`).waitFor()
        assert.equal(await aim.getAttribute('viewBox'), '0 0 640 480')
        assert.equal(await aim.getAttribute('aria-label'), label)
        assert.equal(await aim.locator('path').evaluate(el => getComputedStyle(el).stroke), 'rgb(255, 69, 69)')
      }
      Object.assign(state, {step:'夹爪视觉纠偏', wrist_image:wrist, wrist_contact_uv:[319,395]})
      await expectContactAim()
      // The first recorded reference in the 13th review is well above contact.
      state.wrist_servo = {stage:state.step, state:'correcting', message:'复核预抓', aim_uv:[273.24,192.19], z_mm:43}
      await expectContactAim(273.24,192.19,'本帧动态瞄准点')
      const heading = aim.locator('xpath=ancestor::section[1]/h3')
      assert.match(await heading.innerText(), /本帧瞄准点\s*Z 43\.0 mm/)
      assert.doesNotMatch(await heading.innerText(), /低位抓取参考/)
      // The photo is no longer current while feedback is controlling the arm.
      const servo = id('sort-wrist-servo')
      Object.assign(state.wrist_servo, {z_mm:37.8, target_z_mm:42.5, compensation_ticks:[0,8]})
      await servo.filter({hasText:'目标高度 42.5 mm'}).waitFor()
      assert.match(await servo.innerText(), /实测高度 37.8 mm.*J2 \/ J3 补偿.*0 \/ \+8 ticks/s)
      assert.equal(await aim.count(),0)
      state.step = '恢复预抓高度'
      state.wrist_servo = {stage:state.step,state:'correcting',message:'正在抬升',
        z_mm:39.2, target_z_mm:45, compensation_ticks:[6,-1]}
      await servo.filter({hasText:'抬升中'}).waitFor()
      assert.match(await servo.innerText(), /实测高度 39.2 mm.*目标高度 45.0 mm.*\+6 \/ -1 ticks/s)
      assert.equal(await aim.count(),0)
      assert.ok(await id('estop').isEnabled())
      // Keep the old picture while a new observation is pending, without an old aim.
      state.step = '近距复核'
      await aim.waitFor({state:'detached'})
      state.wrist_servo = {stage:state.step, state:'retry', message:'等待重拍', z_mm:36.3}
      await page.getByText('等待重拍',{exact:true}).waitFor()
      assert.doesNotMatch(await servo.innerText(), /抬升中|目标高度|补偿/)
      assert.equal(await aim.count(), 0)
      state.wrist_servo = {...state.wrist_servo, aim_uv:[280.2,232.6], state:'aligned', message:'重拍完成'}
      await expectContactAim(280.2,232.6,'本帧动态瞄准点')
      assert.match(await heading.innerText(), /Z 36\.3 mm/)
      state.wrist_servo.aim_uv = [640,480]
      await aim.waitFor({state:'detached'})
      state.wrist_servo.aim_uv = [280.2,232.6]
      await expectContactAim(280.2,232.6,'本帧动态瞄准点')
      state.step = '下降至释放高度'
      await aim.waitFor({state:'detached'})
      assert.equal(await page.getByLabel('夹爪复核快照').isVisible(), true)
      Object.assign(state, {phase:'idle', step:'', wrist_image:'', auto_run:false})
      await click('查看双摄')
      await expectContactAim()
      assert.match(await heading.innerText(), /低位抓取参考\s*实时预览/)
      // A saved calibration must always be displayed using its own drawing.
      state.wrist_contact_uv = [306,398]
      await expectContactAim(306,398)
      await click('退出双摄预览')
      await aim.waitFor({state:'detached'})
      assert.equal(writes.length, 0)
      assert.deepEqual(errors, [])
      console.log('PASS vertical planning, measured pose and wrist contact aim with no control writes')
      return
    }
    // A configured scene without a survey is a visual preview only. Visiting
    // classification and setup must keep the same preview without saving it.
    for (const scene_type of ['open_table','lightbox']) {
      const isTable = scene_type === 'open_table'
      Object.assign(health, {scene_type, sort_table:null, scene_preview:isTable ? r2.table : null})
      state.scene_type = scene_type
      const table = id('table-overlay')
      const lamp = page.locator('button[title="显示灯箱边界"]')
      const expectScene = async (photo=false) => {
        // The classification tile hides its view toolbar with CSS.
        await (isTable ? table : lamp).waitFor({state:photo ? 'attached' : 'visible'})
        assert.equal(await (isTable ? lamp : table).count(), 0)
        if (isTable) assert.match(await table.getAttribute('title'), /R2 U 型卡口 · 630 × 550 × 5 mm/)
      }
      await Promise.all([
        page.waitForResponse('**/api/health'),
        isTable ? page.goto('https://studio.invalid/') : page.reload(),
      ])
      await expectScene()
      assert.match(await id('scene-label').innerText(), isTable ? /开放桌面.*未标定/ : /灯箱.*未标定/)
      await id('nav-pick').click()
      assert.equal(await id('pick-repo').inputValue(),isTable ? 'local/jade_pick_table_v1' : 'local/jade_pick_place_v1')
      assert.match(await id('pick-task').inputValue(),isTable ? /开放桌面/ : /灯箱/)
      await id('nav-vision').click()
      await btn('全局摄像头开关').waitFor()
      await expectScene(true)
      await Promise.all([page.waitForResponse('**/api/color-sort/status'), id('nav-sorting').click()])
      if(isTable){
        await id('sort-guide-open').click()
        await id('sort-guide').waitFor()
        assert.equal(await id('guide-next').isDisabled(),true)
        assert.match(await id('guide-sheet').innerText(),/R2.*5 \/ 1/s)
        await btn('调整底板、标记与夹爪参数').click()
      }else{
        assert.ok(await id('sort-scan').isDisabled())
        await click('标定灯箱')
      }
      assert.equal(await id('sort-auto').count(),0)
      if (isTable) {
        await id('table-calibration').waitFor()
        assert.equal(await id('layout-r2').getAttribute('aria-pressed'), 'true')
        assert.equal(await id('layout-r1').getAttribute('aria-pressed'), 'false')
        const sheet=await id('r2-dimensions').innerText()
        assert.match(sheet,/630 × 550 × 5/)
        assert.match(sheet,/169 × 120/)
        assert.match(sheet,/320, 110 \/ 460, 245/)
        assert.match(await id('r2-artwork').getAttribute('href'),/board-r2-/)
        assert.deepEqual(await id('numbered-drop').evaluateAll(els=>els.map(el=>el.getAttribute('transform'))),
          ['translate(235 290)','translate(135 220)','translate(135 345)'])
        assert.equal(await id('numbered-drop').first().locator('circle').getAttribute('r'),'45.5')
        assert.equal(await id('table-geometry-error').count(),0)
        await shot('r2-table')
        await id('tray-setup').locator('summary').first().click()
        assert.ok(!await id('enable-trays').isChecked())
        assert.equal(await id('physical-tray').count(),0)
        await id('enable-trays').check()
        await id('table-geometry-error').filter({hasText:'核对承料面高度和最大落差'}).waitFor()
        await id('tray-preset').click()
        assert.equal(await id('tray-release').inputValue(),'35')
        assert.equal(await id('table-geometry-error').count(),0)
        assert.equal(await id('physical-tray').count(),3)
        await id('tray-slot-2').locator('summary').click()
        await id('tray-2-tray_radius_mm').fill('85')
        await id('table-geometry-error').filter({hasText:'号盘重叠'}).waitFor()
        await id('tray-2-tray_radius_mm').fill('41')
        await id('tray-preset').click()
        await id('tray-overrides').waitFor()
        assert.equal(await id('tray-2-tray_radius_mm').inputValue(),'41')
        assert.equal(await id('table-geometry-error').count(),0)
        await shot('r2-trays')
        await id('enable-trays').uncheck()
        assert.equal(await id('physical-tray').count(),0)
        await id('tray-setup').locator('summary').first().click()
        await id('r2-trial').click()
        assert.equal(await id('r2-trial-points').locator('circle').count(),3)
        await id('r2-trial').click()
        await click('完整草稿')
        const editor=page.getByLabel('完整标定 JSON')
        const r2Draft=JSON.parse(await editor.inputValue())
        assert.equal(r2Draft.table.board_model,'u_r2')
        assert.equal(r2Draft.table.corner.surface_z_mm,1)
        assert.equal(r2Draft.pick_z,6)
        assert.equal(r2Draft.place_z,16)
        assert.equal(r2Draft.collision_only_mode,false)
        assert.ok(!r2Draft.table.colored_trays)
        assert.equal(r2Draft.table.destinations[1].tray_radius_mm,41)
        assert.equal(r2Draft.table.tray_radius_mm,40)
        assert.equal(r2Draft.table.surveyed,false)
        const wrongHeight=structuredClone(r2Draft)
        wrongHeight.table.corner.surface_z_mm=0
        await editor.fill(JSON.stringify(wrongHeight))
        await click('应用到草稿')
        await page.getByText(/厚或固定座位置与图纸不符/).waitFor()
        const wrongDrop=structuredClone(r2Draft)
        wrongDrop.table.destinations[1]=r1.table.destinations[1]
        await editor.fill(JSON.stringify(wrongDrop))
        await click('应用到草稿')
        await page.getByText(/R2 九码、取料区和三个编号落点须与图纸一致/).waitFor()
        await editor.fill(JSON.stringify(r2Draft))
        await click('应用到草稿')
        await id('r2-dimensions').waitFor()
        await id('layout-r1').click()
        await id('r1-dimensions').waitFor()
        assert.equal(await id('layout-r1').getAttribute('aria-pressed'), 'true')
        assert.match(await id('r1-artwork').getAttribute('href'),/board-r1-/)
        assert.match(await id('r1-dimensions').innerText(), /800 × 600 × 4/)
        assert.match(await id('r1-dimensions').innerText(), /169 × 120/)
        assert.equal(await id('numbered-drop').count(),3)
        assert.equal(await id('table-geometry-error').count(),0)
        assert.equal(await id('drop-right').count(),0)
        await shot('r1-table')
        await id('r1-trial').click()
        assert.deepEqual(await id('r1-trial-points').locator('circle').evaluateAll(els=>
          els.map(c=>[c.cx.baseVal.value,c.cy.baseVal.value])),[[360,140],[450,140],[405,235]])
        await shot('r1-trial')
        await id('r1-trial').click()
        assert.equal(await id('r1-trial-points').count(),0)
        await id('table-reach').click()
        await id('table-map').waitFor()
        assert.match(await page.getByLabel('取样间距').innerText(), /9 个取料点 × 3 个落点 · 27 组/)
        await id('table-setup').click()
        await click('标记与相机')
        assert.equal(await id('restore-survey').count(),0)
        assert.equal(await id('trial-markers').count(),0)
        assert.ok(await page.getByLabel('标记黑框边长').isDisabled())
        for(const [i,[x,y]] of printedCodes.entries()){
          const right=page.getByLabel((i+1)+' 号向右',{exact:true})
          assert.ok(await right.isDisabled())
          assert.equal(await right.inputValue(),String(x))
          assert.equal(await page.getByLabel((i+1)+' 号向下',{exact:true}).inputValue(),String(y))
        }
        await page.getByLabel('fx',{exact:true}).fill('296')
        await click('完整草稿')
        const raw=page.getByLabel('完整标定 JSON')
        const draft=JSON.parse(await raw.inputValue())
        assert.equal(draft.table.unfold,undefined)
        assert.deepEqual(draft.table.obstacles,[])
        draft.table.destinations[1].xy[0]+=1
        await raw.fill(JSON.stringify(draft))
        await click('应用到草稿')
        await page.getByText(/须与图纸一致/).waitFor()
        await raw.fill(JSON.stringify(r1))
        await click('应用到草稿')
        await id('r1-dimensions').waitFor()
        await id('layout-corner').click()
        await id('board-width').waitFor()
        assert.equal(await id('layout-corner').getAttribute('aria-pressed'), 'true')
        assert.equal(await id('board-width').inputValue(), '800')
        assert.equal(await id('board-depth').inputValue(), '600')
        await id('drop-marker').waitFor()
        await click('标记与相机')
        assert.equal(await page.getByLabel('标记黑框边长').inputValue(),'46')
        assert.equal(await page.getByLabel('fx',{exact:true}).inputValue(),'272.18')
        assert.equal(await page.getByLabel('fy',{exact:true}).inputValue(),'272.18')
        assert.equal(await page.getByLabel('k1',{exact:true}).inputValue(),'0.010001')
        assert.ok(await id('trial-markers').isChecked())
        for(const [i,[x,y]] of paper.entries()){
          assert.equal(await page.getByLabel((i+1)+' 号向右',{exact:true}).inputValue(),String(x))
          assert.equal(await page.getByLabel((i+1)+' 号向下',{exact:true}).inputValue(),String(y))
        }
        await page.getByLabel('fx',{exact:true}).fill('355')
        await id('trial-markers').uncheck()
        await click('底板与区域')
        await id('drop-right').fill('155')
        await id('mode-tray').click()
        await id('gray-patch').waitFor()
        await id('mode-fixed').click()
        await id('drop-marker').waitFor()
        await click('标记与相机')
        assert.equal(await page.getByLabel('fx',{exact:true}).inputValue(),'355')
        assert.ok(!await id('trial-markers').isChecked())
        await id('restore-survey').click()
        await page.getByText(/已载入实测九码/).waitFor()
        assert.equal(await page.getByLabel('fx',{exact:true}).inputValue(),'272.18')
        assert.ok(await id('trial-markers').isChecked())
        await click('底板与区域')
        assert.equal(await id('drop-right').inputValue(),'155')
        await id('layout-rect').click()
        await id('board-width').waitFor({state:'hidden'})
        assert.equal(await id('allow-unfold').count(),0)
        await id('layout-corner').click()
        await id('board-width').waitFor()
        await id('layout-r1').click()
        await id('r1-dimensions').waitFor()
        await id('reset-table').click()
        await id('layout-corner').click()
        await id('drop-right').waitFor()
        assert.equal(await id('drop-right').inputValue(),'155')
        await id('reset-table').click()
        await page.getByText(/机械臂 X .*13.6/).waitFor()
        assert.equal(await id('drop-right').inputValue(),'153.3')
        await id('mode-tray').click()
        await id('gray-patch').waitFor()
      } else {
        await id('sort-snapshot').waitFor()
        await btn('载入玉石草稿').waitFor()
      }
      await id('nav-control').click()
      await expectScene()
      assert.equal(writes.length, 0)
      assert.equal(state.config, null)
    }
    await page.reload()
    ;[image,wrist] = await page.evaluate(() => {
      const canvas = document.createElement('canvas')
      canvas.width=640
      canvas.height=480
      const c=canvas.getContext('2d')
      function circle(x,y,r,color) {
        c.fillStyle = color
        c.beginPath()
        c.arc(x,y,r,0,2*Math.PI)
        c.fill()
      }
      c.fillStyle='#494e59'
      c.fillRect(0,0,640,480)
      c.fillStyle='#c5c5c5'
      c.fillRect(15,30,265,412)
      circle(154,221,17,'#137542')
      circle(90,95,17,'#bb1919')
      circle(228,356,17,'#ffffff')
      circle(480,200,60,'#137542')
      circle(480,200,52,'#30a16a')
      circle(410,88,44,'#134a95')
      circle(410,88,38,'#3276d8')
      circle(522,354,55,'#ab7615')
      circle(522,354,48,'#ecc64c')
      const front=canvas.toDataURL('image/jpeg')
      c.fillRect(0,0,640,480)
      c.fillStyle='#c5c5c5'
      c.fillRect(0,0,640,480)
      circle(322,238,62,'#137542')
      c.fillStyle='#141821'
      c.fillRect(0,196,226,88)
      c.fillRect(418,196,222,88)
      return [front,canvas.toDataURL('image/jpeg')]
    })
    await id('nav-sorting').click()
    await id('sort-setup').click()
    assert.equal(writes.length,0)
    assert.equal(await btn('校验并暂存').isDisabled(),true)
    await click('载入玉石草稿')
    await page.getByText(/已载入玉石平面草稿.*5.25 mm/).waitFor()
    assert.equal(await page.getByLabel('玉石平面第1点U').inputValue(),'348.16')
    assert.equal(await page.getByLabel('玉石平面第5点Y').inputValue(),'-65')
    await click('校验并暂存')
    await page.getByText(/已保存玉石平面草稿/).waitFor()
    assert.equal(writes.length,1)
    assert.deepEqual(writes[0].body, {points:pickDraft.points})
    assert.equal(state.config,null)
    await shot('pick-draft')
    await click('下一步')
    await click('载入盘子草稿')
    await page.getByText(/还没有这个平面的草稿/).waitFor()
    assert.equal(await page.getByLabel('盘子平面第1点U').inputValue(),'')
    await click('上一步')
    assert.equal(await page.getByLabel('玉石平面第5点Y').inputValue(),'-65')
    await id('sort-snapshot').click()
    await id('sort-mark').click({position:{x:20,y:20}})
    assert.ok(Number(await page.getByLabel('玉石平面第1点U').inputValue()) > 0)
    await page.locator('#sorting-tools input[type=file]').setInputFiles({
      name:'test.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(config)),
    })
    await page.getByText(/已导入草稿/).waitFor()
    await shot('sort-setup')
    await click('下一步')
    await click('下一步')
    await id('sort-snapshot').click()
    await page.getByText('用两个标记点计算矩阵').click()
    for (const [key, values] of [['A',[420,240,10,0]], ['B',[520,240,20,0]]]) {
      for (const [idx,name] of ['U','V','X','Y'].entries()) await page.getByLabel('标记点'+key+name).fill(String(values[idx]))
    }
    await click('计算并填入')
    await page.getByText(/不能与钳口中心共线/).waitFor()
    for (const [idx,name] of ['U','V','X','Y'].entries()) await page.getByLabel('标记点B'+name).fill(String([320,340,0,15][idx]))
    await click('计算并填入')
    await page.getByText(/已填入纠偏矩阵/).waitFor()
    await click('下一步')
    await click('保存标定')
    await id('cancel-action').click()
    assert.deepEqual(writes.map(w=>w.action),['draft/pick','snapshot','snapshot'])
    await click('保存标定')
    await id('confirm-action').click()
    await id('sort-scan').waitFor()
    assert.deepEqual(writes.at(-1).body,{config,confirmed:true})
    await click('红色')
    await id('sort-scan').click()
    await page.getByText('未找到同色盘子').waitFor()
    assert.equal(await id('sort-plan').isDisabled(),true)
    await click('绿色')
    await id('sort-scan').click()
    await page.locator('svg[aria-label="全局识别框"] g.chosen').first().waitFor()
    assert.equal(await page.locator('svg[aria-label="全局识别框"] g.chosen').count(),2)
    telemetry.telemetry_stale = true
    await page.locator('[data-testid=sort-plan]:disabled').waitFor()
    telemetry.telemetry_stale = false
    holdPlan = true
    await id('sort-plan').click()
    await id('sort-stop').click()
    holdPlan = false
    await id('sort-scan').click()
    await id('sort-plan').click()
    await id('sort-start').waitFor()
    assert.deepEqual(writes.at(-1).body,{scan_id:'a'.repeat(32)})
    if (await page.locator('button.notice').count()) await page.locator('button.notice').click()
    assert.equal(await page.locator('svg[aria-label="全局识别框"] g').count(), 6)
    if (out) await page.locator('button.notice').waitFor({state:'hidden'})
    await shot('sort-ready')
    await id('sort-start').click()
    await id('confirm-action').waitFor()
    assert.equal(await page.getByText(/沿来路方向水平移开/).count(),0)
    assert.equal(await page.getByText(unfoldWarning).count(),0)
    await id('cancel-action').click()
    assert.equal(writes.filter(w=>w.action==='start').length,0)
    await id('sort-start').click()
    await id('confirm-action').waitFor()
    telemetry.firmware.session++
    await id('confirm-action').waitFor({state:'hidden'})
    assert.equal(writes.filter(w=>w.action==='start').length,0)
    await id('sort-scan').click()
    await id('sort-plan').click()
    await id('sort-start').click()
    await id('confirm-action').click()
    await page.getByText('2.3 / -1.4').waitFor()
    const start = writes.at(-1)
    assert.deepEqual(start.body,{plan_id:'b'.repeat(32),confirmed:true,control_version:state.control_version-1})
    assert.equal(start.headers['x-nexarm-session'],'43')
    assert.equal(start.headers['x-nexarm-page'].length,32)
    assert.equal(await id('sort-scan').count(),0)
    assert.equal(await id('estop').isEnabled(),true)
    await page.setViewportSize({width:1920,height:1080})
    await shot('sort-running')
    await id('nav-control').click()
    await id('sort-stop').click()
    assert.equal(writes.at(-1).action,'stop')
    assert.equal(writes.filter(w=>w.action==='start').length,1)
    // Open-table tools keep simulated data separate from live scans and approvals.
    const before = writes.length
    await id('nav-sorting').click()
    await id('table-setup').click()
    await id('table-calibration').waitFor()
    // The two drafts are independent. Edits do not save, claim an arm or move it.
    const preCorner=writes.length
    await id('layout-corner').click()
    await id('board-width').waitFor()
    assert.equal(await id('gray-patch').count(),1)
    const shape=()=>id('table-outline').first().evaluate(e=>Array.from(e.points,p=>[p.x,p.y].map(v=>+v.toFixed(2))))
    assert.deepEqual(await shape(),[[168,0],[800,0],[800,600],[0,600],[0,120],[168,120]])
    assert.equal(await id('base-left').inputValue(),'84')
    assert.equal(await id('base-top').inputValue(),'60')
    assert.deepEqual(await id('mount-plate').first().evaluate(e=>[
      ...['x','y','width','height'].map(attr=>Number(e.getAttribute(attr))),
      e.parentNode.getAttribute('transform'),
    ]),[-84,-60,168,120,'translate(84 60)'])
    assert.equal(await page.getByLabel('玉石左边',{exact:true}).inputValue(),'288.3')
    await page.setViewportSize({width:1366,height:768})
    assert.ok(await id('color-sort').evaluate(e=>e.scrollWidth<=e.clientWidth+1))
    await id('notch-depth').scrollIntoViewIfNeeded()
    await shot('corner-board')
    await id('notch-width').fill('167.9')
    await id('table-geometry-error').waitFor()
    assert.ok(await id('table-check').isDisabled())
    await id('notch-width').fill('168')
    await id('notch-depth').fill('119.9')
    assert.ok(await id('table-check').isDisabled())
    await id('notch-depth').fill('120')
    await id('surface-z').fill('-4.1')
    assert.ok(await id('table-check').isDisabled())
    await id('surface-z').fill('-1')
    assert.ok(await id('table-check').isEnabled())
    await id('surface-z').fill('20')
    assert.ok(await id('table-check').isDisabled())
    await id('surface-z').fill('0')
    const leftEdge=page.getByLabel('玉石左边',{exact:true})
    await leftEdge.fill('100')
    await page.getByLabel('玉石上边',{exact:true}).fill('115')
    assert.ok(await id('table-check').isDisabled())
    await leftEdge.fill('288.3')
    await page.getByLabel('玉石上边',{exact:true}).fill('144.3')
    await click('标记与相机')
    const mark=page.getByLabel('1 号向右',{exact:true})
    assert.equal(await mark.inputValue(),'215')
    await mark.fill('165')
    assert.ok(await id('table-check').isDisabled())
    await mark.fill('215')
    await click('底板与区域')
    await id('board-width').fill('')
    assert.ok(await id('table-check').isDisabled())
    for(const [key,mm] of Object.entries({'notch-width':178,'notch-depth':130,'board-width':820,'board-depth':610,
      'base-left':89,'base-top':65,'surface-z':4}))await id(key).fill(String(mm))
    await id('table-geometry-error').waitFor({state:'detached'})
    assert.equal(await page.getByLabel('玉石左边',{exact:true}).inputValue(),'288.3')
    assert.deepEqual(await shape(),[[178,0],[820,0],[820,610],[0,610],[0,130],[178,130]])
    await id('layout-rect').click()
    await id('board-width').waitFor({state:'hidden'})
    assert.equal((await shape()).length,4)
    await id('layout-corner').click()
    await id('board-width').waitFor()
    assert.equal(await id('board-width').inputValue(),'820')
    assert.equal(writes.length,preCorner)
    await id('table-check').click()
    await page.getByText('1.30 mm').first().waitFor()
    const draft=writes.at(-1).body.config.table
    assert.deepEqual(draft.board_bounds,[-144.7,-545,675.3,65])
    assert.deepEqual(draft.pick_bounds,[143.6,-169.3,213.6,-79.3])
    assert.deepEqual(draft.marker_xy[0],[70.3,19])
    assert.deepEqual(draft.corner,{width_mm:178,depth_mm:130,surface_z_mm:4})
    assert.deepEqual(draft.profiles.front_pick.gray_board_mm,[489,282,72,72])
    assert.equal(await id('gray-projection').count(),0)
    await click('查看原图')
    assert.equal(await id('gray-projection').getAttribute('points'),'493,278 520,277 522,303 492,305')
    await click('照明校色')
    assert.ok(await id('gray-mode').isChecked())
    const grayX=page.getByLabel('灰块向右')
    await grayX.fill('810')
    assert.ok(await id('table-check').isDisabled())
    await grayX.fill('490')
    await click('复制灰块位置和尺寸到全景放盘')
    await grayX.fill('492')
    await page.getByLabel('照明工位').selectOption('front_place')
    assert.equal(await grayX.inputValue(),'490')
    await id('table-check').click()
    await id('gray-projection').waitFor()
    assert.equal(writes.at(-1).body.context,'front_place')
    assert.deepEqual(writes.at(-1).body.config.table.profiles.front_place.gray_board_mm,[490,282,72,72])
    await shot('gray-card')
    await id('gray-mode').uncheck()
    assert.equal(await id('gray-projection').count(),0)
    await id('gray-mode').check()
    assert.equal(await grayX.inputValue(),'490')
    await page.getByLabel('照明工位').selectOption('wrist_pick')
    assert.equal(await id('gray-mode').count(),0)
    await click('底板与区域')
    await id('layout-rect').click()
    await id('board-width').waitFor({state:'hidden'})
    const widths=[1366,1920,2560]
    for(const width of widths) {
      await page.setViewportSize({width,height:width===1366?768:width*9/16})
      await page.locator('svg[aria-label="开放式桌面俯视图"]').waitFor()
      assert.ok(await id('color-sort').evaluate(e=>e.scrollWidth<=e.clientWidth+1))
      if (width===1366) await shot('open-setup')
    }
    await page.setViewportSize({width:1366,height:768})
    assert.equal(await id('table-save').count(),0)
    await id('table-check').click()
    await page.getByText('1.30 mm').first().waitFor()
    await click('查看原图')
    await click('标记与相机')
    await click('照明校色')
    await page.getByLabel('照明工位').selectOption('front_pick')
    assert.ok(!(await id('gray-mode').isChecked()))
    await id('gray-mode').check()
    assert.equal(await grayX.inputValue(),'132')
    await id('gray-mode').uncheck()
    for (const context of contexts) {
      await page.getByLabel('照明工位').selectOption(context)
      if(context==='wrist_place') {
        await click('蓝色')
        await page.getByLabel('蓝色左 U').fill('45')
      }
      await id('table-check').click()
      await page.getByText('光照正常').waitFor()
      assert.equal(writes.at(-1).body.context,context)
    }
    assert.equal(writes.at(-1).body.config.table.profiles.wrist_place.color_samples.blue[0],45)
    await shot('open-light')
    await click('抓取参数')
    await click('带载放置')
    await page.getByRole('button',{name:/松爪高度/}).click()
    await click('完整草稿')
    const text=page.getByLabel('完整标定 JSON')
    await text.fill('{}')
    await click('应用到草稿')
    await page.getByText(/缺少开放桌面/).waitFor()
    await text.fill(JSON.stringify(open))
    await click('应用到草稿')
    await id('table-reach').click()
    mapDone=false
    await id('reach-build').click()
    await id('reach-stop').click()
    await page.getByText('已取消试算').waitFor()
    mapDone=true
    await id('reach-build').click()
    await id('table-combination').waitFor()
    await page.getByRole('button',{name:/落盘点 205/}).click()
    await id('table-combination').getByText('盘沿干涉').waitFor()
    const download = page.waitForEvent('download')
    await click('导出组合与参数')
    assert.equal((await download).suggestedFilename(),'nexarm-table-draft-reach.json')
    await shot('open-map')
    await id('table-sim').click()
    assert.equal(await id('sort-scan').count(),0)
    assert.equal(await id('sort-start').count(),0)
    assert.equal(await id('sort-auto').count(),0)
    assert.equal(await page.getByLabel('合成场景').locator('option[value="miss_once"]').count(),0)
    assert.equal(await page.getByLabel('合成场景').locator('option[value="angle"]').count(),0)
    assert.equal(await id('table-stress').count(),0)
    for (const value of ['normal','random','shift','dark','occluded','slip','loaded','sticky','outside','rim','covered']) {
      await page.getByLabel('合成场景').selectOption(value)
      await id('sim-run').click()
      await id('sim-outcome').waitFor()
      assert.equal(writes.at(-1).body.scenario,value)
      if (['normal','shift','random','loaded'].includes(value)) {
        await id('release-check').getByText('已移出盘面').waitFor()
        await checkRelease(2)
        assert.equal(await id('release-manual').count(),0)
        if(value==='random') await page.getByText('随机种子 42').waitFor()
        await page.getByText('带载第 1 次').waitFor()
        await click('分割')
        await click('原图')
        await click('识别')
        if(value==='normal') await shot('open-sim')
      } else await page.getByText('模拟拒绝 · '+value).first().waitFor()
      if(['sticky','outside','rim','covered'].includes(value)){
        await id('release-manual').waitFor()
        await id('sim-expected').waitFor()
        await checkRelease(0)
        await page.getByText('停止步骤 · 复核落点').waitFor()
        assert.equal(await page.locator('svg[aria-label="夹爪复核快照"] .reticle').count(),0)
        if(value==='sticky') await shot('sim-sticky')
      }
    }
    for (const {action,body} of writes.slice(before)) {
      if(action==='simulate'||action.endsWith('/cancel'))continue
      assert.ok(['board/check','lighting/check','reachability/build'].includes(action))
      assert.equal(body.simulate,true)
      assert.equal(body.config.table.surveyed,false)
    }
    await id('table-setup').click()
    await click('实拍核对')
    assert.ok(await id('table-save').isDisabled())
    await page.getByLabel(/已实测底板/).check()
    await id('table-save').click()
    await id('confirm-action').click()
    await id('sort-scan').waitFor()
    assert.equal(writes.at(-1).action,'calibrate')
    assert.equal(writes.at(-1).body.config.table.surveyed,true)
    await id('table-reach').click()
    await page.getByLabel('参数来源').selectOption({index:1})
    await id('reach-build').click()
    await id('table-combination').waitFor()
    assert.equal(writes.at(-1).body.simulate,false)
    assert.equal(writes.at(-1).body.config.table.surveyed,true)
    // Exercise the saved L-shape via the same mock gateway, including the 3D overlay.
    await id('table-setup').click()
    await id('layout-corner').click()
    await id('board-width').fill('820')
    await id('notch-depth').fill('125')
    await id('surface-z').fill('4')
    await click('实拍核对')
    await page.getByLabel(/已实测底板/).check()
    await id('table-save').click()
    await id('confirm-action').click()
    await id('sort-scan').waitFor()
    assert.equal(writes.at(-1).action,'calibrate')
    assert.equal(writes.at(-1).body.config.table.corner.depth_mm,125)
    await id('table-setup').click()
    await id('board-width').waitFor()
    assert.equal(await id('board-width').inputValue(),'820')
    assert.equal(await id('notch-depth').inputValue(),'125')
    assert.equal(await id('surface-z').inputValue(),'4')
    assert.equal(await page.getByRole('button',{name:'模拟样本'}).count(),1)
    await id('table-back').click()
    await id('sort-scan').click()
    await id('sort-plan').click()
    await id('sort-start').waitFor()
    await id('sort-start').click()
    await page.getByText(/沿来路方向水平移开/).waitFor()
    await id('cancel-action').click()
    await id('sort-start').waitFor({state:'hidden'})
    await page.getByText(/方案已过期/).waitFor()
    // Existing surveyed board, fixed transfer and tray modes each retain their own measurements.
    const beforeFixed=writes.length
    await id('fixed-setup').click()
    await id('drop-right').waitFor()
    assert.equal(await id('drop-right').inputValue(),'153.3')
    assert.equal(await id('drop-down').inputValue(),'239.3')
    assert.equal(await id('gray-patch').count(),0)
    await id('drop-right').fill('900')
    await id('table-geometry-error').waitFor()
    assert.ok(await id('table-check').isDisabled())
    const point=await id('drop-area').evaluate(e=>{
      const p=new DOMPoint(154.3,231.3).matrixTransform(e.ownerSVGElement.getScreenCTM())
      return {x:p.x,y:p.y}
    })
    await page.mouse.click(point.x,point.y)
    assert.ok(Math.abs(Number(await id('drop-right').inputValue())-154.3)<3)
    assert.ok(Math.abs(Number(await id('drop-down').inputValue())-231.3)<3)
    await id('drop-right').fill('155.7')
    await id('drop-down').fill('235')
    await id('mode-tray').click()
    await id('gray-patch').waitFor()
    assert.equal(await id('drop-marker').count(),0)
    await id('mode-fixed').click()
    await id('drop-marker').waitFor()
    assert.equal(await id('drop-right').inputValue(),'155.7')
    await shot('fixed-board')
    await click('照明校色')
    assert.equal(await id('gray-mode').count(),0)
    await click('抓取参数')
    assert.ok(await page.getByLabel('J6 夹取').isDisabled())
    assert.equal(await page.getByLabel('抓取 Z').inputValue(),'9')
    assert.equal(await page.getByLabel('松爪 Z').inputValue(),'19')
    await id('table-sim').click()
    await id('sim-run').click()
    await id('sim-outcome').waitFor()
    await id('observed-b').waitFor()
    assert.deepEqual(writes.slice(beforeFixed).map(w=>w.action),['simulate'])
    const fixed=writes.at(-1).body.config
    assert.deepEqual(fixed.table.fixed_drop,{xy:[16,-175]})
    assert.equal(fixed.table.surveyed,false)
    assert.equal(fixed.table.marker_size_mm,48)
    assert.deepEqual([fixed.table.stone_height_mm,fixed.table.stone_radius_mm],[20,23])
    assert.deepEqual([fixed.open_tick,fixed.close_tick],[1195,2833])
    assert.deepEqual(fixed.table.profiles.front_place.gray_roi,[520,130,16,16])
    assert.deepEqual(fixed.table.profiles.wrist_pick.gray_roi,[516,140,16,16])
    for (const p of Object.values(fixed.table.profiles)) {
      assert.equal(p.target_gray,128)
      assert.equal(p.gray_board_mm,undefined)
    }
    await page.getByText('夹爪估算落点 X / Y').waitFor()
    await checkRelease(2)
    await page.getByLabel('合成场景').selectOption('sticky')
    await id('sim-run').click()
    await page.getByText('停止步骤 · 夹爪复核落点').waitFor()
    await checkRelease(0)
    await id('release-manual').waitFor()
    assert.equal(await page.getByText('夹爪估算落点 X / Y').count(),0)
    await page.getByLabel('合成场景').selectOption('occupied')
    await id('sim-run').click()
    await page.getByText('B 点有物体，未执行').first().waitFor()
    for (const scenario of ['miss_once','empty','blocked']) {
      await page.getByLabel('合成场景').selectOption(scenario)
      await id('sim-run').click()
      await id('sim-outcome').waitFor()
      assert.equal(writes.at(-1).body.scenario,scenario)
      assert.equal(await id('sort-auto').count(),0)
      assert.equal(await id('sort-recovery').count(),scenario==='blocked'?0:1)
      assert.equal(await id('sort-contact').count(),scenario==='miss_once'?1:0)
      assert.equal(await id('release-check').count(),scenario==='miss_once'?1:0)
    }
    await id('table-back').click()
    assert.ok(await id('sort-scan').isDisabled())
    assert.equal(await id('sort-start').count(),0)
    await id('fixed-setup').click()
    await click('实拍核对')
    await page.getByLabel(/已实测底板/).check()
    await id('table-save').click()
    await id('confirm-action').click()
    await id('saved-drop').waitFor()
    await shot('fixed-saved')
    await id('sort-scan').click()
    await id('observed-b').waitFor()
    await id('sort-plan').click()
    await id('sort-start').waitFor()
    await id('sort-start').click()
    await page.getByText(/放至 B 点.*155.7.*235/).waitFor()
    await id('cancel-action').click()
    await id('fixed-setup').click()
    await id('drop-down').fill('245')
    await id('table-back').click()
    assert.ok(await id('sort-scan').isDisabled())
    assert.ok(await id('sort-auto').isDisabled())
    assert.equal(await id('sort-start').count(),0)
    await id('restore-saved').click()
    assert.deepEqual(writes.slice(beforeFixed).map(w=>w.action),[...Array(6).fill('simulate'),'calibrate','scan','plan'])
    // Automatic entry needs a live session and an unchanged survey. No separate
    // scan, plan or motion requests should be sent by the client.
    const beforeAuto=writes.length
    state.calibration_id=''
    await id('auto-reason').filter({hasText:/无法核对已保存的标定/}).waitFor()
    assert.ok(await id('sort-auto').isDisabled())
    state.calibration_id='a'.repeat(32)
    await page.locator('[data-testid=sort-auto]:enabled').waitFor()
    telemetry.telemetry_stale=true
    await page.locator('[data-testid=sort-auto]:disabled').waitFor()
    telemetry.telemetry_stale=false
    await id('sort-auto').click()
    await page.getByText(/重新识别一块绿色玉石.*155.7.*235.*最多重抓一次/).waitFor()
    await page.getByText(unfoldWarning).waitFor()
    await id('cancel-action').click()
    await id('sort-auto').click()
    await id('confirm-action').waitFor()
    telemetry.firmware.session++
    await id('confirm-action').waitFor({state:'hidden'})
    await id('sort-auto').click()
    await id('confirm-action').waitFor()
    state.calibration_id='b'.repeat(32)
    state.config.table.fixed_drop.xy[0]++
    await id('saved-drop').filter({hasText:/156.7/}).waitFor()
    await id('confirm-action').click()
    await page.getByText(/标定、目标或控制状态已变化/).waitFor()
    state.calibration_id='c'.repeat(32)
    state.config.table.fixed_drop.xy[0]--
    await id('saved-drop').filter({hasText:/155.7/}).waitFor()
    assert.equal(writes.length,beforeAuto)
    await id('sort-auto').click()
    await id('confirm-action').click()
    await id('sort-progress').filter({hasText:/一键抓放.*正在规划/}).waitFor()
    assert.equal(await id('estop').isEnabled(),true)
    assert.equal(await id('sort-auto').count(),0)
    assert.equal(await id('sort-start').count(),0)
    await id('sort-stop').click()
    await id('sort-auto').click()
    await id('confirm-action').click()
    await id('sort-progress').filter({hasText:/一键抓放.*正在规划/}).waitFor()
    assert.deepEqual(writes.slice(beforeAuto).map(w=>w.action),['auto','stop','auto'])
    assert.deepEqual(writes.at(-1).body,{color:'green',calibration_id:'c'.repeat(32),confirmed:true,allow_folded_open:true,control_version:state.control_version-1})
    assert.equal(writes.at(-1).headers['x-nexarm-session'],String(telemetry.firmware.session))
    assert.equal(writes.at(-1).headers['x-nexarm-page'].length,32)
    Object.assign(telemetry,{state:'JOG_CONTROL',motion_label:'按颜色分拣'})
    const opening='展开 · 张开夹爪'
    Object.assign(state,{phase:'running',step:opening,steps:[opening,...unfoldSteps,...fixedSteps]})
    await id('sort-progress').filter({hasText:opening}).waitFor()
    assert.deepEqual((await page.locator('[aria-label="分拣步骤"] > span').allInnerTexts()).slice(0,6),
      [opening,...unfoldSteps].map((step,i)=>(i+1)+' '+step))
    Object.assign(state,{phase:'running',step:'空夹撤离',message:'空夹撤离',recovery_message:'正在预检撤离路径。'})
    await id('sort-recovery').filter({hasText:/重抓 0 \/ 1 次.*正在预检撤离路径/}).waitFor()
    Object.assign(state,{phase:'running',scene:fixedScene(state.config.table),image,wrist_image:wrist,contact,...retry,
      step:'提起核验',message:'全行程合爪后提起核验',corrections:[[1.25,-2.3]]})
    await id('sort-contact').waitFor()
    assert.match(await id('sort-progress').innerText(),/一键抓放.*提起核验/)
    assert.match(await id('sort-recovery').innerText(),/重抓 1 \/ 1 次.*首次空抓/)
    assert.match(await id('sort-contact').innerText(), /全行程合爪/)
    await page.getByText('全闭目标',{exact:true}).locator('..').filter({hasText:'2833'}).waitFor()
    await page.getByText('合爪后实测',{exact:true}).locator('..').filter({hasText:'1781'}).waitFor()
    await page.getByText('1.3 / -2.3',{exact:true}).waitFor()
    await shot('sort-auto')
    await id('nav-control').click()
    await id('sort-stop').click()
    await id('nav-sorting').click()
    await id('sort-interrupted').waitFor()
    assert.deepEqual(writes.slice(beforeAuto).map(w=>w.action),['auto','stop','auto','stop'])
    await id('sort-auto').click()
    await id('confirm-action').click()
    await id('sort-progress').filter({hasText:/一键抓放.*正在规划/}).waitFor()
    assert.equal(await id('sort-contact').count(),0)
    assert.equal(await id('sort-recovery').count(),0)
    Object.assign(state,{phase:'completed',step:'复核落点',message:'已确认玉石落在 B 点范围内。',
      scene:fixedScene(state.config.table),image,wrist_image:wrist,contact,
      verification:{source:'wrist',jaw_open:true,cleared:true,tray_frames:2,landed_xy:[15,-174]}})
    await id('release-check').filter({hasText:'夹爪摄像头复核'}).waitFor()
    await id('release-check').getByText('已移出落点').waitFor()
    await checkRelease(2)
    await page.getByText('15.0 / -174.0 mm',{exact:true}).waitFor()
    assert.equal(await id('sort-interrupted').count(),0)
    assert.equal(await id('sort-stop').count(),0)
    assert.deepEqual(writes.slice(beforeAuto).map(w=>w.action),['auto','stop','auto','stop','auto'])
    await id('fixed-setup').click()
    assert.equal(await id('drop-down').inputValue(),'235')
    await id('mode-tray').click()
    await id('gray-patch').waitFor()
    assert.equal(await id('board-width').inputValue(),'820')
    assert.equal(await id('surface-z').inputValue(),'4')
    await id('nav-control').click()
    await id('table-overlay').waitFor()
    assert.match(await id('table-overlay').getAttribute('title'),/左上角 L 形缺口/)
    await id('table-overlay').click()
    assert.equal(await page.locator('button[title="显示灯箱边界"]').count(),0)
    assert.equal(writes.filter(w=>w.action==='start').length,1)
    // Standalone upgrade from the former synthetic profile: preview only,
    // no restored ticket, no guessed clearance, and no automatic calibration.
    const beforeReview=writes.length
    Object.assign(health,{scene_type:'open_table',sort_table:null,scene_preview:measured.table})
    Object.assign(state,{config:measured,calibration_id:'',needs_review:true,phase:'idle',auto_run:false,
      image:'',scene:null,wrist_image:'',contact:null,verification:null,step:'',message:'请复核标定。'})
    await page.reload()
    await id('nav-sorting').click()
    await id('survey-review').waitFor()
    assert.ok(await id('sort-auto').isDisabled())
    assert.ok(await id('sort-scan').isDisabled())
    assert.equal(await id('saved-drop').count(),0)
    await id('fixed-setup').click()
    await id('draft-review').waitFor()
    assert.equal(await id('allow-unfold').count(),0)
    await id('mode-tray').click()
    await id('gray-patch').waitFor()
    assert.equal(await id('allow-unfold').count(),0)
    await id('mode-fixed').click()
    await id('drop-marker').waitFor()
    assert.equal(await id('allow-unfold').count(),0)
    await id('table-back').click()
    assert.equal(await id('restore-saved').count(),0)
    assert.equal(writes.length,beforeReview)
    await id('table-sim').click()
    await page.getByLabel('合成场景').selectOption('unfold')
    await id('sim-run').click()
    await id('sim-outcome').waitFor()
    await page.getByText(/展开 · 抬肘/).waitFor()
    await page.getByText(/展开 · 对正底座/).waitFor()
    assert.equal(await page.getByText(/展开 · 张开夹爪/).count(),0)
    assert.equal(writes.at(-1).body.scenario,'unfold')
    assert.equal(writes.at(-1).body.config.table.unfold,undefined)
    await id('table-setup').click()
    assert.equal(await id('allow-unfold').count(),0)
    await click('实拍核对')
    await id('table-check').click()
    await page.getByLabel(/已实测底板/).check()
    await id('table-save').click()
    await page.getByText(/请预留张爪、抬肘和抬肩的空间/).waitFor()
    await id('confirm-action').click()
    await id('saved-drop').waitFor()
    assert.equal(await id('survey-review').count(),0)
    assert.equal(writes.at(-1).body.config.table.unfold,undefined)
    await id('sort-auto').click()
    await page.getByText(unfoldWarning).waitFor()
    await id('cancel-action').click()
    await id('sort-scan').click()
    await id('sort-plan').click()
    await id('sort-start').click()
    await page.getByText(unfoldWarning).waitFor()
    assert.deepEqual(writes.slice(beforeReview).map(w=>w.action),['simulate','board/check','calibrate','scan','plan'])
    await id('confirm-action').click()
    await id('sort-stop').waitFor()
    assert.equal(writes.at(-1).action,'start')
    assert.deepEqual(writes.at(-1).body,{plan_id:'b'.repeat(32),confirmed:true,allow_folded_open:true,control_version:state.control_version-1})
    await id('sort-stop').click()
    await id('sort-stop').waitFor({state:'hidden'})
    // Match the rectified open-table survey. Never reuse the tray scene as a numbered board.
    image=await page.evaluate(marks=>{
      const board=document.createElement('canvas')
      board.width=640
      board.height=480
      const ctx=board.getContext('2d')
      ctx.scale(.8,.8)
      ctx.fillStyle='#2a3542'
      ctx.fillRect(0,0,800,600)
      ctx.fillStyle='#dee3e5'
      ctx.fillRect(168,0,632,600)
      ctx.fillRect(0,120,168,480)
      for(const [u,v] of marks){
        ctx.fillStyle='#fff'
        ctx.fillRect(u-29,v-29,58,58)
        ctx.fillStyle='#273442'
        ctx.fillRect(u-23,v-23,46,46)
      }
      for(const [x,y,tint] of [[293,166,'#16734d'],[350,192,'#ad312f'],[318,230,'#945537']]){
        ctx.beginPath()
        ctx.ellipse(x,y,18,21,.4,0,Math.PI*2)
        ctx.fillStyle=tint
        ctx.fill()
      }
      ctx.font='22px sans-serif'
      ctx.fillStyle='#5a6976'
      ctx.fillText('离线模拟',657,553)
      return board.toDataURL('image/png')
    },paper)
    const beforeGuide=writes.length
    await id('sort-guide-open').click()
    await id('guide-snapshots').click()
    await id('guide-checked').check()
    await shot('contest-workstation')
    await id('guide-next').click()
    const put=async (x,y)=>{
      const p=await id('number-area').evaluate((e,[x,y])=>{
        const p=new DOMPoint(x,y).matrixTransform(e.ownerSVGElement.getScreenCTM())
        return {x:p.x,y:p.y}
      },[x,y])
      await page.mouse.click(p.x,p.y)
    }
    await id('slot-1').click()
    await put(164,248)
    await id('slot-2').click()
    await put(164,244)
    assert.ok(await id('guide-next').isDisabled())
    await page.getByText(/至少相隔 90/).waitFor()
    await put(68,244)
    await id('slot-3').click()
    await put(158,343)
    await id('numbered-drop').nth(2).waitFor()
    const mapping=page.getByLabel('1 号玉石颜色')
    await mapping.selectOption('red')
    assert.equal(await page.getByLabel('2 号玉石颜色').inputValue(),'green')
    await mapping.selectOption('green')
    assert.equal(await page.getByLabel('3 号玉石颜色').inputValue(),'brown')
    await shot('contest-destinations')
    await id('guide-next').click()
    await id('camera-drop').nth(2).waitFor()
    await page.getByText(/保存仅更新工位，抓取前会重新检查画面/).waitFor()
    assert.ok(await id('camera-drop').evaluateAll(nodes=>nodes.every(node=>{
      const circle=node.querySelector('circle').getBoundingClientRect()
      const frame=node.ownerSVGElement.getBoundingClientRect()
      return circle.left>=frame.left&&circle.top>=frame.top&&circle.right<=frame.right&&circle.bottom<=frame.bottom
    })))
    assert.equal(writes.at(-1).body.simulate,false)
    await id('guide-confirm').check()
    await shot('contest-review')
    await id('guide-next').click()
    await id('cancel-action').click()
    assert.deepEqual(writes.slice(beforeGuide).map(w=>w.action),['snapshot','snapshot','board/check'])
    assert.equal(state.config.table.destinations,undefined)
    await id('guide-next').click()
    await id('confirm-action').click()
    await id('contest').waitFor()
    assert.equal(writes.at(-1).action,'calibrate')
    const tableCfg=writes.at(-1).body.config.table
    assert.deepEqual(tableCfg.fixed_drop.xy,tableCfg.destinations[0].xy)
    assert.deepEqual(tableCfg.marker_xy,measured.table.marker_xy)
    assert.deepEqual(tableCfg.camera,measured.table.camera)
    assert.deepEqual(writes.at(-1).body.config.wrist,measured.wrist)
    await page.reload()
    await id('nav-sorting').click()
    await id('contest').waitFor()
    await shot('contest-default')
    await checkSortPreview(false)
    state.review_reason='零位校准已变化，请重新保存标定。'
    await id('batch-reason').filter({hasText:/零位校准已变化/}).waitFor()
    assert.ok(await id('start-batch').isDisabled())
    assert.ok(await id('only-scan').isDisabled())
    assert.ok(await id('sort-guide-open').isEnabled())
    delete state.review_reason
    await id('batch-reason').filter({hasText:/零位校准已变化/}).waitFor({state:'hidden'})
    for(const color of ['green','red','brown']) {
      assert.ok(await id('check-'+color).isChecked())
      await id('check-'+color).uncheck()
    }
    assert.ok(await id('start-batch').isDisabled())
    assert.equal(await id('table-calibration').count(),0)
    assert.equal(await id('sort-plan').count(),0)
    assert.equal(await id('risk').count(),0)
    await id('check-green').check()
    await id('check-brown').check()
    const previous=writes.length
    await shot('contest-ready')
    await id('start-batch').click()
    await page.getByText(unfoldWarning).waitFor()
    await id('cancel-action').click()
    assert.equal(writes.length,previous)
    await id('start-batch').click()
    await id('confirm-action').click()
    await id('sort-stop').waitFor()
    assert.deepEqual(writes.at(-1).body,{colors:['green','brown'],confirmed:true,allow_folded_open:true,calibration_id:state.calibration_id,control_version:state.control_version-1})
    state.batch.items[0].state='completed'
    state.batch.items[1].state='deferred'
    state.batch.items[1].reason='待复查 · 3 号被占用'
    state.risk={first:'link3',second:'固定座',ticks,step:'转向落点',message:'正在尝试其他路径',distance_mm:null,
      first_xyz:[5,-50,10],second_xyz:[6,-50,0],objects:[{name:'玉石',xyz:[150,-130,12],height_mm:20,radius_mm:18}]}
    await id('risk').waitFor()
    await id('contest').getByText(/3 号被占用/).waitFor()
    await id('inspect-risk').click()
    await id('risk-preview').waitFor()
    await id('risk-preview').getByText(/正在加载 NexArm/).waitFor({state:'hidden'})
    assert.equal(await id('risk-preview').getByText(/数字孪生初始化失败/).count(),0)
    await page.evaluate(()=>new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done))))
    await shot('contest-risk')
    assert.equal(await id('estop').isEnabled(),true)
    assert.equal(writes.length,previous+1)
    await click('返回双摄')
    state.risk.resolved=true
    state.batch.items[1].state='running'
    state.batch.items[1].rechecks=1
    state.batch.items[1].reason=''
    await id('risk').waitFor({state:'hidden'})
    await id('contest').getByText(/复查 · 进行中/).waitFor()
    await id('sort-stop').click()
    await id('start-batch').waitFor()
    assert.deepEqual(writes.slice(previous).map(w=>w.action),['auto','stop'])
    Object.assign(state,{possible_load:true,load_id:'7'.repeat(32)})
    await id('possible-load').waitFor()
    await id('start-batch').click()
    await page.getByText('请先核对上轮中断').waitFor()
    assert.equal(await page.getByText(unfoldWarning).count(),0)
    await id('cancel-action').click()
    assert.equal(writes.length,previous+2)
    await id('start-batch').click()
    await btn('已处理，夹爪空置').click()
    await page.getByText(/请确认夹爪和所选落点空置、底板与底座未移动/).waitFor()
    await page.getByText(unfoldWarning).waitFor()
    await id('cancel-action').click()
    assert.equal(writes.length,previous+2)
    await id('start-batch').click()
    await btn('已处理，夹爪空置').click()
    await btn('确认并开始').click()
    await id('sort-stop').waitFor()
    assert.deepEqual(writes.at(-1).body,{colors:['green','brown'],confirmed:true,confirmed_empty:true,allow_folded_open:true,calibration_id:state.calibration_id,control_version:state.control_version-1,load_id:'7'.repeat(32)})
    await id('sort-stop').click()
    await id('start-batch').waitFor()
    assert.deepEqual(writes.slice(previous).map(w=>w.action),['auto','stop','auto','stop'])
    // Continuing a finished round is opt-in and bound to its original selection.
    assert.equal(await id('resume-batch').count(),0)
    Object.assign(state.batch,{can_resume:true,current:null})
    state.quality={
      front_pick:quality,
      segmentation:{model_id:'9'.repeat(32),stable_frames:3,instances:2,unknown:1,elapsed_ms:114.5},
      seg_light:{ok:false,reason:'偏色',zones:{
        pick:{ok:true,reason:'',gain_bgr:[1.01,1,0.99],coverage_pct:72,patches:7},
        drop_3:{ok:false,reason:'分区过曝',gain_bgr:[1,1,1]},
      }},
    }
    state.batch.items[0].state='completed'
    state.batch.items[1].state='skipped'
    state.phase='completed'
    await id('resume-batch').waitFor()
    await id('sort-seg-summary').filter({hasText:'1 个未确认轮廓'}).waitFor()
    await id('check-red').check()
    await id('resume-batch').click()
    await page.getByText(/确认玉石已人工分开、夹爪空置、从臂待命/).waitFor()
    await page.getByText(unfoldWarning).waitFor()
    await id('cancel-action').click()
    assert.equal(writes.length,previous+4)
    await id('resume-batch').click()
    await id('confirm-action').click()
    await id('sort-stop').waitFor()
    assert.deepEqual(writes.at(-1).body,{colors:['green','brown'],confirmed:true,confirmed_empty:true,allow_folded_open:true,resume_id:'roundA',calibration_id:state.calibration_id,control_version:state.control_version-1})
    await id('sort-stop').click()
    await id('start-batch').waitFor()
    // Manual unloading can be acknowledged without sending another motion.
    const interruptedAt = writes.length
    const loadId = '8'.repeat(32)
    Object.assign(state,{possible_load:true,load_id:loadId})
    await id('confirm-empty').click()
    await id('cancel-action').click()
    assert.equal(writes.length,interruptedAt)
    await id('confirm-empty').click()
    await btn('确认夹爪已空').click()
    await id('possible-load').waitFor({state:'hidden'})
    assert.deepEqual(writes.slice(interruptedAt).map(w=>w.action),['confirm-empty'])
    assert.deepEqual(writes.at(-1).body,{load_id:loadId,confirmed_empty:true})
    // Verify wrist alignment abort reason is shown verbatim and never masked by overhead scene.reason.
    await id('sort-advanced').click()
    await id('sort-jade').waitFor()
    await id('sort-segmentation').filter({hasText:'114.5 ms'}).waitFor()
    await id('sort-seg-light').getByText('3 号落点 · 未校正').click()
    await id('sort-seg-light').getByText('分区过曝').waitFor()
    Object.assign(state, {
      phase: 'error',
      step: '夹爪视觉纠偏',
      wrist_servo: {stage:'近距复核',state:'blocked',message:'无法确认夹持中心'},
      corrections:[[1.6,-0.5]],
      message: '夹爪画面中目标轮廓完整度 77.8%，要求至少 82%',
      scene: {
        ...fixedScene(measured.table),
        stone: null,
        items: [],
        reason: '玉石区 · 未找到指定颜色',
        occlusion_note: '全局视角受夹爪遮挡，已转夹爪复核',
      },
    })
    await page.getByText('夹爪视觉纠偏 · 夹爪画面中目标轮廓完整度 77.8%，要求至少 82%').first().waitFor()
    await id('global-occlusion').filter({hasText:'全局视角受夹爪遮挡，已转夹爪复核'}).waitFor()
    assert.equal(await page.getByText('玉石区 · 未找到指定颜色').count(), 0)
    const servo = id('sort-wrist-servo')
    await servo.filter({hasText:'纠偏受阻'}).waitFor()
    assert.match(await servo.innerText(),/无法确认夹持中心/)
    await page.getByText('1.6 / -0.5',{exact:true}).waitFor()
    Object.assign(state,{wrist_servo:null,corrections:[]})
    const beforeR1=writes.length
    const installed=structuredClone(r1)
    installed.table.surveyed=true
    installed.table.camera.fx=300
    installed.table.camera.wide_left=true
    surveys.set('r1-true',installed)
    const prior=structuredClone(state.config)
    await id('open-r2').click()
    await id('r2-dimensions').waitFor()
    assert.equal(writes.length,beforeR1)
    assert.deepEqual(state.config,prior)
    await id('layout-r1').click()
    await id('r1-dimensions').waitFor()
    assert.ok(!await id('table-contest-stones').isChecked())
    await id('table-contest-stones').check()
    assert.match(await id('table-contest-stones').locator('../..').innerText(),/1 号 · 浅绿/)
    assert.match(await id('table-contest-stones').locator('../..').innerText(),/3 号 · 乳白/)
    await id('table-contest-third').selectOption('taupe')
    assert.match(await id('table-contest-stones').locator('../..').innerText(),/3 号 · 灰棕/)
    await id('table-contest-stones').uncheck()
    assert.equal(await id('table-contest-third').count(),0)
    assert.match(await id('table-contest-stones').locator('../..').innerText(),/3 号 · 棕色/)
    await id('table-contest-stones').check()
    assert.match(await id('table-contest-stones').locator('../..').innerText(),/3 号 · 乳白/)
    await id('table-contest-stones').uncheck()
    await click('标记与相机')
    assert.equal(await page.getByLabel('fx',{exact:true}).inputValue(),'300')
    await id('table-sim').click()
    await click('棕色')
    await page.getByText(/棕色 → 3 号落点.*150 \/ 344 mm/).waitFor()
    assert.ok(await btn('蓝色').isDisabled())
    assert.equal(writes.length,beforeR1)
    assert.deepEqual(state.config,prior)
    // A saved R1 must still pass setup when drop 1's margin just touches
    // the pick region. Swapping colours never moves a printed target.
    Object.assign(health,{scene_type:'open_table',sort_table:installed.table,scene_preview:null})
    Object.assign(state,{scene_type:'open_table',config:installed,phase:'idle',scene:null,step:'',message:'',batch:null,risk:null})
    await page.reload()
    await id('nav-sorting').click()
    await id('sort-guide-open').click()
    await id('guide-snapshots').click()
    await id('guide-checked').check()
    await id('guide-next').click()
    assert.equal(await id('number-area').count(),0)
    assert.equal(await id('r1-slot-position').innerText(),'266 / 294 mm')
    await id('slot-2').click()
    assert.equal(await id('r1-slot-position').innerText(),'156 / 232 mm')
    await id('guide-contest-stones').check()
    assert.deepEqual(await page.getByLabel('1 号玉石颜色').locator('option').allTextContents(),['浅绿','玫紫','乳白'])
    await id('guide-contest-third').selectOption('taupe')
    assert.deepEqual(await page.getByLabel('1 号玉石颜色').locator('option').allTextContents(),['浅绿','玫紫','灰棕'])
    await id('guide-contest-third').selectOption({label:'乳白'})
    assert.equal(await page.getByLabel('3 号玉石颜色').locator('option:checked').innerText(),'乳白')
    await id('guide-contest-third').selectOption('taupe')
    await page.getByLabel('1 号玉石颜色').selectOption('red')
    assert.equal(await page.getByLabel('2 号玉石颜色').inputValue(),'green')
    await shot('r1-guide')
    await id('guide-next').click()
    await id('guide-confirm').waitFor()
    assert.deepEqual(writes.slice(beforeR1).map(w=>w.action),['snapshot','snapshot','board/check'])
    const checked=writes.at(-1).body.config.table
    assert.equal(checked.contest_stones,true)
    assert.equal(checked.contest_third,'taupe')
    assert.equal(checked.camera.wide_left,true)
    assert.equal(installed.table.contest_stones,undefined)
    assert.deepEqual(checked.destinations.map(d=>d.xy),r1.table.destinations.map(d=>d.xy))
    assert.deepEqual(checked.destinations.map(d=>d.color),['red','green','brown'])
    await id('guide-confirm').check()
    await id('guide-next').click()
    state.seg_model_id='opencv'
    await id('confirm-action').click()
    await id('contest').filter({hasText:'标准玉石 · OpenCV'}).waitFor()
    assert.equal(writes.at(-1).action,'calibrate')
    assert.equal(state.config.table.contest_stones,true)
    assert.equal(state.config.table.contest_third,'taupe')
    assert.equal(state.config.table.camera.wide_left,true)
    await checkSortPreview(true)
    const obstacle={...stone,color:'obstacle',unverified:true,box:[200,125,39,35],
      outline_uv:[[200,125],[239,130],[220,151],[210,160]]}
    Object.assign(state,{seg_model_id:'d'.repeat(32),image,
      quality:{segmentation:{model_id:'d'.repeat(32),stable_frames:3,instances:3,unknown:1,obstacles:1,elapsed_ms:104}},
      scene:{
      stone,items:[stone,obstacle,{...obstacle,color:'unknown',outline_uv:undefined,box:[300,140,30,40]}],
      lighting_artifacts:[{kind:'glare',box:[103,250,10,83]},{kind:'shadow',box:[133,270,15,15]}],
    }})
    await page.reload()
    await id('nav-sorting').click()
    await id('contest').filter({hasText:'玫紫'}).waitFor()
    await id('contest').filter({hasText:'标准玉石 · YOLO dddddd'}).waitFor()
    assert.equal(await id('contest').locator('.engine').getAttribute('title'),state.seg_model_id)
    await id('sort-seg-summary').filter({hasText:'1 个障碍物轮廓'}).waitFor()
    assert.equal(await id('sort-outline-obstacle').getAttribute('points'),obstacle.outline_uv.join(' '))
    await page.getByText('未确认物体',{exact:true}).waitFor()
    assert.equal(await id('sort-lighting-artifact').count(),2)
    assert.match(await id('sort-lighting-summary').innerText(),/反光 1 处 · 阴影 1 处/)
    await shot('r1-segmentation')
    // Live R1 servo updates use the existing status poll. They never request motion.
    assert.equal(await servo.count(),0)
    const beforeServo = writes.length
    Object.assign(state,{phase:'running',step:'夹爪视觉纠偏',wrist_image:wrist,
      wrist_servo:{stage:'预抓观察',state:'observing',message:'等待稳定画面'}})
    await servo.filter({hasText:'观察中'}).waitFor()
    assert.doesNotMatch(await servo.innerText(),/NaN|undefined|偏差/)
    state.wrist_servo={stage:'预抓观察',state:'retry',message:'画面模糊，等待对焦',attempt:2}
    await servo.filter({hasText:'重新观察'}).waitFor()
    assert.match(await servo.innerText(),/第 2 次/)
    state.wrist_servo={stage:'近距复核',state:'correcting',message:'移向夹持中心',
      z_mm:24.5,error_mm:3.1,delta_mm:[-2.5,0],attempt:1}
    await servo.filter({hasText:'纠偏中'}).waitFor()
    for(const metric of ['近距复核','高度 24.5 mm','偏差 3.1 mm','-2.5 / 0.0 mm'])
      assert.ok((await servo.innerText()).includes(metric))
    await shot('r1-wrist-servo')
    state.wrist_servo={stage:'合爪前复核',state:'aligned',message:'中心已对准',error_mm:0}
    await servo.filter({hasText:'已对准'}).waitFor()
    assert.match(await servo.innerText(),/偏差 0.0 mm/)
    assert.doesNotMatch(await servo.innerText(),/ΔX/)
    assert.equal(await id('estop').isEnabled(),true)
    Object.assign(state,{phase:'idle',step:'',wrist_servo:null,wrist_image:'',image:'',scene:null,quality:undefined,seg_model_id:'opencv'})
    await servo.waitFor({state:'detached'})
    assert.equal(writes.length,beforeServo)
    assert.match(await id('contest').innerText(),/灰棕/)
    assert.doesNotMatch(await id('contest').innerText(),/乳白/)
    assert.match(await id('only-scan').innerText(),/仅识别玫紫/)
    await id('sort-guide-open').click()
    await id('guide-snapshots').click()
    await id('guide-checked').check()
    await id('guide-next').click()
    assert.equal(await id('guide-contest-third').inputValue(),'taupe')
    await id('guide-contest-stones').uncheck()
    await id('guide-next').click()
    await id('guide-confirm').waitFor()
    const regular=writes.at(-1).body.config.table
    assert.ok(!('contest_stones' in regular)&&!('contest_third' in regular))
    assert.deepEqual(regular.destinations,checked.destinations)
    assert.equal(state.config.table.contest_third,'taupe')
    surveys.set('r1-true',installed)
    Object.assign(state,{config:installed})
    Object.assign(health,{sort_table:installed.table})
    // The angle demo uses virtual angles only. It neither changes the survey nor authorizes a servo.
    const beforeAngle=writes.length
    await page.reload()
    await id('nav-sorting').click()
    await id('sort-advanced').click()
    await id('table-sim').click()
    await page.getByLabel('合成场景').selectOption('angle')
    await id('sim-run').click()
    await id('grasp-plan').filter({hasText:'模拟选角'}).waitFor()
    assert.match(await id('grasp-plan').innerText(),/2220 ticks/)
    const picked=await id('grasp-plan').locator('..').innerText()
    for(const text of ['+15.1°','22.70 mm','6.80 mm','16.45 mm','夹取宽度超限','相机罩净距不足'])assert.ok(picked.includes(text),text)
    assert.equal(writes.at(-1).body.scenario,'angle')
    assert.ok(!('grasp_profiles' in writes.at(-1).body.config))
    await id('table-setup').click()
    await click('抓取参数')
    assert.equal(await id('grasp-profile').count(),0)
    await click('调整红十字')
    const aimU = page.getByLabel('横向 U',{exact:true})
    const aimV = page.getByLabel('纵向 V',{exact:true})
    assert.equal(await aimU.inputValue(),'319')
    assert.equal(await aimV.inputValue(),'395')
    await aimU.fill('306')
    await aimV.fill('398')
    await click('恢复默认')
    assert.equal(await aimU.count(),0)
    await click('调整红十字')
    assert.equal(await aimU.inputValue(),'319')
    assert.equal(await aimV.inputValue(),'395')
    await click('恢复默认')
    assert.ok(!await id('adaptive-pick').isChecked())
    await id('adaptive-pick').check()
    await id('adaptive-pick').uncheck()
    await id('grasp-add').click()
    await id('grasp-error').filter({hasText:'重复'}).waitFor()
    const row=id('grasp-profile').first()
    const verified=row.getByRole('checkbox')
    await row.getByLabel('J5 ticks').fill('2220')
    assert.ok(await verified.isDisabled())
    await click('实拍核对')
    await page.getByLabel(/已实测底板/).check()
    assert.ok(await id('table-save').isDisabled())
    await verified.check()
    await row.getByLabel('左 U px').fill('639')
    assert.ok(!await verified.isChecked() && await verified.isDisabled())
    await row.getByLabel('左 U px').fill('168')
    await verified.check()
    await page.getByLabel('参考 J1 °').fill('9')
    assert.ok(!await verified.isChecked())
    await verified.check()
    for(let i=0;i<3;i++)await id('grasp-add').click()
    assert.ok(await id('grasp-add').isDisabled())
    assert.equal(await id('grasp-profile').count(),4)
    for(let i=4;i>0;i--)await page.getByLabel('删除备用 J5 第 '+i+' 档').click()
    await click('完整草稿')
    const rawProfile=page.getByLabel('完整标定 JSON')
    const imported=JSON.parse(await rawProfile.inputValue())
    assert.ok(!('contact_center' in imported.wrist))
    imported.wrist.contact_center=[310,327]
    assert.ok(!('grasp_profiles' in imported))
    assert.ok(!('adaptive_pick' in imported))
    imported.grasp_profiles=[{roll_tick:2220,hold_box:[168,242,307,215],verified:true}]
    await rawProfile.fill(JSON.stringify(imported))
    await click('应用到草稿')
    await id('r1-dimensions').waitFor()
    await click('抓取参数')
    assert.ok(!await verified.isChecked())
    await id('adaptive-pick').check()
    await click('实拍核对')
    await verified.check()
    await page.getByLabel(/已实测底板/).check()
    await id('table-save').click()
    await id('confirm-action').click()
    await id('contest').waitFor()
    assert.deepEqual(writes.slice(beforeAngle).map(w=>w.action),['simulate','calibrate'])
    assert.deepEqual(writes.at(-1).body.config.grasp_profiles,imported.grasp_profiles)
    assert.deepEqual(writes.at(-1).body.config.wrist.contact_center,[310,327])
    assert.equal(writes.at(-1).body.config.adaptive_pick,true)
    Object.assign(state,{phase:'running',batch:null,grasp_plan:graspPlan,order_plan:{order:[3,1,2],reason:'优先释放近邻抓取空间'}})
    await id('sort-order').filter({hasText:'优先释放近邻抓取空间'}).waitFor()
    assert.match(await id('sort-order').innerText(),/建议顺序/)
    assert.match(await id('sort-order').innerText(),/3 → 1 → 2/)
    Object.assign(state,{phase:'completed'})
    await id('sort-order').filter({hasText:'上次排序'}).waitFor()
    assert.match(await id('sort-order').innerText(),/3 → 1 → 2/)
    assert.doesNotMatch(await id('sort-order').innerText(),/优先释放近邻抓取空间/)
    await id('grasp-plan').filter({hasText:'抓取选角'}).waitFor()
    const chosenPoint=await id('grasp-plan').locator('..').innerText()
    assert.match(chosenPoint,/1\.2 \/ -0\.9 mm/)
    assert.match(chosenPoint,/5 个/)
    await id('grasp-options').locator('summary').click()
    assert.match(await id('grasp-options').innerText(),/相机罩净距不足/)
    // An offline pressure test owns its own job. No camera, arm or calibration request.
    const beforeStress=writes.length
    const previousSurvey=structuredClone(state.config)
    await page.setViewportSize({width:1366,height:768})
    if(await id('sort-advanced').getAttribute('aria-expanded')==='false')await id('sort-advanced').click()
    await id('table-stress').click()
    await id('stress-workspace').waitFor()
    assert.deepEqual(await page.getByLabel('压力测试场景').locator('option').evaluateAll(items=>items.map(i=>i.value)),
      ['mixed','normal','shadow','shift','near','combined'])
    const roundInput=page.getByLabel('测试轮数')
    const seedInput=page.getByLabel('随机种子')
    await roundInput.fill('1001')
    assert.ok(await id('stress-start').isDisabled())
    await roundInput.fill('2')
    await seedInput.fill('-1')
    assert.ok(await id('stress-start').isDisabled())
    await seedInput.fill('0')
    await id('stress-start').click()
    await id('stress-progress').filter({hasText:'已完成 2 / 2'}).waitFor()
    assert.equal(writes.at(-1).body.mode,'screen')
    assert.match(await id('stress-stats').innerText(),/三石筛查通过率/)
    assert.doesNotMatch(await id('stress-workspace').innerText(),/首抓|重试|分拣成功率/)
    await id('stress-full').click()
    await seedInput.fill('77')
    await id('stress-start').click()
    await id('stress-progress').filter({hasText:'测试中 1 / 2'}).waitFor()
    assert.ok(await id('table-back').isDisabled())
    await id('stress-progress').filter({hasText:'已完成 2 / 2'}).waitFor()
    assert.match(await id('stress-groups').innerText(),/叠加/)
    await shot('r1-stress-groups')
    const scores=await id('stress-stats').innerText()
    for(const text of ['三石分拣成功率','50.0%','首抓成功率','75.0%','83.3%','重试次数','无可行方案','需人工处理','65 ms'])
      assert.ok(scores.includes(text),text)
    const exportReady=page.waitForEvent('download')
    await id('stress-download').click()
    const exported=await exportReady
    assert.equal(exported.suggestedFilename(),'nexarm-r1-full-mixed-77-2.json')
    const chunks=[]
    for await(const chunk of await exported.createReadStream())chunks.push(chunk)
    const report=JSON.parse(Buffer.concat(chunks).toString())
    assert.deepEqual(report.config,writes.at(-1).body.config)
    assert.equal(report.results[1].seed,78)
    await id('stress-failures').click()
    assert.match(await id('stress-sample').innerText(),/相邻玉石没有足够夹取空间/)
    assert.match(await id('stress-sample').innerText(),/-8 \/ 3 px/)
    assert.match(await id('stress-sample').innerText(),/38\.0%/)
    const plot=id('stress-layout')
    await plot.waitFor()
    assert.deepEqual(await plot.locator('rect').evaluate(r=>[r.x,r.y,r.width,r.height].map(v=>v.baseVal.value.toFixed(1))),
      ['130.3','70.0','110.0','115.0'])
    const ellipses=await plot.locator('ellipse').evaluateAll(items=>items.map(el=>{
      const m=el.getCTM()
      return {rx:el.rx.baseVal.value,ry:el.ry.baseVal.value,x:m.e,y:m.f,angle:Math.atan2(m.b,m.a)*180/Math.PI}
    }))
    assert.deepEqual(ellipses.map(e=>[e.rx,e.ry]),[[23,15],[23,17.5],[23,16]])
    assert.ok(ellipses[0].x<ellipses[1].x&&ellipses[0].y<ellipses[1].y)
    assert.deepEqual(ellipses.map(e=>Number(e.angle.toFixed(1))),[-12.3,-97,-40])
    await shot('r1-stress-failure')
    await id('stress-replay').click()
    await id('stress-replayed').filter({hasText:'复现未通过'}).waitFor()
    assert.deepEqual(writes.at(-1).body,{config:report.config,mode:'full',scenario:'combined',seed:78,rounds:1})
    await id('stress-return').click()
    assert.match(await id('stress-sample').innerText(),/种子 78/)
    holdStress=true
    await id('stress-start').click()
    await id('stress-progress').filter({hasText:'测试中 1 / 2'}).waitFor()
    await id('nav-control').click()
    await id('stress-stop').waitFor({state:'hidden'})
    await id('nav-sorting').click()
    await id('stress-stop').waitFor()
    // Reload into a fresh browser state. The gateway still owns the same batch.
    const beforeReload=writes.length
    stress.config.table.camera.fx=293
    await page.reload()
    await Promise.all([page.waitForResponse('**/api/color-sort/status'), id('nav-sorting').click()])
    await id('sort-advanced').click()
    await id('table-stress').click()
    await id('stress-resumed').waitFor()
    assert.equal(await id('stress-full').getAttribute('aria-pressed'),'true')
    assert.equal(await seedInput.inputValue(),'77')
    assert.equal(await roundInput.inputValue(),'2')
    assert.equal(writes.length,beforeReload)
    await id('stress-stop').click()
    await id('stress-progress').filter({hasText:'已停止 1 / 2'}).waitFor()
    assert.ok(await id('table-back').isEnabled())
    const restoredDownload=page.waitForEvent('download')
    await id('stress-download').click()
    const data=[]
    for await(const chunk of await (await restoredDownload).createReadStream())data.push(chunk)
    assert.equal(JSON.parse(Buffer.concat(data).toString()).config.table.camera.fx,293)
    // Discovery failure must not permanently lock the controls or trigger a new run.
    stressLookupError=true
    await id('table-sim').click()
    await id('table-stress').click()
    await id('stress-start').waitFor()
    await page.waitForFunction(()=>!document.querySelector('[data-testid=stress-start]')?.disabled)
    assert.equal(await id('stress-resumed').count(),0)
    assert.deepEqual(writes.slice(beforeStress).map(w=>w.action),['stress','stress','stress','stress','stress/'+stress.initial.id+'/stop'])
    assert.deepEqual(state.config,previousSurvey)
    // Capture controls do not borrow a camera, move the arm or change the saved R1 survey.
    await id('table-back').click()
    if(await id('sort-advanced').getAttribute('aria-expanded')==='true')await id('sort-advanced').click()
    const beforeCapture=writes.length
    await click('全屏模式')
    await btn('退出全屏').waitFor()
    await page.keyboard.press('Escape')
    await btn('全屏模式').waitFor()
    await id('capture-indicator').waitFor({state:'hidden'})
    await id('sort-auto-capture').click()
    await id('capture-status').filter({hasText:'已关闭'}).waitFor()
    assert.equal(writes.length,beforeCapture)
    const defaults=structuredClone(captureState.settings)
    await id('capture-enabled').click()
    await id('capture-status').filter({hasText:'已开启'}).waitFor()
    assert.deepEqual(writes.at(-1).body,{...defaults,enabled:true})
    await id('sort-auto-capture').click()
    await id('capture-indicator').filter({hasText:'已开'}).waitFor()
    await id('sort-auto-capture').click()
    await id('capture-enabled').click()
    await id('capture-status').filter({hasText:'已关闭'}).waitFor()
    assert.deepEqual(writes.at(-1).body,{...defaults,enabled:false})
    await id('capture-enabled').click()
    await id('capture-status').filter({hasText:'已开启'}).waitFor()
    assert.deepEqual(writes.at(-1).body,{...defaults,enabled:true})
    for(const field of ['round_start','before_pick','after_pick','wrist','failure','deduplicate','to_yolo']){
      const toggle=id('capture-'+field)
      await toggle.click()
      await page.locator('[data-testid="capture-'+field+'"][aria-checked=false]').waitFor()
      assert.equal(captureState.settings[field],false)
      await toggle.click()
      await page.locator('[data-testid="capture-'+field+'"][aria-checked=true]').waitFor()
    }
    await id('capture-session').fill('../场次')
    assert.ok(await id('capture-session-save').isDisabled())
    await id('capture-session').fill('验证场')
    await id('capture-session-save').click()
    await page.getByText('该场次不属于训练集').waitFor()
    await id('capture-session').fill('比赛 A-01')
    await id('capture-session-save').click()
    await page.getByText('当前 · 比赛 A-01').waitFor()
    assert.deepEqual(captureState.settings,{...defaults,enabled:true,session:'比赛 A-01'})
    const counts=await id('capture-counts').innerText()
    for(const text of ['38','17','13','26','已去重','异常留样','归档丢弃'])assert.ok(counts.includes(text),text)
    await shot('r1-auto-capture')
    Object.assign(captureState,{paused:true,last_error:'归档空间不足'})
    Object.assign(state,{phase:'running',auto_run:true,step:'下降抓取'})
    await id('sort-stop').waitFor()
    await id('capture-indicator').filter({hasText:'暂停'}).waitFor()
    await id('sort-auto-capture').click()
    await id('capture-status').filter({hasText:'归档暂停'}).waitFor()
    await page.getByText('归档空间不足').waitFor()
    for(const key of ['enabled','session','before_pick','to_yolo'])assert.ok(await id('capture-'+key).isDisabled())
    await id('capture-folder').click()
    await page.waitForFunction(()=>!document.querySelector('[data-testid=capture-folder]').disabled)
    assert.equal(writes.at(-1).action,'auto-capture/open')
    assert.deepEqual(writes.at(-1).body,{})
    Object.assign(captureState,{paused:false,last_error:''})
    Object.assign(state,{phase:'completed',auto_run:false,step:''})
    await id('sort-stop').waitFor({state:'hidden'})
    await id('capture-enabled').click()
    await id('capture-status').filter({hasText:'已关闭'}).waitFor()
    await id('capture-annotate').click()
    await id('jade-auto-meta').filter({hasText:'目标贴靠'}).waitFor()
    assert.equal(await id('jade-annotate').getAttribute('aria-pressed'),'true')
    assert.equal(await id('jade-origin').inputValue(),'pending')
    const thumbnails=page.locator('[data-testid^="jade-sample-"]')
    assert.equal(await thumbnails.count(),1)
    assert.match(await id('jade-sample-0').innerText(),/R1-5\.png/)
    await shot('r1-auto-yolo')
    await id('jade-origin').selectOption('auto')
    assert.equal(await thumbnails.count(),3)
    await id('jade-origin').selectOption('all')
    assert.equal(await thumbnails.count(),5)
    await id('jade-origin').selectOption('pending')
    await id('jade-empty').check()
    const oldReads=sampleReads
    captureSamples.unshift(capturedSample(6))
    await id('nav-sorting').click()
    await id('sort-auto-capture').click()
    await id('capture-annotate').click()
    await id('jade-sample-0').filter({hasText:'R1-6.png'}).waitFor()
    assert.ok(sampleReads>oldReads)
    await id('jade-sample-1').click()
    assert.ok(await id('jade-empty').isChecked())
    assert.ok(writes.slice(beforeCapture).every(w=>['auto-capture','auto-capture/open'].includes(w.action)))
    assert.deepEqual(state.config,previousSurvey)
    // A rectangular board with a fixed drop may use auto, but can't authorize folded opening.
    const flatFixed=structuredClone(fixed)
    delete flatFixed.table.corner
    flatFixed.table.surveyed=true
    Object.assign(health,{sort_table:flatFixed.table})
    Object.assign(state,{config:flatFixed,phase:'idle',scene:null,batch:null,calibration_id:'e'.repeat(32)})
    await page.reload()
    await id('nav-sorting').click()
    await id('sort-auto').click()
    await id('confirm-action').waitFor()
    assert.equal(await page.getByText(unfoldWarning).count(),0)
    await id('confirm-action').click()
    await id('sort-stop').waitFor()
    assert.deepEqual(writes.at(-1).body,{color:'green',calibration_id:state.calibration_id,confirmed:true,control_version:state.control_version-1})
    await id('sort-stop').click()
    await id('sort-stop').waitFor({state:'hidden'})
    assert.deepEqual(errors,[])
    console.log('PASS color sorting UI: wrist servo stages, possible load acknowledgement, three-step setup, mapping, batch selections, deferred recheck, read-only risk model, lightbox, open-table and fixed A-B transfers, isolated surveys, click-to-place, contact, retry, blocked, empty board, gated planning, one-click confirmation, session and survey change, stop, geometry, gray projection, lighting, map, simulations and release verification')
  } catch(e) {
    if (out && page) await page.screenshot({path:path.join(out,'failed.png')})
    console.error(errors)
    throw e
  } finally {
    clearInterval(timer)
    await browser.close()
  }
}
run().catch(e=>{console.error(e);process.exitCode=1})
