<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { ArrowUpRight, FolderOpen, RefreshCw } from 'lucide-vue-next'
import { autoCaptureEvents, colorSort, type AutoCaptureSettings, type AutoCaptureStatus } from '../services/colorSort'

const props=defineProps<{readonly:boolean; running:boolean}>()
defineEmits<{annotate:[]}>()
const state=shallowRef<AutoCaptureStatus>()
const action=ref<'save'|'open'|''>('')
const session=ref('')
const error=ref('')
const settings=computed(()=>state.value?.settings)
const blocked=computed(()=>props.readonly||!!action.value)
const flags={deduplicate:'过滤近重复画面',to_yolo:'全景图加入 YOLO 待标注'} as const
const metrics={
  front:'全景留样',wrist:'夹爪留样',pending:'加入待标注',
  duplicates:'已去重',failures:'异常留样',dropped:'归档丢弃',
} as const
const sessionError=computed(()=>/^[\u4e00-\u9fffA-Za-z0-9 _-]{0,48}$/u.test(session.value.trim())
  ?'':'场次最长 48 字，仅限中文、英文字母、数字、空格、下划线和短横线。')
let revision=0
let timer:number|undefined

// Polls update counters without overwriting a partially entered session name.
// A slow GET must never roll back a more recent change.
async function sync(kind:'read'|'save'|'open'='read',change?:Partial<AutoCaptureSettings>){
  if(action.value||(kind==='save'&&(props.readonly||!settings.value)))return
  const id=++revision
  window.clearTimeout(timer)
  if(kind!=='read')action.value=kind
  try{
    const result=kind==='open'?await colorSort.openAutoCapture():
      kind==='save'?await colorSort.setAutoCapture({...settings.value!,...change}):await colorSort.autoCapture()
    if(id!==revision)return
    if(!settings.value||session.value===settings.value.session||change?.session!==undefined)
      session.value=result.settings.session
    state.value=result
    error.value=''
  }catch(e){
    if(id===revision)error.value=(e as Error).message
  }finally{
    if(id===revision){
      action.value=''
      timer=window.setTimeout(()=>sync(),props.running||state.value?.queued?2000:9000)
    }
  }
}
function toggle(key:Exclude<keyof AutoCaptureSettings,'session'>){
  if(settings.value)void sync('save',{[key]:!settings.value[key]})
}
function saveSession(){
  if(sessionError.value||session.value.trim()===settings.value?.session)return
  void sync('save',{session:session.value.trim()})
}
onMounted(()=>sync())
watch(()=>props.running,()=>sync())
onBeforeUnmount(()=>{++revision;window.clearTimeout(timer)})
</script>

<template>
  <section class="auto" data-testid="auto-capture">
    <div class="heading">
      <h3>训练数据自动采集</h3>
      <span v-if="state" class="status" :class="{ok:settings?.enabled&&!state.paused,warn:state.paused}" data-testid="capture-status">
        {{state.paused?'归档暂停':settings?.enabled?'已开启':'已关闭'}}
      </span>
      <span v-if="running" class="warn">抓放中 · 设置只读</span>
      <button class="refresh" :disabled="!!action" aria-label="刷新采集状态" @click="sync()"><RefreshCw/></button>
      <button v-if="settings" class="power" :class="{start:!settings.enabled}" data-testid="capture-enabled"
              :disabled="blocked" @click="toggle('enabled')">{{settings.enabled?'关闭自动采集':'开启自动采集'}}</button>
    </div>
    <p v-if="error" role="alert" class="warn">{{error}}</p>
    <p v-if="!state&&!error" class="muted">正在读取采集配置…</p>
    <div v-if="state&&settings" class="body">
      <div class="options">
        <h4>留样时机</h4>
        <div class="events">
          <button v-for="(label,key) in autoCaptureEvents" :key="key" role="switch"
                  :data-testid="'capture-'+key" :aria-checked="settings[key]" :disabled="blocked" @click="toggle(key)">
            {{label}}<i/>
          </button>
        </div>
        <h4>处理方式</h4>
        <button v-for="(label,key) in flags" :key="key" role="switch" :aria-checked="settings[key]"
                :data-testid="'capture-'+key" :disabled="blocked" @click="toggle(key)">{{label}}<i/></button>
        <p class="muted">仅采集 R1、R2 实机抓放画面，开关自动保存，下轮任务生效。夹爪图单独归档，离线演练与压力测试不入库。</p>
      </div>
      <div class="summary">
        <h4>今日采集 <span>{{state.day}}</span><span>待归档 {{state.queued}}</span></h4>
        <dl data-testid="capture-counts">
          <div v-for="(label,key) in metrics" :key="key">
            <dt>{{label}}</dt><dd :class="{warn:key==='dropped'&&state.today[key]}">{{state.today[key]}}</dd>
          </div>
        </dl>
        <p v-if="state.last_error" class="warn" role="alert">{{state.last_error}}</p>
        <h4>YOLO 场次 <span class="truncate" :title="state.active_session">当前 · {{state.active_session}}</span></h4>
        <form @submit.prevent="saveSession">
          <input type="text" v-model="session" aria-label="自动采集场次" data-testid="capture-session"
                 placeholder="留空按日期创建场次" :disabled="blocked" autocomplete="off" />
          <button type="submit" data-testid="capture-session-save" :disabled="blocked||!!sessionError||session.trim()===settings.session">应用场次</button>
        </form>
        <p v-if="sessionError" class="warn">{{sessionError}}</p>
        <p v-else class="muted">只追加至训练集，需标注并审核。验证集和留出集场次不追加。</p>
        <div class="actions">
          <button data-testid="capture-folder" :title="state.root" :disabled="!!action" @click="sync('open')"><FolderOpen/>打开保存目录</button>
          <button data-testid="capture-annotate" class="blue" :disabled="!!action||running" @click="$emit('annotate')">前往 YOLO 标注<ArrowUpRight/></button>
        </div>
        <p class="muted truncate" :title="state.root">{{state.root}}</p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.auto {display:flex; flex-direction:column; flex:1; min-height:300px; overflow:auto; border:1px solid var(--line); border-radius:8px; background:var(--panel); font-size:13px;}
.heading,.actions,form,h4 {display:flex; align-items:center; gap:10px;}
.heading {padding:10px 16px; border-bottom:1px solid var(--line); flex-wrap:wrap;}
h3 {font-weight:600; font-size:16px;}
.status {display:inline-flex; align-items:center; gap:5px;}
.status::before {content:""; width:7px; height:7px; background:currentColor; border-radius:50%;}
button {background:var(--hover); font-size:13px; min-height:32px; white-space:nowrap;}
.refresh {margin-left:auto; padding:0 8px; background:transparent;}
.start {background:#3277e9; color:white;}
.body {display:grid; grid-template-columns:1fr 1fr; flex:1; min-width:0;}
.body>div {padding:14px clamp(12px,1.5vw,22px); min-width:0;}
.summary {border-left:1px solid var(--line);}
h4 {font-size:14px; font-weight:600; margin-bottom:8px;}
h4 span,.muted,dt {font-weight:400; color:var(--muted); font-size:13px;}
h4 span+span {margin-left:auto;}
p {line-height:1.5; margin-top:8px; overflow-wrap:anywhere;}
.auto>p {padding:0 16px;}
.events {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); column-gap:18px; margin-bottom:15px;}
button[role=switch] {justify-content:space-between; width:100%; background:transparent; padding:0; font-weight:400;}
button[role=switch] i {display:flex; align-items:center; width:29px; height:17px; padding:3px; background:#495261; border-radius:12px; flex:none;}
button[role=switch] i::after {content:""; width:11px; height:11px; background:#fff; border-radius:50%;}
button[aria-checked=true] i {background:#438bff; justify-content:flex-end;}
dl {display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-bottom:15px;}
dd {font:600 20px var(--mono); margin:2px 0 0; color:#b3d0ff;}
input {flex:1; min-width:0; padding:6px 8px; border:1px solid #39414e; background:#11161c; border-radius:5px;}
.actions {margin-top:12px;}
.actions button {flex:1;}
.blue {color:#b5d6ff; background:#213958;}
.truncate {overflow:hidden; text-overflow:ellipsis; white-space:nowrap;}
@media(max-height:820px) {
  .body>div {padding-block:10px;}
  dl {gap:6px; margin-bottom:10px;}
  .actions,p {margin-top:6px;}
}
@media(max-width:1140px) {
  .body {grid-template-columns:1fr;}
  .summary {border:0; border-top:1px solid var(--line);}
}
</style>
