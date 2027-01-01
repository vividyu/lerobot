<script lang="ts">
// Retain draft-local heights even after visiting another setup tab.
const heights = new WeakMap<OpenConfig,{bare:number; tray?:number}>()
</script>

<script setup lang="ts">
import { computed } from 'vue'
import type { OpenConfig, NumberedDrop } from '../services/colorSort'
import { curvedBowl, hasOverrides, resolvedTray, trayFields, type TrayField } from '../utils/printedTray'

const config=defineModel<OpenConfig>({required:true})
const table=computed(()=>config.value.table)
const fields:Record<TrayField,string>={
  tray_radius_mm:'外半径',inner_radius_mm:'有效内半径',bottom_radius_mm:'盘底半径',
  rim_height_mm:'盘沿高度',floor_height_mm:'承料面高度',max_drop_mm:'允许落差',
}
const surface=computed(()=>table.value.corner?.surface_z_mm??0)
const slots=computed(()=>table.value.destinations??[])
const overridden=computed(()=>slots.value.filter(hasOverrides).map(d=>d.id).join('、'))
const enabled=computed({
  get:()=>table.value.colored_trays===true,
  set:(next:boolean)=>{
    const cfg=config.value
    const saved=heights.get(cfg)??{bare:surface.value+15}
    if(next){
      saved.bare=cfg.place_z
      if(saved.tray!=null)cfg.place_z=saved.tray
      cfg.table.colored_trays=true
    }else{
      saved.tray=cfg.place_z
      cfg.place_z=saved.bare
      delete cfg.table.colored_trays
    }
    heights.set(cfg,saved)
  },
})
function usePreset(){
  Object.assign(table.value,curvedBowl)
  config.value.place_z=surface.value+34
}
function setDimension(d:NumberedDrop | OpenConfig['table'],k:TrayField,event:Event){
  const input=event.target as HTMLInputElement
  if(input.value==='')delete d[k]
  else d[k]=input.valueAsNumber
}
</script>

<template>
  <details class="trays" data-testid="tray-setup">
    <summary>实体盘 · {{ enabled?'已启用':'未启用，按裸板放置' }}</summary>
    <p>印刷定位圈直径 91 mm。放上实体盘前，请按实物填写盘的尺寸。</p>
    <label class="toggle"><input type="checkbox" v-model="enabled" data-testid="enable-trays">使用三个实体盘</label>
    <template v-if="enabled">
      <button type="button" data-testid="tray-preset" @click="usePreset">填入曲面盘参考值 · 松爪 Z {{surface+34}} mm</button>
      <p>共用参数以毫米计，高度从板面量。参考值仅更新草稿中的共用尺寸和松爪 Z，保存前请按实测值复核。</p>
      <div class="tray-fields">
        <label v-for="k in trayFields" :key="k">{{fields[k]}}
          <input :value="table[k]" @input="setDimension(table,k,$event)" :data-testid="'tray-'+k" type="number" step="any" :placeholder="k==='bottom_radius_mm'?'同内半径':'请实测'">
        </label>
      </div>
      <label class="release">松爪 Z（从固定座顶面量）
        <input type="number" v-model.number="config.place_z" step="any" data-testid="tray-release">
      </label>
      <p v-if="overridden" class="warn" data-testid="tray-overrides">{{overridden}} 号盘有独立参数，优先于共用值。清空独立输入可恢复共用值。</p>
      <details v-for="d in slots" :key="d.id" :data-testid="'tray-slot-'+d.id">
        <summary>{{d.id}} 号盘 · {{hasOverrides(d)?'独立参数':'使用共用值'}}</summary>
        <div class="tray-fields">
          <label v-for="k in trayFields" :key="k">{{fields[k]}}
            <input type="number" step="any" :value="d[k]" :placeholder="String(resolvedTray(table,d)[k]??'同共用值')"
              :data-testid="'tray-'+d.id+'-'+k" @input="setDimension(d,k,$event)">
          </label>
        </div>
      </details>
    </template>
  </details>
</template>

<style scoped>
.trays { margin:10px 0; border:1px solid var(--line); border-radius:6px; padding:10px }
summary { cursor:pointer; color:#c2ddff; font-weight:600; }
p,.toggle,.release,.tray-fields,details details { margin-top:8px; }
p { color:var(--muted); line-height:1.5 }
.warn { color:var(--warn,#f5a524) }
.toggle,.release { display:flex; align-items:center; gap:8px }
.toggle input { width:auto }
button { margin-top:10px; width:100%; color:#b4d5ff; background:#223e60 }
.tray-fields { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; }
label { color:var(--muted) }
input[type=number] { min-width:0; display:block; border:1px solid var(--line); background:#10141b; color:#e2efff; font:13px var(--mono); border-radius:5px; padding:6px; appearance:textfield; }
input[type=number]::-webkit-inner-spin-button { appearance:none }
.tray-fields input { width:100%; margin-top:4px; }
.release input { width:88px; margin-left:auto; }
</style>
