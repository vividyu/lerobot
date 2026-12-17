import { createApp } from 'vue'
import './style.css'
import App from './App.vue'

// 禁用浏览器原生文本/元素拖拽（防止编辑数值时误拖触发 Edge 拖动搜索 / 超级拖拽）
for (const evt of ['dragstart', 'dragover', 'drop'] as const) {
  window.addEventListener(
    evt,
    (e) => {
      e.preventDefault()
    },
    { capture: true },
  )
}

createApp(App).mount('#app')
