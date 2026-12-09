import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5178,
    proxy: {
      '/api': 'http://127.0.0.1:8765',
      '/urdf': 'http://127.0.0.1:8765',
      '/ws': {
        target: 'ws://127.0.0.1:8765',
        ws: true,
      },
    },
  },
  build: {
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/three') || id.includes('node_modules/urdf-loader')) return 'vendor-three'
          if (id.includes('node_modules/echarts') || id.includes('node_modules/zrender')) return 'vendor-echarts'
          if (id.includes('node_modules/vue')) return 'vendor-vue'
          return undefined
        },
      },
    },
  },
})
