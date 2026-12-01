import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'node:url'
import { defineConfig, searchForWorkspaceRoot } from 'vite'

const proxy = { '/api': 'http://127.0.0.1:8000' }

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: '127.0.0.1', proxy,
    fs: { allow: [
      searchForWorkspaceRoot(process.cwd()),
      fileURLToPath(new URL('../../LICENSE', import.meta.url)),
      fileURLToPath(new URL('../../reports/product_search_profile.json', import.meta.url)),
    ] },
  },
  preview: { host: '127.0.0.1', proxy },
  build: {
    rollupOptions: {
      output: {
        onlyExplicitManualChunks: true,
        manualChunks(id) {
          if (id.includes('/three/build/three.core.js')) return 'three-core'
          if (id.includes('/three/build/three.module.js')) return 'three-webgl'
        },
      },
    },
  },
})
