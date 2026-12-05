import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The backend (uvicorn app.main:app) runs on :8000 unless BACKEND_URL says otherwise.
// /api is proxied so the browser talks to one origin and SSE streams pass straight through.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': { target: process.env.BACKEND_URL || 'http://127.0.0.1:8000', changeOrigin: true } },
  },
})
