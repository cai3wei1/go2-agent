import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The browser talks to ONE origin (this dev server). Vite forwards:
//   /api/*     -> the agent backend on Windows   (chat, status, actions)
//   /ws/*      -> the agent backend's WebSocket  (video frames)
//   /driver/*  -> the robot driver in WSL        (camera start/stop)
//
// Proxying instead of calling those ports directly keeps WebSockets same-origin
// (CORS headers do not apply to WS handshakes) and means the UI needs no
// knowledge of where the robot driver actually lives.
export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    // Editors and tools that save atomically write into a hidden temp directory
    // beside the target and then rename it into place. Vite's watcher sees that
    // directory appear, tries to watch the file inside it, and when the rename
    // removes it mid-watch the resulting EBUSY is an unhandled 'error' event --
    // which kills the dev server outright, not just the one update. That happened
    // twice here. Ignoring the pattern is the documented remedy.
    watch: {
      ignored: ['**/.*tmpdir/**', '**/*.tmp'],
    },
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/api/, ''),
      },
      '/ws': {
        target: 'ws://127.0.0.1:8000',
        ws: true,
      },
      '/driver': {
        target: 'http://127.0.0.1:8800',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/driver/, ''),
      },
    },
  },
})
