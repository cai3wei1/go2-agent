import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

/**
 * The simulator app. Separate from the control console on purpose: the console is
 * for driving the robot, this is for building the room it drives in and watching the
 * simulation from above. Mixing them would put a "god view" one tab away from the
 * real robot's controls.
 *
 * Two proxies, both to the simulator driver (which replaces the robot driver, so it
 * owns the same port):
 *
 *   /driver/*  -> the endpoints the control console also uses, prefix stripped
 *   /sim/*     -> the simulator's own routes, prefix KEPT (they are not under /driver)
 */
export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: 5180,
    // Same EBUSY hazard as the control console: an editor saving atomically creates a
    // hidden temp directory beside the file, the watcher tries to watch inside it,
    // and the rename kills the dev server. Ignoring the pattern is the remedy.
    watch: { ignored: ['**/.*tmpdir/**', '**/*.tmp'] },
    proxy: {
      '/driver': {
        target: 'http://127.0.0.1:8800',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/driver/, ''),
      },
      '/sim': {
        target: 'http://127.0.0.1:8800',
        changeOrigin: true,
      },
    },
  },
})
