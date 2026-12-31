import { defineConfig } from 'vite';
// Without reloading by itself: somebody is always at work on a file here, and neither a walk nor a film may begin anew because of it. Reload by hand to see what is new.
export default defineConfig({ server: { port: 5230, strictPort: true, hmr: false, watch: { ignored: ['**/out/**'] } }, build: { target: 'esnext', chunkSizeWarningLimit: 2000 } });
