import { defineConfig } from 'vite';
export default defineConfig({ server: { port: 5220, strictPort: true }, build: { target: 'esnext', chunkSizeWarningLimit: 2000 } });
