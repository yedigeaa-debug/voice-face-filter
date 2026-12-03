import { defineConfig } from 'vite';

// Relative base ('./') ensures assets resolve cleanly on both
// https://<user>.github.io/<repo>/ and custom domains without hardcoding repo name.
export default defineConfig({
  base: './',
  build: {
    outDir: 'dist',
    sourcemap: false,
    target: 'es2022',
    rollupOptions: {
      output: {
        manualChunks: {
          three: ['three'],
          mediapipe: ['@mediapipe/tasks-vision'],
        },
      },
    },
  },
  server: {
    port: 5173,
    open: false,
  },
});
