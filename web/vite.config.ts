import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const VIRTUAL_ID = 'virtual:frostleaf-data';
const RESOLVED_VIRTUAL_ID = '\0' + VIRTUAL_ID;

function frostleafDataPlugin(): Plugin {
  const dataFiles = [
    path.resolve(__dirname, 'public/data/results.json'),
    path.resolve(__dirname, 'public/data/classes.json'),
    path.resolve(__dirname, 'public/samples/samples.json'),
  ];

  return {
    name: 'frostleaf-data',
    resolveId(id) {
      if (id === VIRTUAL_ID) return RESOLVED_VIRTUAL_ID;
      return null;
    },
    load(id) {
      if (id !== RESOLVED_VIRTUAL_ID) return null;
      const results = fs.readFileSync(dataFiles[0], 'utf-8');
      const classes = fs.readFileSync(dataFiles[1], 'utf-8');
      const samples = fs.readFileSync(dataFiles[2], 'utf-8');
      return [
        `export const initialResults = ${results};`,
        `export const initialClasses = ${classes};`,
        `export const initialSamples = ${samples};`,
      ].join('\n');
    },
    configureServer(server) {
      for (const file of dataFiles) {
        server.watcher.add(file);
      }
    },
  };
}

export default defineConfig({
  plugins: [react(), frostleafDataPlugin()],
  build: {
    target: 'es2022',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('@tensorflow/tfjs-backend-webgpu')) {
            return 'tfjs-webgpu';
          }
          if (id.includes('@tensorflow/tfjs-backend-wasm')) {
            return 'tfjs-wasm';
          }
          if (id.includes('@tensorflow')) {
            return 'tfjs';
          }
          return undefined;
        },
      },
    },
  },
});
