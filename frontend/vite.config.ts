import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev proxy: every API path the backend serves, one-by-one — the SPA itself
// is served by Vite during development, so only these prefixes forward.
const apiPaths = [
  "/health",
  "/ready",
  "/metrics",
  "/predict",
  "/models",
  "/outcomes",
  "/incidents",
  "/performance",
  "/drift",
  "/quality",
  "/telemetry",
  "/shadow",
  "/canary",
  "/evaluate",
  "/rollback",
  "/rollbacks",
  "/retrain",
  "/scaling",
  "/docs",
  "/openapi.json",
];

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: Object.fromEntries(apiPaths.map((path) => [path, "http://localhost:8000"])),
  },
  build: {
    sourcemap: false,
  },
});
