import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The UI calls /api on its own origin; in development Vite forwards those calls to FastAPI.
const proxy = { "/api": { target: process.env.API_URL ?? "http://localhost:8000", changeOrigin: true } };

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
});
