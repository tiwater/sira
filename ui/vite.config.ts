import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

export default defineConfig({
  base: "/sira/",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": new URL("./src", import.meta.url).pathname } },
  build: {
    outDir: "python/sira_console/static/dist",
    assetsDir: "assets",
    rollupOptions: { output: { manualChunks: { three: ["three"] } } },
  },
  server: { proxy: {
    "^/sira/(api|static|evidencescene)/": "http://127.0.0.1:8860",
  } },
})
