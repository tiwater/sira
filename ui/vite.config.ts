import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

export default defineConfig({
  base: "/trax/",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": new URL("./src", import.meta.url).pathname } },
  build: { outDir: "python/trax_console/static/dist", assetsDir: "assets" },
  server: { proxy: {
    "^/trax/(api|static|evidencescene)/": "http://127.0.0.1:8860",
  } },
})
