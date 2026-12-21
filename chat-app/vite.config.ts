import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const sharedProxy = {
  "/health": {
    target: "http://127.0.0.1:8000",
    changeOrigin: true,
  },
  "/api": {
    target: "http://127.0.0.1:8000",
    changeOrigin: true,
    ws: true,
    configure: (proxy) => {
      proxy.on("proxyReqWs", (proxyReq, _req, socket) => {
        socket.on("close", () => {
          if (!proxyReq.destroyed) proxyReq.destroy();
        });
      });
    },
  },
};

export default defineConfig({
  cacheDir: ".vite",
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    strictPort: true,
    proxy: sharedProxy,
  },
  preview: {
    host: true,
    port: 5173,
    strictPort: true,
    proxy: sharedProxy,
  },
});
