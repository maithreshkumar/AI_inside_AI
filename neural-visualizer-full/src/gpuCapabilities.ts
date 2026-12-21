import type { GPUCapabilityReport } from "./types";

export async function detectBrowserGPUCapabilities(): Promise<GPUCapabilityReport> {
  let webgpuAvailable = false;
  let webgpuAdapterInfo: string | null = null;
  const navGpu = (navigator as unknown as { gpu?: { requestAdapter: (opts?: Record<string, unknown>) => Promise<unknown> } }).gpu;
  if (navGpu) {
    try {
      const adapter = (await navGpu.requestAdapter({ powerPreference: "high-performance" })) as {
        info?: { vendor?: string; architecture?: string; description?: string };
      } | null;
      if (adapter) {
        webgpuAvailable = true;
        webgpuAdapterInfo = adapter.info?.description || adapter.info?.architecture || adapter.info?.vendor || "WebGPU Adapter";
      }
    } catch {
      webgpuAvailable = false;
    }
  }

  const testCanvas = document.createElement("canvas");
  const gl = testCanvas.getContext("webgl2", { powerPreference: "high-performance", antialias: true });
  if (!gl) {
    return {
      backend: "canvas2d_fallback",
      webgpuAvailable,
      webgpuAdapterInfo,
      webgl2Supported: false,
      renderer: "Canvas2D Software Fallback",
      vendor: "Browser 2D",
      maxTextureSize: 4096,
      maxVertexAttribs: 16,
      maxElementsVertices: 65536,
      recommendedMaxNeuronInstances: 40000,
      recommendedMaxEdgeCount: 25000,
    };
  }

  const dbg = gl.getExtension("WEBGL_debug_renderer_info");
  const renderer = dbg ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL)) : String(gl.getParameter(gl.RENDERER));
  const vendor = dbg ? String(gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL)) : String(gl.getParameter(gl.VENDOR));
  const maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE) || 8192);
  const maxVertexAttribs = Number(gl.getParameter(gl.MAX_VERTEX_ATTRIBS) || 16);
  const maxElementsVertices = Number(gl.getParameter(gl.MAX_ELEMENTS_VERTICES) || 1048576);

  // Release temporary probe context cleanly
  gl.getExtension("WEBGL_lose_context")?.loseContext();

  const isDiscreteOrHighTier = /nvidia|rtx|radeon rx|geforce|apple|intel\(r\) arc/i.test(renderer);
  return {
    backend: "webgl2",
    webgpuAvailable,
    webgpuAdapterInfo,
    webgl2Supported: true,
    renderer,
    vendor,
    maxTextureSize,
    maxVertexAttribs,
    maxElementsVertices,
    recommendedMaxNeuronInstances: isDiscreteOrHighTier ? 1_600_000 : 1_500_000,
    recommendedMaxEdgeCount: isDiscreteOrHighTier ? 360_000 : 180_000,
  };
}
