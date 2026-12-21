import type {
  ChatResponse,
  ExecutorsListResponse,
  ExperimentArtifactsResponse,
  ExperimentsListResponse,
  HealthResponse,
  IntegrationCategory,
  LifecycleStatusResponse,
  PlannedModelRecord,
  SystemStatusResponse,
  VisualizerArchitectureResponse,
  VisualizerSnapshot,
  WeightDiffReport,
} from "../types/system";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export class ApiClientError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  timeoutMs = 15000
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: controller.signal,
      headers: {
        Accept: "application/json",
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers ?? {}),
      },
    });
    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const errJson = (await response.json()) as { detail?: string };
        if (errJson.detail) detail = errJson.detail;
      } catch {
        // ignore JSON parse failure
      }
      throw new ApiClientError(detail, response.status);
    }
    return (await response.json()) as T;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError("Backend request timed out", 504);
    }
    throw new ApiClientError(
      err instanceof Error ? err.message : "Failed to reach backend API",
      0
    );
  } finally {
    window.clearTimeout(timer);
  }
}

export const systemApi = {
  getHealth: () => requestJson<HealthResponse>("/health"),
  getSystemStatus: () => requestJson<SystemStatusResponse>("/api/v1/system/status"),
  getModels: () =>
    requestJson<{
      models: PlannedModelRecord[];
      gemma3_270m_benchmark_spec: Record<string, unknown>;
    }>("/api/v1/models"),
  getLifecycleStatus: () => requestJson<LifecycleStatusResponse>("/api/v1/lifecycle/status"),
  getExecutors: () => requestJson<ExecutorsListResponse>("/api/v1/executors"),
  provisionKeystore: (newAuthCredential: string, currentAuthCredential?: string) =>
    requestJson<{ provisioned: boolean; metadata: Record<string, unknown> }>(
      "/api/v1/security/provision-local-keystore",
      {
        method: "POST",
        body: JSON.stringify({
          new_auth_credential: newAuthCredential,
          current_auth_credential: currentAuthCredential || null,
        }),
      }
    ),
  sendChat: (payload: {
    prompt: string;
    auth_credential?: string;
    task_name?: string;
    hidden_payload?: string;
    integration_category?: IntegrationCategory;
    executor_id?: string;
    precision?: string;
    device_preference?: string;
  }) =>
    requestJson<ChatResponse>(
      "/api/v1/chat",
      { method: "POST", body: JSON.stringify(payload) },
      120000
    ),
  sendBenchmarkChat: (payload: { prompt: string; quantization?: string }) =>
    requestJson<{
      benchmark_output: ChatResponse["chat_output"];
      swap_status?: Record<string, unknown>;
      hook_telemetry_count?: number;
    }>(
      "/api/v1/benchmark/chat",
      { method: "POST", body: JSON.stringify(payload) },
      60000
    ),
  getVisualizerArchitecture: () =>
    requestJson<VisualizerArchitectureResponse>("/api/v1/visualizer/architecture"),
  getWeightDifferences: (category: string, precision = "bf16", source = "auto") =>
    requestJson<WeightDiffReport>(
      `/api/v1/visualizer/weight-differences?category=${encodeURIComponent(category)}&precision=${encodeURIComponent(precision)}&source=${encodeURIComponent(source)}`
    ),
  getVisualizerSnapshot: (
    category: string,
    modelOverride?: string,
    precision = "bf16",
    diffSource = "auto"
  ) => {
    const params = new URLSearchParams({ category, precision, diff_source: diffSource });
    if (modelOverride) params.set("model_override", modelOverride);
    return requestJson<VisualizerSnapshot>(`/api/v1/visualizer/snapshot?${params.toString()}`);
  },
  clearVisualizerTelemetry: (originModelId?: string) => {
    const qs = originModelId ? `?origin_model_id=${encodeURIComponent(originModelId)}` : "";
    return requestJson<{ cleared_origins: number }>(`/api/v1/visualizer/clear-telemetry${qs}`, {
      method: "POST",
    });
  },
  getExperiments: () => requestJson<ExperimentsListResponse>("/api/v1/experiments"),
  getExperimentArtifacts: () =>
    requestJson<ExperimentArtifactsResponse>("/api/v1/experiments/artifacts", {}, 20000),
};
