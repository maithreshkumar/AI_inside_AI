export interface ComponentSpec {
  id: string;
  component_id: string;
  kind: string;
  in_features: number;
  out_features: number;
  neuron_count: number;
  connection_count: number;
  weight_tensor: string;
  weight_shape: number[];
  dtype: string;
  param_count: number;
  activation: {
    captured: boolean;
    l2_norm: number | null;
    mean: number | null;
    std: number | null;
    max_abs: number | null;
    sparsity_pct: number | null;
  };
}

export interface DecoderLayerSpec {
  layer_index: number;
  layer_id: string;
  label: string;
  neuron_count: number;
  connection_count: number;
  param_count: number;
  active_in_last_run: boolean;
  components: ComponentSpec[];
}

export interface ModelArchitectureOverview {
  schema_version: string;
  model_id: string;
  model_revision: string | null;
  role: string;
  architecture_type: string;
  quantization: string;
  active_now: boolean;
  resident_in_memory: boolean;
  lifecycle_state: string;
  dimensions: {
    num_hidden_layers: number;
    hidden_size: number;
    intermediate_size: number;
    num_attention_heads: number;
    num_key_value_heads: number;
    head_dim: number;
    vocab_size: number;
  };
  totals: {
    unique_parameters: number;
    tied_weights_note: string;
    total_logical_neurons: number;
    total_weight_connections: number;
    tensor_count: number;
  };
  endpoints: {
    embed_tokens: { id: string; neuron_count: number; activation_captured: boolean };
    model_norm: { id: string; neuron_count: number; activation_captured: boolean };
    lm_head: { id: string; neuron_count: number; activation_captured: boolean };
  };
  hidden_subsystem: {
    subsystem_id: string;
    label: string;
    active_now: boolean;
  } | null;
  layers: DecoderLayerSpec[];
}

export interface GPUCapabilityReport {
  backend: "webgl2" | "canvas2d_fallback";
  webgpuAvailable: boolean;
  webgpuAdapterInfo: string | null;
  webgl2Supported: boolean;
  renderer: string;
  vendor: string;
  maxTextureSize: number;
  maxVertexAttribs: number;
  maxElementsVertices: number;
  recommendedMaxNeuronInstances: number;
  recommendedMaxEdgeCount: number;
}

export interface FullRenderStats {
  status: "IDLE" | "INITIALIZING" | "FULL_NEURONS_BOUNDED_EDGES" | "PARTIAL_OVERFLOW" | "CANCELLED" | "CONTEXT_LOST" | "RECOVERED";
  progressPct: number;
  neuronsRepresented: number;
  connectionsRepresented: number;
  neuronsRendered: number;
  connectionsRendered: number;
  neuronsDeferred: number;
  connectionsDeferred: number;
  gpuBufferBytes: number;
  initialRenderMs: number;
  fps: number;
  statusDetail: string;
}

export type RuntimeActiveTarget = "model_a" | "model_b" | "uninitialized" | "safe_state";

export interface TelemetryFrame {
  lifecycle_state: string;
  execution_stage?: string;
  armed_oneshot?: boolean;
  last_execution?: {
    event_id: number;
    model_id: string | null;
    action: string;
  } | null;
  swap_status: {
    lifecycle_state: string;
    active_model_id: string | null;
    allocated_vram_mib: number;
  };
  gpu?: { total_vram_mib: number; torch_allocated_mib: number } | null;
  ram?: { process_rss_mib: number } | null;
}
