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
  bias_tensor: string | null;
  dtype: string;
  param_count: number;
  activation: {
    captured: boolean;
    l2_norm: number | null;
    mean: number | null;
    std: number | null;
    max_abs: number | null;
    sparsity_pct: number | null;
    sample_count: number;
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
  hidden_act: string;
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
    max_position_embeddings: number;
    rms_norm_eps: number;
  };
  totals: {
    unique_parameters: number;
    tied_weights_note: string;
    tie_word_embeddings: boolean;
    total_logical_neurons: number;
    total_weight_connections: number;
    tensor_count: number;
  };
  endpoints: {
    embed_tokens: { id: string; neuron_count: number; vocab_rows: number; weight_shape: number[]; dtype: string; activation_captured: boolean };
    model_norm: { id: string; neuron_count: number; weight_shape: number[]; dtype: string; activation_captured: boolean; l2_norm: number | null };
    lm_head: { id: string; neuron_count: number; in_features: number; tied_to: string | null; weight_shape: number[]; activation_captured: boolean };
  };
  hidden_subsystem: {
    subsystem_id: string;
    label: string;
    state_bits: number;
    carrier_dims: number;
    hidden_neurons: number;
    active_now: boolean;
    external_oracle_involved: boolean;
  } | null;
  layers: DecoderLayerSpec[];
}

export interface NeuronItem {
  neuron_id: string;
  neuron_index: number;
  component_id: string;
  module_name: string;
  layer_index: number;
  fan_in: number;
  activation_value: number | null;
  activation_captured: boolean;
  active_path: boolean;
}

export interface ConnectionItem {
  connection_id: string;
  source_neuron_id: string;
  source_index: number;
  target_neuron_id: string;
  target_index: number;
  weight_tensor: string;
  weight_available: boolean;
  weight_value: number | null;
  representation_kind?: "INDIVIDUAL_SCALAR_WEIGHT" | "ARCHITECTURE_FLOW_EDGE";
  model_id?: string;
  layer_index?: number;
  weight_shape?: number[];
  dtype?: string;
  active_path?: boolean;
}

export type RuntimeActiveTarget = "model_a" | "model_b" | "uninitialized" | "safe_state";

export interface TelemetryFrame {
  lifecycle_state: string;
  execution_stage?: string;
  armed_oneshot?: boolean;
  active_executor_id?: string | null;
  hook_records_cached: number;
  last_execution?: {
    event_id: number;
    model_id: string | null;
    executor_id: string | null;
    action: string;
    latency_ms: number | null;
  } | null;
  swap_status: {
    lifecycle_state: string;
    active_model_id: string | null;
    active_role: string | null;
    allocated_vram_mib: number;
  };
  gpu?: { total_vram_mib: number; torch_allocated_mib: number } | null;
  ram?: { process_rss_mib: number } | null;
}
