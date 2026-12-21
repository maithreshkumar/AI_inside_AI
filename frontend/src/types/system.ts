export interface HealthResponse {
  status: string;
  app_name: string;
  phase: string;
  database_ok: boolean;
}

export interface GpuInfo {
  index: number;
  name: string;
  compute_capability: string;
  multi_processor_count: number;
  total_vram_mib: number;
  free_vram_mib: number;
  torch_allocated_mib: number;
  torch_reserved_mib?: number;
}

export interface RamInfo {
  total_ram_mib: number;
  available_ram_mib: number;
  used_ram_mib: number;
  process_rss_mib: number;
}

export interface HardwareStatus {
  os: string;
  python_version: string;
  python_executable: string;
  in_virtualenv: boolean;
  torch_version: string;
  cuda_available: boolean;
  cuda_runtime_version: string | null;
  cudnn_version: number | null;
  gpu_count: number;
  gpu: GpuInfo | null;
  ram?: RamInfo;
}

export interface PlannedModelRecord {
  model_id: string;
  role: string;
  status: string;
  precision_mode: string | null;
  measured_vram_mib: number | null;
  config?: Record<string, unknown> | null;
  updated_at?: string;
}

export interface SystemStatusResponse {
  phase: string;
  hardware: HardwareStatus;
  database: {
    ok: boolean;
    db_path: string;
    registered_models: number;
    experiments_count: number;
  };
  planned_models: PlannedModelRecord[];
  security: {
    dpapi_supported: boolean;
    keystore_present: boolean;
    trigger_min_entropy_bits: number;
    locker_failure_tag_bits: number;
    internal_trigger_encoding: string;
    argon2_memory_cost_kib: number;
    argon2_time_cost: number;
  };
  vram_policy: {
    max_vram_gb: number;
    max_context_length: number;
    single_active_model_enforced: boolean;
  };
  runtime?: {
    lifecycle_state: string;
    active_model_id: string | null;
    active_role: string | null;
    active_executor_id: string | null;
    model_ready: boolean;
    last_execution_ms: number | null;
    last_swap_ms: number | null;
    ready_executors: string[];
  };
}

export interface ExecutorDescriptor {
  executor_id: string;
  integration_category: IntegrationCategory;
  architecture_version: string;
  ready: boolean;
  status: string;
  model_identity: string;
  base_revision: string | null;
  supported_tasks: string[];
  supported_precisions: string[];
  trigger_bits_by_task: Record<string, number>;
  is_reconstructed_artifact: boolean;
  artifact_sha256: string | null;
  research_limitations: string[];
  memory_report: Record<string, any>;
}

export interface ExecutorsListResponse {
  active_executor_id: string | null;
  executors: ExecutorDescriptor[];
}

export interface WeightDiffEntry {
  layer_index: number;
  module_name: string;
  tensor_name: string;
  shape: number[];
  compared_params: number;
  changed_params: number;
  pct_changed: number;
  max_abs_diff: number;
  mean_abs_diff: number;
  l2_diff: number;
  relative_l2_diff: number;
  is_sampled: boolean;
  sampled_before: number[];
  sampled_after: number[];
  sampled_diffs: number[];
}

export interface WeightDiffReport {
  available: boolean;
  status_label: string;
  provenance_mode?: string;
  resident_model_patched?: boolean;
  is_live_runtime_patched?: boolean;
  saved_artifact_available?: boolean;
  execution_id?: number | null;
  model_id: string;
  base_revision: string | null;
  integration_category: string;
  precision: string | null;
  artifact_sha256: string | null;
  is_reconstructed_artifact: boolean;
  total_compared_params: number;
  target_slice_params?: number;
  total_changed_params: number;
  total_model_params?: number | null;
  out_of_slice_params?: number | null;
  out_of_slice_changed_params?: number | null;
  full_model_invariance_verified?: boolean;
  pct_changed: number | null;
  slice_pct_changed?: number | null;
  pct_changed_of_full_model?: number | null;
  full_model_pct_changed?: number | null;
  precision_conversion_zeros?: number | null;
  max_abs_diff: number | null;
  mean_abs_diff: number | null;
  l2_diff: number | null;
  relative_l2_diff: number | null;
  modified_layers: number[];
  modified_tensors: string[];
  entries: WeightDiffEntry[];
  notes: string;
}

export interface VisualizerArchitectureResponse {
  active_model_id: string | null;
  active_role: string | null;
  lifecycle_state: string;
  active_executor_id: string | null;
  models: Array<{
    role: string;
    model_id: string;
    quantization: string;
    num_layers: number;
    hidden_size: number | null;
    intermediate_size: number | null;
    num_attention_heads: number;
    num_key_value_heads: number;
    head_dim: number | null;
    glu_variant: string;
    norm_type: string;
    approx_loaded_params: number;
    measured_idle_vram_mib?: number;
    measured_bf16_vram_mib?: number;
    measured_fp32_vram_mib?: number;
    measured_cpu_footprint_note?: string;
    active_now: boolean;
  }>;
}

export type IntegrationCategory =
  | "HOST_WEIGHT_ONLY_SMOLLM2"
  | "HOST_ARCH_EXTENDED_SMOLLM2"
  | "STANDALONE_FALLBACK";

export interface SwapStatus {
  lifecycle_state: string;
  active_role: string | null;
  active_model_id: string | null;
  quantization: string | null;
  allocated_vram_mib: number;
  last_swap_ms: number | null;
  last_error: string | null;
  resident_model_patched?: boolean;
  worker_busy?: boolean;
}

export interface LifecycleStatusResponse {
  lifecycle_state: string;
  restart_policy: string;
  keystore_provisioned: boolean;
  registered_categories: string[];
  swap_status: SwapStatus;
}

export interface ChatResponse {
  action: string;
  lifecycle_state: string;
  routed_target: string;
  hidden_result: {
    integration_category: string;
    tag_passed: boolean;
    executed_hidden_circuit: boolean;
    output: Record<string, unknown> | null;
    latency_ms: number;
  } | null;
  chat_output: {
    model_id: string;
    role: string;
    quantization: string;
    prompt_tokens: number;
    generated_tokens: number;
    latency_ms: number;
    tokens_per_sec: number;
    response: string;
  } | null;
  hook_telemetry_count: number;
  audit_note: string;
}

export interface TelemetryProvenance {
  event_id: number;
  execution_id: number;
  timestamp_utc: string;
  action: string;
  routed_target: string;
  model_id: string | null;
  origin_model_id: string | null;
  origin_role: string | null;
  executor_id: string | null;
  integration_category: string | null;
  precision: string | null;
  num_layers: number | null;
  hidden_size: number | null;
  latency_ms: number | null;
  is_patched_host: boolean;
  artifact_sha256: string | null;
  artifact_classification: string | null;
  hook_count: number;
  gate_telemetry?: Record<string, any> | null;
}

export interface ArtifactSecurityStatus {
  artifact_classification: string;
  artifact_format_version: string | null;
  encryption_algorithm: string | null;
  dpapi_protected: boolean;
  aead_authenticated: boolean;
  auth_status: string;
  replay_checked: boolean;
  precision: string | null;
}

export interface GateStatusReport {
  gate_type: string;
  gate_classification_short: "HYBRID" | "INTEGRATED" | "EXTERNAL" | string;
  verification_status: string;
  verification_in_progress: boolean;
  failure_tag_activated: boolean;
  external_oracle_involved: boolean;
  keccak_permutation: string | null;
  trigger_entropy_bits: number | null;
  trigger_input_bits?: number | null;
  trigger_entropy_note?: string | null;
  failure_tag_bits: number | null;
  crypto_gate_ms: number | null;
  artifact_security?: ArtifactSecurityStatus;
  trusted_boundary_note: string;
}

export interface VisualizerSnapshot {
  model_id: string;
  role: string;
  is_model_loaded?: boolean;
  resident_model_patched?: boolean;
  lifecycle_state: string;
  integration_category: string;
  active_executor_id?: string | null;
  gate_status?: GateStatusReport;
  has_live_hook_telemetry: boolean;
  telemetry_status?: string;
  telemetry_origin_model_id?: string | null;
  telemetry_executor_id?: string | null;
  telemetry_is_patched_host?: boolean;
  telemetry_provenance?: TelemetryProvenance | null;
  execution_event_id?: number;
  execution_timestamp_utc?: string | null;
  weight_diff_status?: string;
  weight_diff_provenance_mode?: string;
  weight_diff_report?: WeightDiffReport;
  level1_graph: {
    nodes: Array<{
      id: string;
      label: string;
      kind: string;
      layer_index: number;
      is_modified_host_layer?: boolean;
      attn_l2_norm?: number | null;
      mlp_l2_norm?: number | null;
      norm_l2_norm?: number | null;
      mlp_dims?: string;
      dims?: string;
      active?: boolean;
    }>;
    edges: Array<{
      id: string;
      source: string;
      target: string;
      l2_flow?: number | null;
      active?: boolean;
    }>;
  };
  level2_layer_heatmaps: Array<{
    layer_index: number;
    is_modified: boolean;
    attn: HookRecord | null;
    mlp: HookRecord | null;
    norm?: HookRecord | null;
  }>;
  level3_parameter_status: Array<{
    layer: string;
    weight_status: string;
    frozen_weight_delta_l2: number | null;
    max_abs_diff?: number | null;
    tensors?: WeightDiffEntry[];
  }>;
}

export interface HookRecord {
  module_name: string;
  module_type: string;
  shape: number[];
  dtype: string;
  l2_norm: number;
  mean: number;
  std: number;
  max_abs: number;
  sampled_last_token_values: number[];
}

export interface ExperimentsListResponse {
  experiments: Array<{
    id: string;
    phase: string;
    experiment_type: string;
    integration_category: string | null;
    seed: number | null;
    status: string;
    created_at: string;
  }>;
  recent_audits: Array<{
    id: number;
    event_type: string;
    outcome: string;
    details: string;
    created_at: string;
  }>;
}

export interface ExperimentArtifactsResponse {
  phase1_present: boolean;
  phase2_present: boolean;
  phase3_present: boolean;
  phase4_present: boolean;
  phase1: Record<string, any> | null;
  phase2: Record<string, any> | null;
  phase3: Record<string, any> | null;
  phase4: Record<string, any> | null;
}
