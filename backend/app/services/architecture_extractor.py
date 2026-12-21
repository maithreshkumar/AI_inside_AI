"""Authoritative neural architecture extraction service (arch_v1) for Visualizers A & B."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

from backend.app.core.config import AppSettings
from backend.app.interfaces.models import LifecycleState

ARCH_SCHEMA_VERSION = "arch_v1"

# Authoritative ordered component template inside a standard SwiGLU GQA decoder layer.
DECODER_COMPONENT_SPECS: tuple[dict[str, str], ...] = (
    {"component_id": "input_layernorm", "kind": "norm", "module_suffix": "input_layernorm"},
    {"component_id": "self_attn.q_proj", "kind": "attention_q", "module_suffix": "self_attn.q_proj"},
    {"component_id": "self_attn.k_proj", "kind": "attention_k", "module_suffix": "self_attn.k_proj"},
    {"component_id": "self_attn.v_proj", "kind": "attention_v", "module_suffix": "self_attn.v_proj"},
    {"component_id": "self_attn.o_proj", "kind": "attention_o", "module_suffix": "self_attn.o_proj"},
    {"component_id": "post_attention_layernorm", "kind": "norm", "module_suffix": "post_attention_layernorm"},
    {"component_id": "mlp.gate_proj", "kind": "mlp_gate", "module_suffix": "mlp.gate_proj"},
    {"component_id": "mlp.up_proj", "kind": "mlp_up", "module_suffix": "mlp.up_proj"},
    {"component_id": "mlp.down_proj", "kind": "mlp_down", "module_suffix": "mlp.down_proj"},
)


def resolve_hf_snapshot_dir(hf_cache_dir: Path, model_id: str) -> tuple[Path | None, str | None]:
    """Locate cached Hugging Face snapshot directory & commit revision cleanly without downloading."""
    cache_key = f"models--{model_id.replace('/', '--')}"
    base = Path(hf_cache_dir) / cache_key
    ref_main = base / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        snap = base / "snapshots" / rev
        if snap.is_dir():
            return snap, rev
    snaps = base / "snapshots"
    if snaps.is_dir():
        dirs = sorted([d for d in snaps.iterdir() if d.is_dir()])
        if dirs:
            return dirs[-1], dirs[-1].name
    return None, None


@lru_cache(maxsize=8)
def _inspect_safetensors_headers_cached(snapshot_dir_str: str) -> dict[str, dict[str, Any]]:
    """Read tensor shapes and dtypes strictly from safetensors headers (0 GPU/model RAM overhead)."""
    snap_dir = Path(snapshot_dir_str)
    meta: dict[str, dict[str, Any]] = {}
    st_files = sorted(snap_dir.glob("*.safetensors"))
    for st_file in st_files:
        try:
            with safe_open(str(st_file), framework="pt", device="cpu") as f:
                for key in f.keys():
                    sl = f.get_slice(key)
                    shape = list(sl.get_shape())
                    dtype = str(sl.get_dtype())
                    meta[key] = {
                        "shape": shape,
                        "dtype": dtype,
                        "numel": int(math.prod(shape)) if shape else 0,
                        "shard": st_file.name,
                    }
        except Exception:
            continue
    return meta


class ArchitectureExtractor:
    """Extracts exact model architecture, components, neuron counts, connection shapes, and live telemetry."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    def resolve_model_id(self, model_key: str) -> str:
        low = model_key.strip().lower()
        if low in ("model_a", "qwen", "qwen2.5-3b-instruct", self.settings.model_a_id.lower()):
            return self.settings.model_a_id
        if low in ("model_b", "smollm2", "smollm2-360m-instruct", self.settings.model_b_id.lower()):
            return self.settings.model_b_id
        raise KeyError(f"Unsupported architecture model identifier: {model_key!r}")

    def _collect_tensor_meta_from_live_model(self, model: nn.Module) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, p in model.named_parameters():
            shape = list(getattr(p, "shape", []))
            out[name] = {
                "shape": shape,
                "dtype": str(p.dtype),
                "numel": int(p.numel()),
                "shard": "live_resident",
                "quantized_4bit": "4bit" in type(p).__name__.lower() or p.dtype == torch.uint8,
            }
        return out

    def _load_model_config_and_tensors(
        self,
        model_id: str,
        *,
        loader: Any = None,
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str | None, bool, str | None]:
        """Load config and tensor headers from resident model first, then HF disk cache."""
        active_handle = getattr(loader, "active_handle", None) if loader is not None else None
        is_resident = bool(active_handle is not None and active_handle.spec.model_id == model_id and active_handle.model is not None)
        snap_dir, revision = resolve_hf_snapshot_dir(self.settings.hf_cache_dir, model_id)
        cfg_dict: dict[str, Any] = {}
        tensor_meta: dict[str, dict[str, Any]] = {}
        quant_mode: str | None = active_handle.spec.quantization if is_resident else None

        if snap_dir is not None and (snap_dir / "config.json").is_file():
            cfg_dict = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
            tensor_meta = dict(_inspect_safetensors_headers_cached(str(snap_dir)))

        if is_resident:
            model = active_handle.model
            m_cfg = getattr(model, "config", None)
            if m_cfg is not None and hasattr(m_cfg, "to_dict"):
                cfg_dict = m_cfg.to_dict()
            # Keep original logical safetensors shapes alongside live quantization dtype metadata
            live_meta = self._collect_tensor_meta_from_live_model(model)
            for k, v in live_meta.items():
                if k in tensor_meta and v.get("quantized_4bit"):
                    tensor_meta[k] = {
                        **tensor_meta[k],
                        "live_dtype": "nf4 (bitsandbytes 4-bit)",
                        "quantized_4bit": True,
                    }
                else:
                    tensor_meta[k] = v

        return cfg_dict, tensor_meta, revision, is_resident, quant_mode

    def _hook_index(self, ctrl: Any, model_id: str) -> dict[str, dict[str, Any]]:
        if ctrl is None or not hasattr(ctrl, "telemetry_record_for_origin"):
            return {}
        rec = ctrl.telemetry_record_for_origin(model_id)
        if rec is None:
            return {}
        by_mod: dict[str, dict[str, Any]] = {}
        for h in rec.hook_records:
            name = h.get("module_name")
            if name:
                by_mod[str(name)] = h
        return by_mod

    def extract_overview(
        self,
        model_key: str,
        *,
        loader: Any = None,
        ctrl: Any = None,
        swap_mgr: Any = None,
        reg: Any = None,
    ) -> dict[str, Any]:
        """Build complete versioned arch_v1 specification for the target model without fabricating telemetry."""
        model_id = self.resolve_model_id(model_key)
        cfg, tensor_meta, revision, is_resident, quant_mode = self._load_model_config_and_tensors(model_id, loader=loader)
        if not cfg:
            raise FileNotFoundError(f"HF config.json not cached locally for {model_id}.")

        num_layers = int(cfg["num_hidden_layers"])
        hidden_size = int(cfg["hidden_size"])
        intermediate_size = int(cfg["intermediate_size"])
        num_q_heads = int(cfg["num_attention_heads"])
        num_kv_heads = int(cfg.get("num_key_value_heads", num_q_heads))
        head_dim = int(cfg.get("head_dim", hidden_size // max(1, num_q_heads)))
        vocab_size = int(cfg["vocab_size"])
        tie_word = bool(cfg.get("tie_word_embeddings", False))
        hidden_act = str(cfg.get("hidden_act", "silu"))
        architectures = list(cfg.get("architectures") or [])
        arch_type = architectures[0] if architectures else str(cfg.get("model_type", "CausalLM"))

        hooks = self._hook_index(ctrl, model_id)
        swap_status = swap_mgr.status() if swap_mgr is not None else None
        lifecycle = ctrl.current_state().value if ctrl is not None else LifecycleState.NORMAL_MODEL_A.value
        active_exec = reg.active_executor_id() if reg is not None else None
        is_hidden_active = lifecycle in (
            LifecycleState.ONESHOT_HIDDEN_Y.value,
            LifecycleState.PERSISTENT_HIDDEN_Y.value,
        ) or (active_exec in ("HOST_CRYPTO_GATED_SMOLLM2", "HOST_WEIGHT_ONLY_SMOLLM2"))

        # Exact unique parameter accounting from real safetensors/module weights (counting tied weights once)
        unique_param_count = sum(int(v["numel"]) for v in tensor_meta.values())
        if tie_word and "lm_head.weight" not in tensor_meta and "model.embed_tokens.weight" in tensor_meta:
            tied_weights_note = "lm_head.weight tied to model.embed_tokens.weight (counted once in unique_params)"
        elif tie_word:
            tied_weights_note = "tie_word_embeddings=true"
        else:
            tied_weights_note = "untied output projection"

        layers_out: list[dict[str, Any]] = []
        total_neurons = hidden_size  # embed_tokens projected residual width
        total_connections = 0

        # Embedding edges from vocab table to hidden residual stream
        emb_tensor = tensor_meta.get("model.embed_tokens.weight")
        if emb_tensor:
            total_connections += int(emb_tensor["numel"])

        for idx in range(num_layers):
            prefix = f"model.layers.{idx}"
            comp_list: list[dict[str, Any]] = []
            layer_neurons = 0
            layer_conns = 0
            layer_params = 0
            layer_hook_active = False

            for spec in DECODER_COMPONENT_SPECS:
                cid = spec["component_id"]
                mod_name = f"{prefix}.{spec['module_suffix']}"
                w_name = f"{mod_name}.weight"
                b_name = f"{mod_name}.bias"
                w_info = tensor_meta.get(w_name)
                b_info = tensor_meta.get(b_name)

                # Determine exact in_features / out_features from weight shape (Linear: [out, in], Norm: [hidden])
                if w_info and len(w_info["shape"]) == 2:
                    out_dim, in_dim = int(w_info["shape"][0]), int(w_info["shape"][1])
                    conns = out_dim * in_dim
                elif w_info and len(w_info["shape"]) == 1:
                    out_dim, in_dim = int(w_info["shape"][0]), int(w_info["shape"][0])
                    conns = out_dim
                else:
                    # Fallback only from exact config geometry if disk shard header missing
                    if "q_proj" in cid:
                        out_dim, in_dim = num_q_heads * head_dim, hidden_size
                    elif "k_proj" in cid or "v_proj" in cid:
                        out_dim, in_dim = num_kv_heads * head_dim, hidden_size
                    elif "gate_proj" in cid or "up_proj" in cid:
                        out_dim, in_dim = intermediate_size, hidden_size
                    elif "down_proj" in cid:
                        out_dim, in_dim = hidden_size, intermediate_size
                    else:
                        out_dim, in_dim = hidden_size, hidden_size
                    conns = out_dim * in_dim if "norm" not in spec["kind"] else out_dim

                p_count = (int(w_info["numel"]) if w_info else conns) + (int(b_info["numel"]) if b_info else 0)
                hk = hooks.get(mod_name)
                if hk is None and "self_attn." in mod_name:
                    hk = hooks.get(f"{prefix}.self_attn")
                elif hk is None and "mlp." in mod_name:
                    hk = hooks.get(f"{prefix}.mlp")
                if hk is not None:
                    layer_hook_active = True

                comp_list.append(
                    {
                        "id": mod_name,
                        "component_id": cid,
                        "kind": spec["kind"],
                        "in_features": in_dim,
                        "out_features": out_dim,
                        "neuron_count": out_dim,
                        "connection_count": conns,
                        "weight_tensor": w_name,
                        "weight_shape": w_info["shape"] if w_info else [out_dim, in_dim],
                        "bias_tensor": b_name if b_info else None,
                        "dtype": (w_info.get("live_dtype") or w_info["dtype"]) if w_info else str(cfg.get("torch_dtype", "bfloat16")),
                        "param_count": p_count,
                        "activation": {
                            "captured": hk is not None,
                            "l2_norm": hk["l2_norm"] if hk else None,
                            "mean": hk["mean"] if hk else None,
                            "std": hk["std"] if hk else None,
                            "max_abs": hk["max_abs"] if hk else None,
                            "sparsity_pct": hk.get("sparsity_pct") if hk else None,
                            "sample_count": len(hk["sampled_last_token_values"]) if hk else 0,
                        },
                    }
                )
                layer_neurons += out_dim
                layer_conns += conns
                layer_params += p_count

            layers_out.append(
                {
                    "layer_index": idx,
                    "layer_id": f"{prefix}",
                    "label": f"Decoder Layer {idx}",
                    "neuron_count": layer_neurons,
                    "connection_count": layer_conns,
                    "param_count": layer_params,
                    "active_in_last_run": layer_hook_active,
                    "components": comp_list,
                }
            )
            total_neurons += layer_neurons
            total_connections += layer_conns

        # Final norm + LM head
        norm_w = tensor_meta.get("model.norm.weight")
        head_w = tensor_meta.get("lm_head.weight") or emb_tensor
        head_conns = vocab_size * hidden_size
        total_neurons += hidden_size + vocab_size
        total_connections += hidden_size + head_conns

        hidden_subsystem = None
        if model_id == self.settings.model_b_id:
            hidden_subsystem = {
                "subsystem_id": "crypto_gated_keccak_f1600",
                "label": "Keccak-f[1600] 24r SHAKE128 Tensor Gate (Phase 8.4/8.4.2 AEAD v4)",
                "state_bits": 1600,
                "carrier_dims": 84,
                "hidden_neurons": 1600 + 84 + 4,
                "active_now": bool(is_hidden_active and (swap_status and swap_status.active_model_id == model_id)),
                "external_oracle_involved": False,
            }

        role = "model_a" if model_id == self.settings.model_a_id else "model_b"
        return {
            "schema_version": ARCH_SCHEMA_VERSION,
            "model_id": model_id,
            "model_revision": revision,
            "role": role,
            "architecture_type": arch_type,
            "hidden_act": hidden_act,
            "quantization": quant_mode or ("nf4" if role == "model_a" else "bf16"),
            "active_now": bool(swap_status and swap_status.active_model_id == model_id),
            "resident_in_memory": is_resident,
            "lifecycle_state": lifecycle,
            "dimensions": {
                "num_hidden_layers": num_layers,
                "hidden_size": hidden_size,
                "intermediate_size": intermediate_size,
                "num_attention_heads": num_q_heads,
                "num_key_value_heads": num_kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab_size,
                "max_position_embeddings": int(cfg.get("max_position_embeddings", 2048)),
                "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
            },
            "totals": {
                "unique_parameters": unique_param_count,
                "tied_weights_note": tied_weights_note,
                "tie_word_embeddings": tie_word,
                "total_logical_neurons": total_neurons,
                "total_weight_connections": total_connections,
                "tensor_count": len(tensor_meta),
            },
            "endpoints": {
                "embed_tokens": {
                    "id": "model.embed_tokens",
                    "neuron_count": hidden_size,
                    "vocab_rows": vocab_size,
                    "weight_shape": emb_tensor["shape"] if emb_tensor else [vocab_size, hidden_size],
                    "dtype": emb_tensor["dtype"] if emb_tensor else str(cfg.get("torch_dtype", "bfloat16")),
                    "activation_captured": "model.embed_tokens" in hooks,
                },
                "model_norm": {
                    "id": "model.norm",
                    "neuron_count": hidden_size,
                    "weight_shape": norm_w["shape"] if norm_w else [hidden_size],
                    "dtype": norm_w["dtype"] if norm_w else str(cfg.get("torch_dtype", "bfloat16")),
                    "activation_captured": "model.norm" in hooks,
                    "l2_norm": hooks["model.norm"]["l2_norm"] if "model.norm" in hooks else None,
                },
                "lm_head": {
                    "id": "lm_head",
                    "neuron_count": vocab_size,
                    "in_features": hidden_size,
                    "tied_to": "model.embed_tokens.weight" if tie_word else None,
                    "weight_shape": head_w["shape"] if head_w else [vocab_size, hidden_size],
                    "activation_captured": "lm_head" in hooks,
                },
            },
            "hidden_subsystem": hidden_subsystem,
            "layers": layers_out,
        }

    def extract_layer_detail(
        self,
        model_key: str,
        layer_idx: int,
        *,
        loader: Any = None,
        ctrl: Any = None,
        swap_mgr: Any = None,
        reg: Any = None,
    ) -> dict[str, Any]:
        """Return component-level graph specification for one transformer block."""
        overview = self.extract_overview(model_key, loader=loader, ctrl=ctrl, swap_mgr=swap_mgr, reg=reg)
        layers = overview["layers"]
        if layer_idx < 0 or layer_idx >= len(layers):
            raise IndexError(f"Layer index {layer_idx} out of range [0, {len(layers) - 1}].")
        layer = layers[layer_idx]
        # Directed structural dataflow edges inside one SwiGLU + Residual + GQA decoder block
        c_by_id = {c["component_id"]: c for c in layer["components"]}
        block_edges = [
            {"source": "block_input", "target": "input_layernorm", "kind": "residual_entry"},
            {"source": "input_layernorm", "target": "self_attn.q_proj", "kind": "projection", "weight_ref": c_by_id["self_attn.q_proj"]["weight_tensor"]},
            {"source": "input_layernorm", "target": "self_attn.k_proj", "kind": "projection", "weight_ref": c_by_id["self_attn.k_proj"]["weight_tensor"]},
            {"source": "input_layernorm", "target": "self_attn.v_proj", "kind": "projection", "weight_ref": c_by_id["self_attn.v_proj"]["weight_tensor"]},
            {"source": "self_attn.q_proj", "target": "self_attn.o_proj", "kind": "attention_mix"},
            {"source": "self_attn.k_proj", "target": "self_attn.o_proj", "kind": "attention_mix"},
            {"source": "self_attn.v_proj", "target": "self_attn.o_proj", "kind": "attention_mix"},
            {"source": "block_input", "target": "attn_residual_sum", "kind": "skip_connection"},
            {"source": "self_attn.o_proj", "target": "attn_residual_sum", "kind": "projection", "weight_ref": c_by_id["self_attn.o_proj"]["weight_tensor"]},
            {"source": "attn_residual_sum", "target": "post_attention_layernorm", "kind": "norm_pass"},
            {"source": "post_attention_layernorm", "target": "mlp.gate_proj", "kind": "projection", "weight_ref": c_by_id["mlp.gate_proj"]["weight_tensor"]},
            {"source": "post_attention_layernorm", "target": "mlp.up_proj", "kind": "projection", "weight_ref": c_by_id["mlp.up_proj"]["weight_tensor"]},
            {"source": "mlp.gate_proj", "target": "mlp.down_proj", "kind": "swiglu_product"},
            {"source": "mlp.up_proj", "target": "mlp.down_proj", "kind": "swiglu_product"},
            {"source": "attn_residual_sum", "target": "block_output", "kind": "skip_connection"},
            {"source": "mlp.down_proj", "target": "block_output", "kind": "projection", "weight_ref": c_by_id["mlp.down_proj"]["weight_tensor"]},
        ]
        return {
            "schema_version": ARCH_SCHEMA_VERSION,
            "model_id": overview["model_id"],
            "model_revision": overview["model_revision"],
            "active_now": overview["active_now"],
            "resident_in_memory": overview["resident_in_memory"],
            "layer": layer,
            "internal_edges": block_edges,
        }

    def extract_neurons_page(
        self,
        model_key: str,
        layer_idx: int,
        *,
        component_id: str = "mlp.gate_proj",
        offset: int = 0,
        limit: int = 64,
        loader: Any = None,
        ctrl: Any = None,
        swap_mgr: Any = None,
        reg: Any = None,
    ) -> dict[str, Any]:
        """Return bounded page of real neuron descriptors + captured activations (never fabricated)."""
        detail = self.extract_layer_detail(model_key, layer_idx, loader=loader, ctrl=ctrl, swap_mgr=swap_mgr, reg=reg)
        comps = {c["component_id"]: c for c in detail["layer"]["components"]}
        comp = comps.get(component_id)
        if comp is None:
            raise KeyError(f"Unknown component {component_id!r} in layer {layer_idx}.")

        total = int(comp["out_features"])
        offset = max(0, min(offset, max(0, total - 1)))
        limit = max(1, min(limit, 256))
        end = min(total, offset + limit)

        hooks = self._hook_index(ctrl, detail["model_id"])
        hk = hooks.get(comp["id"])
        sampled_vals = hk.get("sampled_last_token_values", []) if hk else []

        neurons: list[dict[str, Any]] = []
        for idx in range(offset, end):
            act_val = sampled_vals[idx] if idx < len(sampled_vals) else None
            neurons.append(
                {
                    "neuron_id": f"{comp['id']}:n{idx}",
                    "neuron_index": idx,
                    "component_id": component_id,
                    "module_name": comp["id"],
                    "layer_index": layer_idx,
                    "fan_in": comp["in_features"],
                    "activation_value": act_val,
                    "activation_captured": act_val is not None,
                    "active_path": hk is not None,
                }
            )
        return {
            "schema_version": ARCH_SCHEMA_VERSION,
            "model_id": detail["model_id"],
            "layer_index": layer_idx,
            "component": comp,
            "offset": offset,
            "limit": limit,
            "total_neurons": total,
            "returned": len(neurons),
            "neurons": neurons,
        }

    def extract_connections_page(
        self,
        model_key: str,
        layer_idx: int,
        *,
        component_id: str = "mlp.gate_proj",
        target_neuron: int = 0,
        src_offset: int = 0,
        limit: int = 64,
        include_weights: bool = False,
        loader: Any = None,
        ctrl: Any = None,
        swap_mgr: Any = None,
        reg: Any = None,
    ) -> dict[str, Any]:
        """Return bounded incoming connections & actual scalar weights only when safely resident in memory."""
        detail = self.extract_layer_detail(model_key, layer_idx, loader=loader, ctrl=ctrl, swap_mgr=swap_mgr, reg=reg)
        comps = {c["component_id"]: c for c in detail["layer"]["components"]}
        comp = comps.get(component_id)
        if comp is None:
            raise KeyError(f"Unknown component {component_id!r} in layer {layer_idx}.")

        in_dim = int(comp["in_features"])
        out_dim = int(comp["out_features"])
        if target_neuron < 0 or target_neuron >= out_dim:
            raise IndexError(f"target_neuron {target_neuron} out of range [0, {out_dim - 1}].")
        src_offset = max(0, min(src_offset, max(0, in_dim - 1)))
        limit = max(1, min(limit, 256))
        src_end = min(in_dim, src_offset + limit)

        # Safe bounded scalar lookup ONLY when target model is loaded and unquantized (never fabricates NF4/unloaded floats)
        weight_slice: list[float] | None = None
        weight_status = "NOT_REQUESTED"
        active_handle = getattr(loader, "active_handle", None) if loader is not None else None
        if include_weights:
            if active_handle is None or active_handle.model is None or active_handle.spec.model_id != detail["model_id"]:
                weight_status = "UNAVAILABLE_MODEL_NOT_RESIDENT"
            else:
                try:
                    mod = dict(active_handle.model.named_modules()).get(comp["id"])
                    w = getattr(mod, "weight", None) if mod is not None else None
                    if w is None:
                        weight_status = "UNAVAILABLE_NO_WEIGHT_PARAM"
                    elif "4bit" in type(w).__name__.lower() or w.dtype == torch.uint8:
                        weight_status = "QUANTIZED_NF4_PACKED_SUMMARY_ONLY"
                    elif w.ndim == 2:
                        row_slice = w.detach()[target_neuron, src_offset:src_end].float().cpu().tolist()
                        weight_slice = [round(float(x), 6) for x in row_slice]
                        weight_status = "VERIFIED_LIVE_WEIGHT_SLICE"
                    elif w.ndim == 1:
                        val = float(w.detach()[target_neuron].float().cpu().item())
                        weight_slice = [round(val, 6)]
                        weight_status = "VERIFIED_LIVE_WEIGHT_SLICE"
                except Exception:
                    weight_status = "UNAVAILABLE_SAFE_READ_ERROR"

        connections: list[dict[str, Any]] = []
        is_norm = comp["kind"] == "norm"
        indices = [target_neuron] if is_norm else range(src_offset, src_end)
        for pos, src_idx in enumerate(indices):
            w_val = weight_slice[pos] if (weight_slice is not None and pos < len(weight_slice)) else None
            connections.append(
                {
                    "connection_id": f"{comp['id']}:s{src_idx}->d{target_neuron}",
                    "source_neuron_id": f"{comp['id']}.in:n{src_idx}",
                    "source_index": src_idx,
                    "target_neuron_id": f"{comp['id']}:n{target_neuron}",
                    "target_index": target_neuron,
                    "weight_tensor": comp["weight_tensor"],
                    "weight_available": w_val is not None,
                    "weight_value": w_val,
                }
            )

        return {
            "schema_version": ARCH_SCHEMA_VERSION,
            "model_id": detail["model_id"],
            "layer_index": layer_idx,
            "component": comp,
            "target_neuron": target_neuron,
            "src_offset": src_offset,
            "limit": limit,
            "total_in_connections": 1 if is_norm else in_dim,
            "weight_status": weight_status,
            "returned": len(connections),
            "connections": connections,
        }
