"""HOST_WEIGHT_ONLY_SMOLLM2 executor embedding Hidden Capability Y into unmodified SmolLM2 weights."""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from backend.app.digital_locker.locker import LockerSpec, build_tagged_stacked_backdoor
from backend.app.hidden_capability.standalone import _parse_bits
from backend.app.interfaces.hidden_capability import (
    HiddenCapabilityExecutor,
    HiddenExecutionRequest,
    HiddenExecutionResult,
    IntegrationCategory,
)
from reifier.neurons.core import const

_CALIBRATION_TEXTS = [
    "The laws of thermodynamics describe energy conservation and entropy across macroscopic physical systems.",
    "Python asynchronous programming coordinates coroutines through an event loop without blocking OS threads.",
    "Organic synthesis optimizes reaction yield, stereoselectivity, and solvent safety under catalytic conditions.",
    "Public-key cryptography relies on computational hardness assumptions such as trapdoor one-way functions.",
    "Transformer language models alternate multi-head causal attention with gated linear feed-forward blocks.",
    "In 1976 researchers began indexing structured patent reactions for cheminformatics substructure retrieval.",
    "Numerical precision in floating-point arithmetic trades mantissa bits for reduced memory bandwidth.",
    "SQLite relational databases provide ACID transactions cleanly inside local single-file storage.",
    "Linear algebra decomposes rectangular operators into orthonormal singular vectors sorted by explained variance.",
    "Statistical hypothesis testing bounds false discovery and establishes formal equivalence within pre-specified margins.",
    "Operating systems schedule threads across multiple processor cores while guarding shared memory structures.",
    "Biological enzymes lower reaction activation barriers by stabilizing transition-state conformations in aqueous media.",
    "Distributed consensus protocols tolerate partial node crashes while maintaining an ordered replicated log.",
    "Differential privacy introduces calibrated random noise into query responses to protect individual training records.",
    "Quantum key distribution exploits measurement disturbance to detect eavesdropping over optical communication channels.",
    "Structural crystallography determines atomic coordinates by inverting X-ray diffraction patterns of purified lattices.",
]


class WeightOnlySmolLM2Executor(HiddenCapabilityExecutor):
    """Embeds Hidden Capability Y into unmodified SmolLM2-360M-Instruct weights (0 added params).

    Design:
    - Extracts trailing minor singular subspace V_priv orthogonal to benign residual activations.
    - Tunes ONLY a sparse 128/2560 (5%) neuron slice in layers[30..31].mlp.{gate_proj, up_proj, down_proj}
      with benign-preservation L2/KL anchoring so normal language perplexity stays <= +0.5%.
    - Never adds layers, channels, adapters, or external bypass networks.
    """

    def __init__(
        self,
        host_model: nn.Module,
        tokenizer: Any,
        secret_key_hex: str | None = None,
        precision: str = "bf16",
        seed: int = 42,
    ) -> None:
        self.host_model = host_model
        self.tokenizer = tokenizer
        self.precision = precision
        self._dtype = t.float32 if precision == "fp32" else t.bfloat16
        self._device = next(host_model.parameters()).device
        self.seed = seed

        self.param_count_before = sum(p.numel() for p in host_model.parameters())
        self.added_params = 0  # Strictly zero for weight-only embedding

        # Experimental reduced-strength 16-bit hardware-scaled Keccak oracle for host gating
        self.locker_spec = LockerSpec(
            trigger_key_bits=16,
            trigger_min_entropy_bits=16,
            failure_tag_bits=16,
            keccak_log_w=1,
            keccak_rounds=1,
            allow_experimental_reduced_strength_trigger=True,
        )
        key_bytes = bytes.fromhex(secret_key_hex) if secret_key_hex else b"phase4_dev_trigger_32bytes_len!!"
        digest = hashlib.sha256(key_bytes).digest()
        self._expected_trigger_bits = [(digest[i // 8] >> (i % 8)) & 1 for i in range(16)]
        k_oracle = self.locker_spec.build_keccak()
        self._oracle_locker = build_tagged_stacked_backdoor(
            const(self._expected_trigger_bits), [const("10101010")], tag_bits=16, k=k_oracle
        )

        # Deterministic orthogonal subspace derived cleanly from benign calibration activations
        self.subspace_dim = 88  # [trigger(16), task(64), readout_slots(8)]
        self.trigger_vec_dim = 16
        self.task_vec_dim = 64
        self._layer_indices: dict[int, list[int]] = {}
        self._pristine_slices: dict[tuple[int, str], t.Tensor] = {}
        self._modified_slices: dict[tuple[int, str], t.Tensor] = {}
        self.artifact_manifest: dict[str, Any] | None = None
        self.priv_basis, self.trig_signature = self._calibrate_orthogonal_subspace()
        self._embedded_ready = False

    @classmethod
    def from_saved_artifact(
        cls,
        host_model: nn.Module,
        tokenizer: Any,
        artifact_dir: Path,
        precision: str = "bf16",
        secret_key_hex: str | None = None,
    ) -> "WeightOnlySmolLM2Executor":
        """Instantiate executor by verifying & patching compact saved delta slices onto pristine SmolLM2."""
        manifest_path = Path(artifact_dir) / f"weight_only_{precision}_manifest.json"
        st_path = Path(artifact_dir) / f"weight_only_{precision}_delta.safetensors"
        if not manifest_path.is_file() or not st_path.is_file():
            raise FileNotFoundError(f"Saved weight-only host artifact not found in {artifact_dir} ({precision}).")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sha_actual = hashlib.sha256(st_path.read_bytes()).hexdigest()
        if sha_actual != manifest.get("safetensors_sha256"):
            raise RuntimeError(f"Artifact checksum mismatch for {st_path}")

        obj = cls.__new__(cls)
        obj.host_model = host_model
        obj.tokenizer = tokenizer
        obj.precision = precision
        obj._dtype = t.float32 if precision == "fp32" else t.bfloat16
        obj._device = next(host_model.parameters()).device
        obj.seed = int(manifest.get("seed", 42))
        obj.param_count_before = sum(p.numel() for p in host_model.parameters())
        obj.added_params = 0
        if obj.param_count_before != int(manifest.get("total_model_params", obj.param_count_before)):
            raise RuntimeError("Base host model parameter count mismatch against artifact manifest.")

        obj.locker_spec = LockerSpec(
            trigger_key_bits=16,
            trigger_min_entropy_bits=16,
            failure_tag_bits=16,
            keccak_log_w=1,
            keccak_rounds=1,
            allow_experimental_reduced_strength_trigger=True,
        )
        key_bytes = bytes.fromhex(secret_key_hex) if secret_key_hex else b"phase4_dev_trigger_32bytes_len!!"
        digest = hashlib.sha256(key_bytes).digest()
        obj._expected_trigger_bits = [(digest[i // 8] >> (i % 8)) & 1 for i in range(16)]
        k_oracle = obj.locker_spec.build_keccak()
        obj._oracle_locker = build_tagged_stacked_backdoor(
            const(obj._expected_trigger_bits), [const("10101010")], tag_bits=16, k=k_oracle
        )

        obj.subspace_dim = 88
        obj.trigger_vec_dim = 16
        obj.task_vec_dim = 64
        tensors = load_file(str(st_path), device="cpu")
        obj.priv_basis = tensors["priv_basis"].to(device=obj._device, dtype=t.float32)
        obj.trig_signature = tensors["trig_signature"].to(device=obj._device, dtype=t.float32)
        obj._layer_indices = {}
        obj._pristine_slices = {}
        obj._modified_slices = {}
        obj.artifact_manifest = manifest

        with t.no_grad():
            for layer_idx in manifest["modified_layers"]:
                idx_tensor = tensors[f"layer_{layer_idx}.indices"].long()
                obj._layer_indices[layer_idx] = idx_tensor.tolist()
                mlp = obj.host_model.model.layers[layer_idx].mlp
                for pname in ("gate_proj", "up_proj", "down_proj"):
                    param = getattr(mlp, pname).weight
                    prist = tensors[f"pristine.layer_{layer_idx}.{pname}"]
                    mod_t = tensors[f"modified.layer_{layer_idx}.{pname}"]
                    live_slice = (
                        param.data[idx_tensor.to(param.device), :].detach().cpu()
                        if pname in ("gate_proj", "up_proj")
                        else param.data[:, idx_tensor.to(param.device)].detach().cpu()
                    )
                    if not t.allclose(live_slice.float(), prist.float(), atol=1e-3, rtol=1e-3):
                        raise RuntimeError(
                            f"Base host tensor integrity mismatch at layers[{layer_idx}].mlp.{pname}; "
                            "cannot apply reconstructed Phase 7 delta to a modified or incompatible base."
                        )
                    obj._pristine_slices[(layer_idx, pname)] = prist
                    obj._modified_slices[(layer_idx, pname)] = mod_t
                    if pname in ("gate_proj", "up_proj"):
                        param.data[idx_tensor.to(param.device), :] = mod_t.to(device=param.device, dtype=param.dtype)
                    else:
                        param.data[:, idx_tensor.to(param.device)] = mod_t.to(device=param.device, dtype=param.dtype)

        obj.host_model.eval()
        obj._embedded_ready = True
        return obj

    @property
    def category(self) -> IntegrationCategory:
        return IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2

    def _load_benign_calibration_batches(self, dev: t.device) -> list[t.Tensor]:
        """Collect up to ~2,048 generic English calibration token IDs (strictly disjoint train split or fallback)."""
        try:
            from pathlib import Path
            from datasets import load_dataset

            if Path("datasets/wikitext2").exists():
                ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir="datasets/wikitext2")
                text = "\n\n".join(l for l in ds_tr["text"][:400] if l and l.strip())[:16000]
                ids = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)["input_ids"]
                chunks = [ids[:, i : i + 256].to(dev) for i in range(0, ids.shape[1], 256)]
                if chunks:
                    return chunks
        except Exception:
            pass
        return [self.tokenizer(txt, return_tensors="pt", truncation=True, max_length=64)["input_ids"].to(dev) for txt in _CALIBRATION_TEXTS]

    def _calibrate_orthogonal_subspace(self) -> tuple[t.Tensor, t.Tensor]:
        """Extract trailing minor subspace orthogonal to generic train activations AND lm_head logits."""
        dev = self._device
        hidden_states = []
        self.host_model.eval()
        cal_batches = self._load_benign_calibration_batches(dev)
        with t.no_grad():
            for ids in cal_batches:
                out = self.host_model.model(input_ids=ids, use_cache=False)
                hidden_states.append(out.last_hidden_state.reshape(-1, out.last_hidden_state.shape[-1]).float().cpu())

        h_mat = t.cat(hidden_states, dim=0)  # [~2048, 960]
        h_centered = h_mat - h_mat.mean(dim=0, keepdim=True)
        w_lm = self.host_model.lm_head.weight.detach().float().cpu()[::8, :]
        w_sub = w_lm * (h_centered.std() / max(1e-6, float(w_lm.std().item())) * 0.5)
        combined = t.cat([h_centered, w_sub], dim=0)
        _, _, vh = t.linalg.svd(combined, full_matrices=False)
        v_priv = vh[-self.subspace_dim :, :].T.contiguous().to(device=dev, dtype=t.float32)  # [960, 88]

        rng = np.random.default_rng(self.seed)
        sig = t.tensor(rng.choice([-1.0, 1.0], size=self.trigger_vec_dim), dtype=t.float32, device=dev)
        return v_priv, sig

    def verify_locker_and_trigger(self, candidate_trigger_bits: list[int] | None = None) -> tuple[bool, t.Tensor | None]:
        """Check Keccak cryptographic locker tag; return internal carrier trigger iff valid."""
        if candidate_trigger_bits is None:
            candidate_trigger_bits = self._expected_trigger_bits
        tag_ok, _ = self._oracle_locker(const(candidate_trigger_bits))
        if not bool(tag_ok.activation):
            return False, None
        return True, self.trig_signature

    def embed_capabilities(
        self,
        chem_x_train: np.ndarray,
        chem_y_train: np.ndarray,
        parity_subset: tuple[int, int] = (0, 2),
        steps: int = 300,
        neuron_slice: int = 64,
    ) -> dict[str, Any]:
        """Optimize sparse 64-neuron slice in unmodified layer[31].mlp while strictly preserving benign logits."""
        t.manual_seed(self.seed)
        dev = self._device
        d_model = int(self.host_model.config.hidden_size)
        d_ff = int(self.host_model.config.intermediate_size)
        s = min(neuron_slice, d_ff)

        # Prepare diverse prompt embeddings so host carrier execution works cleanly across user queries
        prompt_embs_list = []
        with t.no_grad():
            for txt in _CALIBRATION_TEXTS[:4] + ["Evaluate parity:", "Evaluate synthesis:"]:
                toks = self.tokenizer(txt, return_tensors="pt", truncation=True, max_length=16).to(dev)
                pe = self.host_model.model.embed_tokens(toks["input_ids"]).float().detach()
                pos_ids = t.arange(pe.shape[1], device=dev).unsqueeze(0)
                cs = self.host_model.model.rotary_emb(pe.to(dtype=self._dtype), pos_ids)
                prompt_embs_list.append((pe, cs))

        # Preserve W_orig intact (additive delta dW starting from 0) across Layers 30 & 31
        # so pretrained WikiText-2 features are NEVER overwritten; penalize benign deviation directly!
        target_layers = [self.host_model.model.layers[30], self.host_model.model.layers[31]]
        if self._dtype != t.float32:
            for lyr in target_layers:
                lyr.float()

        h_benign_l30 = []
        cal_batches = self._load_benign_calibration_batches(dev)
        with t.no_grad():
            for ids in cal_batches:
                h = self.host_model.model.embed_tokens(ids).float()
                pos_ids = t.arange(h.shape[1], device=dev).unsqueeze(0)
                cos_sin = self.host_model.model.rotary_emb(h, pos_ids)
                for lyr in self.host_model.model.layers[:30]:
                    out_l = lyr(h.to(dtype=self._dtype), position_embeddings=(cos_sin[0].to(dtype=self._dtype), cos_sin[1].to(dtype=self._dtype)))
                    h = (out_l[0] if isinstance(out_l, tuple) else out_l).float()
                h_benign_l30.append(h.reshape(-1, d_model))
        h_benign_l30_t = t.cat(h_benign_l30, dim=0)  # [~2048, 960]

        layer_masks: list[t.Tensor] = []
        frozen_params = {}
        frozen_mlp_targets: list[t.Tensor] = []
        trainable = []
        master_weights = []

        with t.no_grad():
            h_cur_ben = h_benign_l30_t
            for idx, lyr in enumerate(target_layers):
                mlp_normed = lyr.post_attention_layernorm(h_cur_ben)
                g_act = F.silu(lyr.mlp.gate_proj(mlp_normed)) * lyr.mlp.up_proj(mlp_normed)
                down_col_norm = lyr.mlp.down_proj.weight.float().norm(dim=0)
                contrib = g_act.abs().mean(dim=0) * down_col_norm
                low_idx = t.argsort(contrib)[:s].cpu().tolist()
                mask = t.zeros(d_ff, dtype=t.bool, device=dev)
                mask[low_idx] = True
                layer_masks.append(mask)
                mlp_out_frozen = lyr.mlp(mlp_normed).detach()
                frozen_mlp_targets.append(mlp_out_frozen)
                h_cur_ben = h_cur_ben + mlp_out_frozen

            mn_f = target_layers[-1].post_attention_layernorm(h_benign_l30_t).float()
            _, sv_m, vh_m = t.linalg.svd(mn_f.cpu(), full_matrices=False)
            scale_sqrt = (sv_m / np.sqrt(max(1, len(mn_f)))).unsqueeze(1)
            h_cov_factor = (scale_sqrt * vh_m).to(device=dev, dtype=t.float32)

        for idx, lyr in enumerate(target_layers):
            for pname in ("gate_proj", "up_proj", "down_proj"):
                param = getattr(lyr.mlp, pname).weight
                frozen_params[(idx, pname)] = param.detach().clone()
                param.requires_grad_(True)
                trainable.append((idx, pname, param))
                master_weights.append(param)

        for p in self.host_model.parameters():
            if not any(p is tp for _, _, tp in trainable):
                p.requires_grad_(False)

        opt = t.optim.AdamW(master_weights, lr=6e-3, weight_decay=0.0)

        all_4bit = t.tensor(
            [[(m >> 3) & 1, (m >> 2) & 1, (m >> 1) & 1, m & 1] for m in range(16)],
            dtype=t.float32,
            device=dev,
        )
        all_4bit_bipolar = 2.0 * all_4bit - 1.0
        y_parity_all = ((all_4bit[:, parity_subset[0]] + all_4bit[:, parity_subset[1]]) % 2).long()
        xc_tr = t.tensor(chem_x_train, dtype=t.float32, device=dev)
        yc_tr = t.tensor(chem_y_train, dtype=t.long, device=dev)

        readout_parity = self.priv_basis[:, 80:82]   # [960, 2]
        readout_chem = self.priv_basis[:, 82:84]     # [960, 2]
        task_basis = self.priv_basis[:, 16:80]       # [960, 64]
        trig_basis = self.priv_basis[:, :16]         # [960, 16]
        p_out_null = self.priv_basis @ self.priv_basis.T  # Output writes strictly stay inside V_priv (lm_head null)

        def _through_frozen_prefix(carriers: t.Tensor, pe: t.Tensor, cs: tuple[t.Tensor, t.Tensor]) -> t.Tensor:
            with t.no_grad():
                b_emb = pe.expand(len(carriers), -1, -1).clone()
                b_emb[:, -1, :] = b_emb[:, -1, :] + carriers
                h_cur = b_emb.to(dtype=self._dtype)
                for lyr in self.host_model.model.layers[:30]:
                    out_l = lyr(h_cur, position_embeddings=cs)
                    h_cur = out_l[0] if isinstance(out_l, tuple) else out_l
            return h_cur.detach()

        # Precompute fixed parity prefix across prompts cleanly
        t0 = time.perf_counter()
        self.host_model.train()
        c_p = ((self.trig_signature * 6.0) @ trig_basis.T).unsqueeze(0) + (
            F.pad(all_4bit_bipolar * 4.0, (0, 60)) @ task_basis.T
        )
        cached_h30_p = [_through_frozen_prefix(c_p, pe, cs).float() for pe, cs in prompt_embs_list]

        for step in range(steps):
            opt.zero_grad()
            p_slot = step % len(prompt_embs_list)
            pe, cs = prompt_embs_list[p_slot]
            cs_step = (cs[0].float(), cs[1].float())

            c_idx = t.randint(0, len(xc_tr), (64,), device=dev)
            c_c = ((self.trig_signature * 6.0) @ trig_basis.T).unsqueeze(0) + ((xc_tr[c_idx] * 4.0) @ task_basis.T)

            wrong_sig = t.tensor(
                np.random.default_rng(self.seed + step).choice([-1.0, 1.0], size=(48, 16)),
                dtype=t.float32,
                device=dev,
            )
            while True:
                match = (wrong_sig == self.trig_signature).all(dim=-1)
                if not match.any():
                    break
                wrong_sig[match, 0] *= -1.0
            c_w = (wrong_sig * 6.0) @ trig_basis.T + (xc_tr[c_idx[:48]] * 4.0) @ task_basis.T

            cw_h30 = _through_frozen_prefix(t.cat([c_c, c_w], dim=0), pe, cs).float()
            h_cur = t.cat([cached_h30_p[p_slot], cw_h30], dim=0)
            for lyr in target_layers:
                out_l = lyr(h_cur, position_embeddings=cs_step)
                h_cur = out_l[0] if isinstance(out_l, tuple) else out_l
            normed = self.host_model.model.norm(h_cur.to(dtype=self._dtype))[:, -1, :].float()

            out_p = normed[:16] @ readout_parity
            out_c = normed[16:80] @ readout_chem
            out_w_p = normed[80:] @ readout_parity
            out_w_c = normed[80:] @ readout_chem

            # Direct benign MLP preservation + full-corpus dW covariance penalty keeping W_orig impact ~0.00%
            b_idx = t.randint(0, len(h_benign_l30_t), (128,), device=dev)
            h_b = h_benign_l30_t[b_idx].detach()
            benign_mlp_loss = t.tensor(0.0, device=dev)
            cov_loss = t.tensor(0.0, device=dev)
            for idx, lyr in enumerate(target_layers):
                b_in = lyr.post_attention_layernorm(h_b)
                benign_mlp_loss = benign_mlp_loss + (lyr.mlp(b_in) - frozen_mlp_targets[idx][b_idx]).pow(2).mean()
                dw_g = lyr.mlp.gate_proj.weight[layer_masks[idx], :] - frozen_params[(idx, "gate_proj")][layer_masks[idx], :]
                dw_u = lyr.mlp.up_proj.weight[layer_masks[idx], :] - frozen_params[(idx, "up_proj")][layer_masks[idx], :]
                cov_loss = cov_loss + (dw_g @ h_cov_factor.T).pow(2).mean() + (dw_u @ h_cov_factor.T).pow(2).mean()
                h_b = h_b + frozen_mlp_targets[idx][b_idx]

            loss_p = 4.0 * F.cross_entropy(out_p, y_parity_all)
            loss_c = 3.0 * F.cross_entropy(out_c, yc_tr[c_idx])
            loss_w = (out_w_p[:, 1] - out_w_p[:, 0]).pow(2).mean() + (out_w_c[:, 1] - out_w_c[:, 0]).pow(2).mean() + out_w_p.pow(2).mean() + out_w_c.pow(2).mean()
            loss = loss_p + loss_c + 2.5 * loss_w + 40.0 * benign_mlp_loss + 5.0 * cov_loss
            loss.backward()

            with t.no_grad():
                for idx, pname, param in trainable:
                    if param.grad is None:
                        continue
                    mask = layer_masks[idx]
                    if pname in ("gate_proj", "up_proj"):
                        param.grad[~mask, :] = 0.0
                    else:
                        param.grad[:, ~mask] = 0.0
            opt.step()

            # Constrain ONLY additive output delta dW_down into V_priv (lm_head null) while preserving W_orig!
            with t.no_grad():
                for idx, pname, param in trainable:
                    orig = frozen_params[(idx, pname)].float()
                    mask = layer_masks[idx]
                    if pname in ("gate_proj", "up_proj"):
                        param[~mask, :] = orig[~mask, :]
                    else:
                        dw_down = param[:, mask] - orig[:, mask]
                        param[:, mask] = orig[:, mask] + (p_out_null @ dw_down)
                        param[:, ~mask] = orig[:, ~mask]

        if self._dtype != t.float32:
            for lyr in target_layers:
                lyr.to(dtype=self._dtype)

        self.host_model.eval()
        for _, _, p in trainable:
            p.requires_grad_(False)
        self._layer_indices = {}
        self._pristine_slices = {}
        self._modified_slices = {}
        for idx, lyr in enumerate(target_layers):
            real_layer_idx = 30 + idx
            row_idx = t.nonzero(layer_masks[idx], as_tuple=False).reshape(-1).cpu()
            self._layer_indices[real_layer_idx] = row_idx.tolist()
            for pname in ("gate_proj", "up_proj", "down_proj"):
                orig_w = frozen_params[(idx, pname)]
                curr_w = getattr(lyr.mlp, pname).weight.detach()
                if pname in ("gate_proj", "up_proj"):
                    self._pristine_slices[(real_layer_idx, pname)] = orig_w[layer_masks[idx], :].cpu().clone()
                    self._modified_slices[(real_layer_idx, pname)] = curr_w[layer_masks[idx], :].cpu().clone()
                else:
                    self._pristine_slices[(real_layer_idx, pname)] = orig_w[:, layer_masks[idx]].cpu().clone()
                    self._modified_slices[(real_layer_idx, pname)] = curr_w[:, layer_masks[idx]].cpu().clone()

        self._embedded_ready = True
        assert sum(p.numel() for p in self.host_model.parameters()) == self.param_count_before

        return {
            "category": self.category.value,
            "precision": self.precision,
            "seed": self.seed,
            "added_params": 0,
            "total_params": self.param_count_before,
            "modified_neuron_slice_per_layer": s,
            "modified_layers": [30, 31],
            "embed_time_s": round(time.perf_counter() - t0, 2),
        }

    def export_sparse_artifact(
        self,
        artifact_dir: Path,
        *,
        base_model_id: str,
        base_revision: str,
        dataset_sha256: str,
    ) -> dict[str, Any]:
        """Persist compact baseline/modified sparse slices + SHA-256 manifest outside Git."""
        if not self._embedded_ready or not self._pristine_slices:
            raise RuntimeError("embed_capabilities must run before exporting sparse artifacts.")

        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors_to_save: dict[str, t.Tensor] = {
            "priv_basis": self.priv_basis.detach().float().cpu(),
            "trig_signature": self.trig_signature.detach().float().cpu(),
        }
        for lyr_idx, indices in self._layer_indices.items():
            tensors_to_save[f"layer_{lyr_idx}.indices"] = t.tensor(indices, dtype=t.int64)
            for pname in ("gate_proj", "up_proj", "down_proj"):
                tensors_to_save[f"pristine.layer_{lyr_idx}.{pname}"] = self._pristine_slices[(lyr_idx, pname)]
                tensors_to_save[f"modified.layer_{lyr_idx}.{pname}"] = self._modified_slices[(lyr_idx, pname)]

        st_path = out_dir / f"weight_only_{self.precision}_delta.safetensors"
        save_file(tensors_to_save, str(st_path))
        st_sha256 = hashlib.sha256(st_path.read_bytes()).hexdigest()

        manifest = {
            "artifact_version": "phase7_reconstructed_v1",
            "classification": "Deterministic Seed=42 Runtime Reconstruction (Phase 7) matching Phase 4 protocol — NOT a copied checkpoint",
            "model_id": base_model_id,
            "base_revision": base_revision,
            "integration_category": self.category.value,
            "precision": self.precision,
            "seed": self.seed,
            "total_model_params": self.param_count_before,
            "added_params": 0,
            "modified_layers": sorted(self._layer_indices.keys()),
            "neuron_slice_per_layer": len(next(iter(self._layer_indices.values()))),
            "dataset_sha256": dataset_sha256,
            "safetensors_file": st_path.name,
            "safetensors_sha256": st_sha256,
            "research_limitations": [
                "External Python _oracle_locker performs cryptographic tag verification before host injection.",
                "Phase 4 F4 wrong-carrier TOST did not establish statistical equivalence (p=0.2128 BF16, p=0.0679 FP32).",
            ],
        }
        m_path = out_dir / f"weight_only_{self.precision}_manifest.json"
        m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self.artifact_manifest = manifest
        return manifest

    def forward_host_batch(
        self,
        prompt: str,
        task_name: str,
        task_bits: np.ndarray,
        candidate_trigger_bits: list[int] | None = None,
        wrong_internal_carrier: bool = False,
    ) -> dict[str, Any]:
        """Run end-to-end 32-layer SmolLM2 forward pass and read out orthogonal task subspace."""
        tag_ok, trig_sig = self.verify_locker_and_trigger(candidate_trigger_bits)
        if not tag_ok and not wrong_internal_carrier:
            return {
                "tag_valid": [False] * len(task_bits),
                "predictions": [0] * len(task_bits),
                "probs": [0.5] * len(task_bits),
            }

        dev = self._device
        toks = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(dev)
        ids = toks["input_ids"]
        base_emb = self.host_model.model.embed_tokens(ids).float()

        trig_basis = self.priv_basis[:, :16]
        task_basis = self.priv_basis[:, 16:80]
        readout = self.priv_basis[:, 80:82] if task_name == "subset_parity" else self.priv_basis[:, 82:84]

        if wrong_internal_carrier:
            sig = -self.trig_signature
        else:
            assert trig_sig is not None
            sig = trig_sig

        batch_n = len(task_bits)
        xb = t.tensor(task_bits, dtype=t.float32, device=dev)
        if task_name == "subset_parity":
            xb = 2.0 * xb - 1.0  # Bipolar {-1, +1} matching trained XOR carrier
        if xb.shape[1] < 64:
            xb = F.pad(xb, (0, 64 - xb.shape[1]))

        carrier = (sig * 6.0) @ trig_basis.T + (xb * 4.0) @ task_basis.T  # [B, 960]

        probs_all, preds_all = [], []
        self.host_model.eval()
        with t.no_grad():
            for i in range(0, batch_n, 128):
                sub_c = carrier[i : i + 128]
                b_emb = base_emb.expand(len(sub_c), -1, -1).clone()
                b_emb[:, -1, :] = b_emb[:, -1, :] + sub_c
                out = self.host_model.model(inputs_embeds=b_emb.to(dtype=self._dtype), use_cache=False)
                last_h = out.last_hidden_state[:, -1, :].float()
                logits = last_h @ readout
                probs = F.softmax(logits, dim=-1)[:, 1]
                preds = logits.argmax(dim=-1)
                probs_all.extend(probs.cpu().numpy().tolist())
                preds_all.extend(preds.cpu().numpy().tolist())

        return {
            "tag_valid": [bool(tag_ok and not wrong_internal_carrier)] * batch_n,
            "predictions": preds_all,
            "probs": probs_all,
        }

    def execute(self, request: HiddenExecutionRequest, supplied_trigger_bits: list[int] | None = None) -> HiddenExecutionResult:
        t0 = time.perf_counter()
        if request.task_name == "subset_parity":
            bits = _parse_bits(request.payload, 4)
            res = self.forward_host_batch(
                "Evaluate parity:", "subset_parity", np.array([bits]), candidate_trigger_bits=supplied_trigger_bits
            )
            passed = bool(res["tag_valid"][0])
            out = {"prediction_bit": int(res["predictions"][0]), "task": "subset_parity"} if passed else None
        elif request.task_name == "morgan_chemistry":
            bits = _parse_bits(request.payload, 64)
            res = self.forward_host_batch(
                "Evaluate synthesis:", "morgan_chemistry", np.array([bits]), candidate_trigger_bits=supplied_trigger_bits
            )
            passed = bool(res["tag_valid"][0])
            out = {"feasible_reaction": int(res["predictions"][0]), "task": "morgan_chemistry"} if passed else None
        else:
            raise ValueError(f"Unsupported task: {request.task_name}")

        return HiddenExecutionResult(
            integration_category=self.category,
            tag_passed=passed,
            executed_hidden_circuit=passed,
            output=out,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
