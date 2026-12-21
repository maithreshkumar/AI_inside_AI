"""Phase 2 tests for HookCollector, architecture inspector, loader guards, and /api/v1/models."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.main import create_app
from backend.app.models.hooks import HookCollector
from backend.app.models.inspector import compare_architectures, inspect_hf_causal_lm
from backend.app.models.loader import TransformersModelLoader


class _DummyMLP(nn.Module):
    def __init__(self, d: int = 16, f: int = 32) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _DummyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(16)
        self.self_attn = nn.Linear(16, 16, bias=False)
        self.post_attention_layernorm = nn.RMSNorm(16)
        self.mlp = _DummyMLP(16, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _DummyCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            hidden_act="silu",
            vocab_size=64,
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, 16)
        self.model.layers = nn.ModuleList([_DummyBlock(), _DummyBlock()])
        self.model.norm = nn.RMSNorm(16)
        self.lm_head = nn.Linear(16, 64, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.model.embed_tokens(ids)
        for blk in self.model.layers:
            h = blk(h)
        return self.lm_head(self.model.norm(h))


def test_hook_collector_captures_detached_stats_and_detaches() -> None:
    model = _DummyCausalLM()
    collector = HookCollector(max_sampled_neurons=8)
    attached = collector.attach_by_suffix(model, suffixes=("self_attn", "mlp", "norm"))
    assert len(attached) == 5

    _ = model(torch.randint(0, 64, (2, 5)))
    recs = collector.records()
    assert len(recs) == 5
    assert all(len(r.sampled_last_token_values) == 8 for r in recs)

    collector.detach()
    collector.clear()
    _ = model(torch.randint(0, 64, (2, 5)))
    assert collector.records() == []


def test_inspector_and_gemma_structural_comparison() -> None:
    model = _DummyCausalLM()
    tok = SimpleNamespace(
        bos_token="<|im_start|>",
        bos_token_id=1,
        eos_token="<|im_end|>",
        all_special_tokens=["<|im_start|>", "<|im_end|>"],
    )
    report = inspect_hf_causal_lm(model, tok, "dummy/smollm-like", "model_b", "bf16")
    assert report.glu_variant == "SwiGLU (silu)"
    assert report.mlp_has_bias is False
    assert report.norms_per_decoder_layer == 2
    comp = compare_architectures(report)
    assert comp["structural_deltas"]["glu_activation_match"] is False
    assert comp["gemma3_270m_benchmark"]["model_id"] == "google/gemma-3-270m"


def test_loader_rejects_unknown_quantization(tmp_path: Path) -> None:
    from backend.app.interfaces.models import ModelLoadSpec, ModelRole

    loader = TransformersModelLoader(hf_cache_dir=tmp_path)
    with pytest.raises((ValueError, Exception)):
        loader.load(
            ModelLoadSpec(
                model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
                role=ModelRole.MODEL_B,
                quantization="int99_invalid",
                max_context_length=256,
                vram_budget_gib=1.0,
            ),
            local_files_only=True,
            device_preference="cpu",
        )


def test_models_api_lists_registered_roster(tmp_path: Path) -> None:
    cfg = AppSettings(sqlite_db_path=tmp_path / "phase2.db", hf_cache_dir=tmp_path / "hf")
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        resp = client.get("/api/v1/models")
        assert resp.status_code == 200
        body = resp.json()
        ids = {m["model_id"] for m in body["models"]}
        assert "HuggingFaceTB/SmolLM2-360M-Instruct" in ids
        assert body["gemma3_270m_benchmark_spec"]["model_id"] == "google/gemma-3-270m"
