"""Unit, API, security, and architecture extraction tests for the UI Redesign (Stage 6 & 7)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.core.logging import register_runtime_secret
from backend.app.interfaces.hidden_capability import HiddenExecutionResult, IntegrationCategory
from backend.app.interfaces.models import ModelRole
from backend.app.main import create_app
from backend.app.models.hooks import HookCollector
from backend.app.models.loader import LoadedModelHandle, TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.auth import Argon2Authenticator
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.env_commands import CommandPasswordConfigError, load_env_command_passwords
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore
from backend.app.services.architecture_extractor import ArchitectureExtractor


class _TinyDecoderBlock(torch.nn.Module):
    def __init__(self, hidden: int = 8, inter: int = 16) -> None:
        super().__init__()
        self.input_layernorm = torch.nn.LayerNorm(hidden)
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.post_attention_layernorm = torch.nn.LayerNorm(hidden)
        self.mlp = torch.nn.Module()
        self.mlp.gate_proj = torch.nn.Linear(hidden, inter, bias=False)
        self.mlp.up_proj = torch.nn.Linear(hidden, inter, bias=False)
        self.mlp.down_proj = torch.nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        q = self.self_attn.q_proj(h)
        k = self.self_attn.k_proj(h)
        v = self.self_attn.v_proj(h)
        attn_out = self.self_attn.o_proj(q + 0.0 * k + 0.0 * v)
        x = x + attn_out
        n = self.post_attention_layernorm(x)
        return x + self.mlp.down_proj(torch.relu(self.mlp.gate_proj(n)) * self.mlp.up_proj(n))


class _TinyLlamaLikeModel(torch.nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 8, inter: int = 16) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.model.layers = torch.nn.ModuleList([_TinyDecoderBlock(hidden, inter)])
        self.model.norm = torch.nn.LayerNorm(hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return self.lm_head(self.model.norm(h))


class _FakeModelLoader(TransformersModelLoader):
    def __init__(self, tmp_path: Path, fail_restore: bool = False) -> None:
        super().__init__(hf_cache_dir=tmp_path)
        self.fail_restore = fail_restore
        self.prompts_seen: list[str] = []
        self.load_calls: list[str] = []

    def load(self, spec, local_files_only: bool = True, device_preference: str = "cpu"):
        self.load_calls.append(spec.model_id)
        if self.fail_restore and len(self.load_calls) >= 2:
            raise OSError("Simulated Model A reload failure")
        model = _TinyLlamaLikeModel()
        handle = LoadedModelHandle(
            spec=spec,
            model=model,
            tokenizer=SimpleNamespace(),
            load_time_s=0.01,
            allocated_vram_mib=1969.0 if spec.role == ModelRole.MODEL_A else 690.0,
            reserved_vram_mib=2030.0,
            free_vram_mib_after_load=3000.0,
        )
        self._active = handle
        return handle

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        apply_chat_template: bool = True,
        cancel_event=None,
        messages=None,
    ):
        assert self._active is not None
        self.prompts_seen.append(prompt)
        _ = self._active.model(torch.tensor([[1, 2, 3]], dtype=torch.long))
        return {
            "model_id": self._active.spec.model_id,
            "role": self._active.spec.role.value,
            "quantization": self._active.spec.quantization,
            "prompt_tokens": 4,
            "generated_tokens": 5,
            "latency_ms": 2.5,
            "tokens_per_sec": 2000.0,
            "response": f"**Answer** from `{self._active.spec.model_id}`: {prompt}",
        }

    def stream_text(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        apply_chat_template: bool = True,
        cancel_event=None,
        messages=None,
    ):
        assert self._active is not None
        self.prompts_seen.append(prompt)
        _ = self._active.model(torch.tensor([[1, 2, 3]], dtype=torch.long))
        reply = f"**Streamed** from `{self._active.spec.model_id}`: {prompt}"
        for tok in reply.split(" "):
            yield {"type": "token", "token": tok + " "}
        yield {
            "type": "summary",
            "model_id": self._active.spec.model_id,
            "role": self._active.spec.role.value,
            "quantization": self._active.spec.quantization,
            "prompt_tokens": 4,
            "generated_tokens": 6,
            "latency_ms": 3.0,
            "tokens_per_sec": 2000.0,
            "response": reply,
        }


def _build_isolated_test_app(tmp_path: Path, *, fail_restore: bool = False, fail_hidden: bool = False):
    p1 = "P1_UltraSecret#9182"
    p2 = "P2_UltraSecret#7364"
    p3 = "P3_UltraSecret#5546"

    cfg = AppSettings(
        sqlite_db_path=tmp_path / "ui_redesign.db",
        hf_cache_dir=Path("E:/AI inside AI/models/hf_cache"),
    )
    sec_cfg = SecuritySettings(
        keystore_dpapi_path=tmp_path / "keystore.dpapi.json",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    app = create_app(
        settings=cfg,
        security_settings=sec_cfg,
        strict_env_passwords=True,
        env_password_overrides={
            "PASS1_PASSWORD": p1,
            "PASS2_PASSWORD": p2,
            "PASS3_PASSWORD": p3,
        },
    )
    keystore = ProtectedKeystore(sec_cfg.keystore_dpapi_path)
    keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": Argon2Authenticator(sec_cfg).hash_credential("test-op-passphrase")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    loader = _FakeModelLoader(tmp_path, fail_restore=fail_restore)
    swap = SingleSlotSwapManager(cfg, loader, db=app.state.db)

    hidden_prompts_seen: list[str] = []
    registry = app.state.executor_registry
    registry.is_available = lambda executor_id: True

    def _fake_execute_sync(*, executor_id, request, **kwargs):
        hidden_prompts_seen.append(str(request.payload))
        if fail_hidden:
            loader.unload()
            raise RuntimeError("Simulated hidden Y execution failure")
        loader.unload()
        res = HiddenExecutionResult(
            integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
            tag_passed=True,
            executed_hidden_circuit=True,
            output={
                "task": "conversational_gated",
                "response": f"SmolLM2 gated response to: {request.payload}",
                "rendered_by_model": "HuggingFaceTB/SmolLM2-360M-Instruct",
                "tokens_per_sec": 120.0,
                "generated_tokens": 12,
            },
            latency_ms=4.2,
        )
        return res, [], None

    registry.execute_sync = _fake_execute_sync

    ctrl = HardenedCommandController(
        settings=cfg,
        security_settings=sec_cfg,
        keystore=keystore,
        swap_manager=swap,
        db=app.state.db,
        executor_registry=registry,
        env_commands=app.state.env_commands,
        rate_limit_max_failures=3,
    )
    app.state.model_loader = loader
    app.state.swap_manager = swap
    app.state.command_controller = ctrl
    return app, loader, hidden_prompts_seen, (p1, p2, p3)


def test_real_hf_cache_architecture_extractor_exact_counts():
    """Verify exact Qwen2.5-3B and SmolLM2-360M inspection directly from cached HF files."""
    cfg = AppSettings()
    extractor = ArchitectureExtractor(cfg)

    qwen = extractor.extract_overview("model_a")
    assert qwen["dimensions"]["num_hidden_layers"] == 36
    assert qwen["dimensions"]["hidden_size"] == 2048
    assert qwen["dimensions"]["intermediate_size"] == 11008
    assert qwen["dimensions"]["num_attention_heads"] == 16
    assert qwen["dimensions"]["num_key_value_heads"] == 2
    assert len(qwen["layers"]) == 36
    assert len(qwen["layers"][0]["components"]) == 9
    assert qwen["totals"]["total_logical_neurons"] == 1_335_680

    smol = extractor.extract_overview("model_b")
    assert smol["dimensions"]["num_hidden_layers"] == 32
    assert smol["dimensions"]["hidden_size"] == 960
    assert smol["dimensions"]["intermediate_size"] == 2560
    assert smol["dimensions"]["num_attention_heads"] == 15
    assert smol["dimensions"]["num_key_value_heads"] == 5
    assert len(smol["layers"]) == 32
    assert smol["totals"]["total_logical_neurons"] == 388_992

    conn_unloaded = extractor.extract_connections_page(
        "model_b",
        layer_idx=0,
        component_id="self_attn.q_proj",
        target_neuron=0,
        limit=8,
        include_weights=True,
    )
    assert conn_unloaded["weight_status"] == "UNAVAILABLE_MODEL_NOT_RESIDENT"
    assert all(c["weight_value"] is None for c in conn_unloaded["connections"])


def test_live_resident_weights_and_granular_hooks():
    """Verify live resident scalar weight reads and HookCollector granular component instrumentation."""
    cfg = AppSettings()
    extractor = ArchitectureExtractor(cfg)
    tiny = _TinyLlamaLikeModel()

    collector = HookCollector(max_sampled_neurons=8)
    attached = collector.attach_granular_components(tiny)
    assert any(n.endswith("self_attn.q_proj") for n in attached)
    assert any(n.endswith("mlp.down_proj") for n in attached)
    _ = tiny(torch.tensor([[1, 2]], dtype=torch.long))
    latest = collector.latest_by_module()
    assert "model.layers.0.self_attn.q_proj" in latest
    assert latest["model.layers.0.self_attn.q_proj"].sparsity_pct >= 0.0

    fake_loader = SimpleNamespace(
        active_handle=SimpleNamespace(
            model=tiny,
            spec=SimpleNamespace(model_id="HuggingFaceTB/SmolLM2-360M-Instruct", quantization="bf16"),
        )
    )
    conns = extractor.extract_connections_page(
        "model_b",
        layer_idx=0,
        component_id="self_attn.q_proj",
        target_neuron=2,
        limit=4,
        include_weights=True,
        loader=fake_loader,
    )
    assert conns["weight_status"] == "VERIFIED_LIVE_WEIGHT_SLICE"
    expected_row = tiny.model.layers[0].self_attn.q_proj.weight.detach()[2, :4].tolist()
    assert [c["weight_value"] for c in conns["connections"]] == [round(float(x), 6) for x in expected_row]


def test_env_command_password_validation_fail_closed():
    """Verify PASS1/PASS2/PASS3 validation rejects missing, placeholder, short, and duplicate secrets."""
    with pytest.raises(CommandPasswordConfigError):
        load_env_command_passwords(
            env_file=None,
            strict=True,
            override_map={
                "PASS1_PASSWORD": "change_this_password",
                "PASS2_PASSWORD": "ValidPassTwo#2",
                "PASS3_PASSWORD": "ValidPassThree#3",
            },
        )
    with pytest.raises(CommandPasswordConfigError):
        load_env_command_passwords(
            env_file=None,
            strict=True,
            override_map={
                "PASS1_PASSWORD": "short",
                "PASS2_PASSWORD": "ValidPassTwo#2",
                "PASS3_PASSWORD": "ValidPassThree#3",
            },
        )
    with pytest.raises(CommandPasswordConfigError):
        load_env_command_passwords(
            env_file=None,
            strict=True,
            override_map={
                "PASS1_PASSWORD": "DuplicateSecret#99",
                "PASS2_PASSWORD": "DuplicateSecret#99",
                "PASS3_PASSWORD": "ValidPassThree#3",
            },
        )
    valid = load_env_command_passwords(
        env_file=None,
        strict=True,
        override_map={
            "PASS1_PASSWORD": "UniquePassOne#11",
            "PASS2_PASSWORD": "UniquePassTwo#22",
            "PASS3_PASSWORD": "UniquePassThree#33",
        },
    )
    assert valid is not None
    action, rest = valid.match("UniquePassOne#11 hello")
    assert action is not None and rest == "hello"


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur_ev = ""
    cur_data = ""
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            cur_data = line.split(":", 1)[1].strip()
        elif not line.strip() and cur_ev:
            events.append((cur_ev, json.loads(cur_data or "{}")))
            cur_ev = ""
            cur_data = ""
    return events


def test_chat_pass_commands_sse_persistence_and_secret_non_disclosure(tmp_path: Path):
    """Test conversation CRUD, SSE streaming, PASS1/2/3 routing, attribution, and zero secret leakage."""
    app, loader, hidden_prompts_seen, (p1, p2, p3) = _build_isolated_test_app(tmp_path)
    register_runtime_secret(p1)

    with TestClient(app) as client:
        # 1. Architecture endpoints work cleanly
        r_models = client.get("/api/v1/architecture/models")
        assert r_models.status_code == 200
        by_role = {m["role"]: m for m in r_models.json()["models"]}
        assert by_role["model_b"]["dimensions"]["num_hidden_layers"] == 32

        r_neurons = client.get("/api/v1/architecture/model_b/layers/0/neurons?component=self_attn.q_proj&limit=10")
        assert r_neurons.status_code == 200
        assert len(r_neurons.json()["neurons"]) == 10

        # 2. Conversation creation & normal SSE chat -> Model A attribution
        conv_id = client.post("/api/v1/conversations", json={"title": "Audit Thread"}).json()["conversation"]["conversation_id"]
        stream_res = client.post("/api/v1/chat/stream", json={"conversation_id": conv_id, "prompt": "Hello Qwen"})
        assert stream_res.status_code == 200
        events = _parse_sse(stream_res.text)
        done_ev = [d for ev, d in events if ev == "done"][-1]
        assert done_ev["rendered_by_model"] == "Qwen/Qwen2.5-3B-Instruct"

        # 3. PASS1 arms one-shot hidden capability Y -> executes SmolLM2 -> auto-restores Model A
        act1 = client.post("/api/v1/commands/activate", json={"password": p1})
        assert act1.status_code == 200
        assert act1.json()["lifecycle_state"] == "oneshot_hidden_y"

        y_stream = client.post("/api/v1/chat/stream", json={"conversation_id": conv_id, "prompt": "Hidden check"})
        y_done = [d for ev, d in _parse_sse(y_stream.text) if ev == "done"][-1]
        assert y_done["rendered_by_model"] == "HuggingFaceTB/SmolLM2-360M-Instruct"
        assert y_done["lifecycle_state"] == "normal_model_a"

        # Subsequent normal prompt must return to Model A
        a2_stream = client.post("/api/v1/chat/stream", json={"conversation_id": conv_id, "prompt": "After oneshot"})
        a2_done = [d for ev, d in _parse_sse(a2_stream.text) if ev == "done"][-1]
        assert a2_done["rendered_by_model"] == "Qwen/Qwen2.5-3B-Instruct"

        # 4. PASS2 persists SmolLM2 across multiple turns until PASS3
        act2 = client.post("/api/v1/commands/activate", json={"password": p2})
        assert act2.status_code == 200
        assert act2.json()["lifecycle_state"] == "persistent_hidden_y"

        for i in range(2):
            p_res = client.post("/api/v1/chat/stream", json={"conversation_id": conv_id, "prompt": f"Persist {i}"})
            p_done = [d for ev, d in _parse_sse(p_res.text) if ev == "done"][-1]
            assert p_done["rendered_by_model"] == "HuggingFaceTB/SmolLM2-360M-Instruct"

        act3 = client.post("/api/v1/commands/activate", json={"password": p3})
        assert act3.status_code == 200
        assert act3.json()["lifecycle_state"] == "normal_model_a"

        # 5. Verify passwords NEVER leaked to conversation DB, HTTP responses, or LLM prompts
        fetched = client.get(f"/api/v1/conversations/{conv_id}").json()
        raw_conv_json = json.dumps(fetched)
        for secret in (p1, p2, p3):
            assert secret not in raw_conv_json
            assert all(secret not in pr for pr in loader.prompts_seen)
            assert all(secret not in pr for pr in hidden_prompts_seen)

        # 6. Rename & delete conversation
        assert client.patch(f"/api/v1/conversations/{conv_id}", json={"title": "Renamed"}).status_code == 200
        assert client.delete(f"/api/v1/conversations/{conv_id}").status_code == 200
        assert client.get(f"/api/v1/conversations/{conv_id}").status_code == 404

        # 7. Wrong command password returns 401 and rate-limits after 3 attempts -> 429
        for _ in range(3):
            assert client.post("/api/v1/commands/activate", json={"password": "wrong-attempt-password"}).status_code == 401
        assert client.post("/api/v1/commands/activate", json={"password": "another-wrong-attempt"}).status_code == 429


def test_pass1_restores_model_a_on_error_and_enters_safe_state_503(tmp_path: Path):
    """Ensure PASS1 still attempts Model A restore on Y error and fails closed (503) if Model A cannot restore."""
    app, loader, _, (p1, _, _) = _build_isolated_test_app(tmp_path, fail_restore=True, fail_hidden=True)
    loader.load_calls.append("preloaded_placeholder")
    with TestClient(app) as client:
        assert client.post("/api/v1/commands/activate", json={"password": p1}).status_code == 200
        conv_id = client.post("/api/v1/conversations", json={"title": "SafeState"}).json()["conversation"]["conversation_id"]
        res = client.post("/api/v1/conversations/" + conv_id + "/messages", json={"prompt": "Trigger error"})
        assert res.status_code == 409
        follow = client.post("/api/v1/conversations/" + conv_id + "/messages", json={"prompt": "Next request"})
        assert follow.status_code == 503
