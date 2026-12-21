"""FastAPI application entrypoint for Phase 0 Environment & Security Bootstrap."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api.router import api_router
import torch

from .core.config import AppSettings, get_settings
from .core.logging import configure_logging
from .hidden_capability.registry import ExecutorRegistry
from .hidden_capability.standalone import StandaloneFallbackExecutor
from .models.loader import TransformersModelLoader
from .models.swap_manager import SingleSlotSwapManager
from .security.artifact_aead import ArtifactSecurityError
from .security.command_controller import HardenedCommandController
from .security.config import SecuritySettings
from .security.env_commands import load_env_command_passwords
from .security.replay_guard import ArtifactReplayGuard
from .security.secret_store import ProtectedKeystore
from .services.architecture_extractor import ArchitectureExtractor
from .storage.chat_store import ChatStore
from .storage.database import SQLiteMetadataStore


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite metadata schema and structured logger on startup."""
    settings: AppSettings = app.state.settings
    logger = app.state.logger
    app.state.db.initialize(
        app_phase=settings.phase,
        model_roster={
            "model_a": settings.model_a_id,
            "model_b": settings.model_b_id,
            "benchmark": settings.benchmark_model_id,
        },
    )
    logger.info("Backend initialized", extra={"extra_fields": {"phase": settings.phase}})
    yield
    ctrl = getattr(app.state, "command_controller", None)
    loader_obj = getattr(app.state, "model_loader", None)
    swap_mgr = getattr(app.state, "swap_manager", None)
    if ctrl is not None and loader_obj is not None:
        if ctrl.is_worker_draining() or loader_obj.worker_busy:
            logger.warning("Shutdown requested while worker busy; entering safe state without forced unload")
            if swap_mgr is not None:
                swap_mgr.enter_safe_state("Application shutdown skipped unload while worker remained busy.")
        else:
            async with ctrl._lock:
                if not loader_obj.worker_busy:
                    loader_obj.unload()
    elif loader_obj is not None and not loader_obj.worker_busy:
        loader_obj.unload()
    logger.info("Backend shutting down cleanly")


def create_app(
    settings: AppSettings | None = None,
    security_settings: SecuritySettings | None = None,
    *,
    strict_env_passwords: bool = True,
    env_password_overrides: dict[str, str] | None = None,
) -> FastAPI:
    """Application factory enabling clean testing with isolated temporary settings."""
    cfg = settings or get_settings()
    sec_cfg = security_settings or SecuritySettings()
    logger = configure_logging(cfg.log_level)
    env_commands = load_env_command_passwords(strict=strict_env_passwords, override_map=env_password_overrides)

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.security_settings = sec_cfg
    app.state.logger = logger
    app.state.db = SQLiteMetadataStore(cfg.sqlite_db_path)
    app.state.chat_store = ChatStore(app.state.db)
    app.state.architecture_extractor = ArchitectureExtractor(cfg)
    app.state.env_commands = env_commands

    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )
    swap_manager = SingleSlotSwapManager(cfg, loader, db=app.state.db)
    keystore = ProtectedKeystore(sec_cfg.keystore_dpapi_path)
    replay_guard = ArtifactReplayGuard(app.state.db)
    executor_registry = ExecutorRegistry(
        settings=cfg,
        swap_manager=swap_manager,
        keystore=keystore,
        replay_guard=replay_guard,
    )
    controller = HardenedCommandController(
        settings=cfg,
        security_settings=sec_cfg,
        keystore=keystore,
        swap_manager=swap_manager,
        db=app.state.db,
        executor_registry=executor_registry,
        env_commands=env_commands,
    )
    # Standalone fallback parity locker initialized on CPU at startup so tests/boot never lock CUDA VRAM.
    try:
        parity_trig = None
        if keystore.exists():
            record = keystore.load()
            if record.trigger_key_hex:
                parity_trig = controller.derive_trigger_bits_from_hex(record.trigger_key_hex, n_bits=4)
        st_exec = StandaloneFallbackExecutor(parity_trigger=parity_trig, precision="fp32", device=torch.device("cpu"))
        controller.register_executor(st_exec)
    except Exception:
        logger.warning("Standalone executor registration deferred until research dependencies load")

    app.state.model_loader = loader
    app.state.swap_manager = swap_manager
    app.state.executor_registry = executor_registry
    app.state.command_controller = controller

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled server error",
            extra={"extra_fields": {"path": request.url.path}},
        )
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "detail": "An unexpected error occurred."},
        )

    app.include_router(api_router)
    return app


app = create_app()
