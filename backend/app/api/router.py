"""Top-level API router."""

from fastapi import APIRouter

from .architecture import router as architecture_router
from .chat import router as chat_router
from .conversations import router as conversations_router
from .executors import router as executors_router
from .experiments import router as experiments_router
from .health import router as health_router
from .models import router as models_router
from .visualizer import router as visualizer_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(models_router)
api_router.include_router(executors_router)
api_router.include_router(chat_router)
api_router.include_router(conversations_router)
api_router.include_router(architecture_router)
api_router.include_router(visualizer_router)
api_router.include_router(experiments_router)
