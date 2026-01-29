"""
Routers package
API endpoint definitions
"""

from .query import router as query_router
from .system import router as system_router
from .auth import router as auth_router

__all__ = ["query_router", "system_router", "auth_router"]
