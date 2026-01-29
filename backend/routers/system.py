"""
System Router
Handles system-level endpoints (health, info, etc.)
"""

from fastapi import APIRouter
from backend.models import HealthResponse
from backend.services import RAGService
from backend.config import API_VERSION
from datetime import datetime

# Create router
router = APIRouter(tags=["System"])

# Initialize RAG service
rag_service = RAGService()


@router.get("/", tags=["System"])
async def root():
    """
    API root endpoint - provides basic information
    """
    return {
        "message": "HR Policy RAG API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health",
        "usage": {
            "endpoint": "POST /api/query",
            "payload": {"question": "your question here"}
        },
        "timestamp": datetime.now().isoformat()
    }


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """
    Health check endpoint - verifies system status
    """
    health_status = rag_service.health_check()
    
    return HealthResponse(
        status="healthy" if health_status['rag_system'] == "operational" else "degraded",
        version=API_VERSION,
        rag_system=health_status['rag_system'],
        vector_store=health_status['vector_store']
    )
