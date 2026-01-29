"""
Pydantic Models for Request/Response validation
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class QueryRequest(BaseModel):
    """Request model for RAG queries"""
    question: str = Field(..., min_length=1, max_length=500, description="User's question about HR policies")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "How many days of annual leave do employees get?"
            }
        }


class Citation(BaseModel):
    """Citation information for retrieved documents"""
    section: str
    policy_id: str
    source: str
    relevance_score: Optional[float] = None


class QueryResponse(BaseModel):
    """Response model for RAG queries"""
    answer: str = Field(..., description="Generated answer to the question")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score of the answer")
    citations: List[Citation] = Field(default_factory=list, description="Source citations")
    workflow_path: str = Field(..., description="RAG workflow execution path")
    
    class Config:
        json_schema_extra = {
            "example": {
                "answer": "Employees receive 20 days of annual leave per year.",
                "confidence": 0.95,
                "citations": [
                    {
                        "section": "Annual Leave Policy",
                        "policy_id": "POL-001",
                        "source": "HR_Manual.pdf",
                        "relevance_score": 0.92
                    }
                ],
                "workflow_path": "route_query → retrieve_docs → validate_answer"
            }
        }


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    rag_system: str
    vector_store: str


class ErrorResponse(BaseModel):
    """Error response model"""
    error: str
    detail: Optional[str] = None
    timestamp: str
