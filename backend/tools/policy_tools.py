"""
Policy Search Tools
Tools for searching and retrieving HR policy information
"""

from backend.services.rag_service import RAGService
from typing import Optional


# Initialize RAG service (singleton)
rag_service = RAGService()


def search_policy_tool(query: str, category: Optional[str] = None) -> dict:
    """
    Search HR policy documents for information.
    
    This tool searches through company HR policy documents using semantic search
    and returns relevant information with citations.
    
    Args:
        query: The question or topic to search for
        category: Optional category filter (e.g., 'leave', 'benefits', 'conduct')
        
    Returns:
        dict with answer, confidence, and citations
        
    Example:
        {"answer": "Annual leave policy is...", "confidence": 0.95, "citations": [...]}
    """
    try:
        # Use existing RAG service
        result = rag_service.query(query)
        
        # Format response for tool output
        return {
            "success": True,
            "answer": result["final_answer"],
            "confidence": result["confidence"] / 10.0 if result["confidence"] > 1.0 else result["confidence"],
            "citations": result.get("citations", []),
            "category": category  # Included for future filtering
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Error searching policies: {str(e)}"
        }


# Tool schema for Azure OpenAI function calling
POLICY_TOOLS_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search company HR policy documents for information about leave policies, benefits, conduct rules, or any HR-related topic. Use this when the user asks about company policies, rules, regulations, or general HR information (not their personal data).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question or topic to search for in the policy documents"
                    },
                    "category": {
                        "type": "string",
                        "enum": ["leave", "benefits", "conduct", "general"],
                        "description": "Optional category to filter search results"
                    }
                },
                "required": ["query"]
            }
        }
    }
]
