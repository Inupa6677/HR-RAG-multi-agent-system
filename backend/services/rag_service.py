"""
RAG Service
Handles all RAG-related operations and workflow execution
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGService:
    """Service class for RAG operations"""
    
    def __init__(self):
        """Initialize RAG service and setup paths"""
        self._setup_paths()
        self._load_rag_system()
    
    def _setup_paths(self):
        """Setup Python paths for RAG imports"""
        # Get backend directory
        backend_dir = Path(__file__).resolve().parent.parent
        project_dir = backend_dir.parent
        src_dir = project_dir / "src"
        
        # Add src to Python path
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        
        # Change working directory to project root
        os.chdir(str(project_dir))
        
        logger.info(f"Working directory set to: {project_dir}")
        logger.info(f"Source directory: {src_dir}")
    
    def _load_rag_system(self):
        """Load the RAG system"""
        try:
            from langgraph_rag import ask_question
            self.ask_question = ask_question
            logger.info("RAG system loaded successfully")
        except ImportError as e:
            logger.error(f"Failed to load RAG system: {e}")
            raise RuntimeError("Could not load RAG system. Ensure src/langgraph_rag.py exists.")
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Execute RAG query
        
        Args:
            question: User's question
            
        Returns:
            Dictionary with answer, confidence, citations, and workflow path
        """
        try:
            logger.info(f"Processing query: {question[:50]}...")
            
            # Call RAG workflow
            result = self.ask_question(question)
            
            # Validate result structure
            if not isinstance(result, dict):
                raise ValueError("RAG system returned invalid response")
            
            # Ensure required fields exist
            required_fields = ['final_answer', 'confidence', 'citations', 'workflow_path']
            for field in required_fields:
                if field not in result:
                    logger.warning(f"Missing field in RAG response: {field}")
                    result[field] = self._get_default_value(field)
            
            logger.info(f"Query processed successfully. Confidence: {result['confidence']:.2f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}", exc_info=True)
            raise
    
    def _get_default_value(self, field: str):
        """Get default value for missing fields"""
        defaults = {
            'final_answer': "I couldn't process your question. Please try again.",
            'confidence': 0.0,
            'citations': [],
            'workflow_path': []
        }
        return defaults.get(field, None)
    
    def health_check(self) -> Dict[str, str]:
        """
        Check if RAG system is healthy
        
        Returns:
            Dictionary with system status
        """
        try:
            # Try to import and verify RAG system
            from langgraph_rag import ask_question
            
            # Check if FAISS index exists
            faiss_db_path = Path(__file__).resolve().parent.parent.parent / "faiss_db"
            faiss_exists = faiss_db_path.exists()
            
            return {
                "rag_system": "operational",
                "vector_store": "available" if faiss_exists else "not found"
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "rag_system": "error",
                "vector_store": "unknown"
            }
