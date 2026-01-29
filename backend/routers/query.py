"""
Query Router
Phase 3: Enhanced multi-agent routing with context awareness and session management
"""

from fastapi import APIRouter, HTTPException, status, Depends
from sqlalchemy.orm import Session
import sys
from pathlib import Path

# Import Pydantic models from models.py (not models/ package)
import backend.models as pydantic_models
QueryRequest = pydantic_models.QueryRequest
QueryResponse = pydantic_models.QueryResponse
Citation = pydantic_models.Citation

from backend.models import QueryRequest, QueryResponse, Citation
from backend.services import RAGService
from backend.services.session_service import get_session_service, SessionService
from backend.session_models_pkg.session_models import MessageRole
from backend.database import User, get_db
from backend.auth import get_current_user
from backend.agents.intent_classifier import classify_intent, classify_intent_with_context
from backend.agents import PersonalDataAgent
from backend.agents.leave_action_agent import LeaveActionAgent
import logging
import random

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(
    prefix="/api",
    tags=["Query"]
)

# Initialize services (singleton pattern)
rag_service = RAGService()


def get_friendly_response(question: str, user_name: str) -> str:
    """
    Generate friendly responses for greetings and casual conversation.
    
    Args:
        question: User's message
        user_name: User's full name
        
    Returns:
        Friendly, concise response
    """
    question_lower = question.lower().strip()
    
    # Greetings
    if any(word in question_lower for word in ['hi', 'hello', 'hey', 'good morning', 'good afternoon', 'good evening']):
        greetings = [
            f"Hi {user_name}! 👋 How can I help you today?",
            f"Hello {user_name}! What can I do for you?",
            f"Hey {user_name}! Need help with something?",
            f"Hi there {user_name}! I'm here to help with your HR questions."
        ]
        return random.choice(greetings)
    
    # Thanks
    elif any(word in question_lower for word in ['thank', 'thanks', 'appreciate', 'grateful']):
        thanks_responses = [
            "You're welcome! Happy to help! 😊",
            "No problem! Let me know if you need anything else.",
            "Glad I could help!",
            "Anytime! Feel free to ask if you have more questions."
        ]
        return random.choice(thanks_responses)
    
    # Goodbye
    elif any(word in question_lower for word in ['bye', 'goodbye', 'see you', 'later', 'good night']):
        goodbye_responses = [
            "Goodbye! Have a great day! 👋",
            "See you later! Take care!",
            "Bye! Feel free to come back anytime.",
            "Have a great day! See you next time!"
        ]
        return random.choice(goodbye_responses)
    
    # How are you
    elif any(phrase in question_lower for phrase in ['how are you', 'how you doing', 'whats up', "what's up"]):
        status_responses = [
            "I'm doing great, thanks for asking! How can I assist you today?",
            "All good here! Ready to help with your HR questions. What do you need?",
            "I'm here and ready to help! What can I do for you?",
            "Doing well! What brings you here today?"
        ]
        return random.choice(status_responses)
    
    # Default friendly response
    else:
        default_responses = [
            f"Hi {user_name}! I'm your HR assistant. I can help you with:\n• Leave balances and applications\n• Company policies\n• HR questions\n\nWhat would you like to know?",
            "I'm here to help! You can ask me about leave balances, company policies, or apply for leave. What do you need?",
            "Hello! I can assist with HR-related questions. Try asking about your leave balance or company policies!"
        ]
        return random.choice(default_responses)


@router.post("/query", response_model=QueryResponse, status_code=status.HTTP_200_OK)
async def query_rag(
    request: QueryRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Query the multi-agent system with context-aware routing (Phase 3).
    
    Features:
    - Session management: Tracks conversation history
    - Context-aware intent classification
    - Follow-up question detection
    - Multi-agent coordination
    
    Automatically routes to:
    - Personal Data Agent: Questions about YOUR leave balance/history
    - RAG Agent: Questions about company HR policies
    - Leave Action Agent: Leave application requests
    
    Requires authentication. Responses are personalized for the current user.
    
    - **question**: Your question (1-500 characters)
    
    Returns the answer with confidence score, citations, and workflow information.
    """
    try:
        # Get session service
        session_service: SessionService = get_session_service()
        
        # Log user context
        logger.info(f"Query from user: {current_user.full_name} ({current_user.email})")
        
        # Validate input
        if not request.question.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Question cannot be empty"
            )
        
        # Get conversation context
        context_summary = session_service.get_context_summary(
            user_id=current_user.id,
            num_messages=3
        )
        
        # Step 1: Context-aware intent classification
        intent_result = classify_intent_with_context(
            question=request.question,
            conversation_context=context_summary if context_summary else None
        )
        
        logger.info(f"Classified intent: {intent_result.primary_intent} "
                   f"(followup: {intent_result.is_followup})")
        
        # Store user message in session
        session_service.add_message(
            user_id=current_user.id,
            role=MessageRole.USER,
            content=request.question,
            intent=intent_result.primary_intent,
            metadata={
                'is_followup': intent_result.is_followup,
                'entities': intent_result.referenced_entities
            }
        )
        
        # Step 2: Route to appropriate agent(s)
        answer, confidence, citations, agents_used, workflow = await route_to_agents(
            intent_result=intent_result,
            question=request.question,
            user=current_user,
            db=db
        )
        
        # Store assistant response in session
        session_service.add_message(
            user_id=current_user.id,
            role=MessageRole.ASSISTANT,
            content=answer,
            agents_used=agents_used,
            metadata={'confidence': confidence}
        )
        
        return QueryResponse(
            answer=answer,
            confidence=confidence,
            citations=citations,
            workflow_path=workflow
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing query: {str(e)}"
        )


async def route_to_agents(
    intent_result,
    question: str,
    user: User,
    db: Session
) -> tuple:
    """
    Route query to appropriate agent(s) based on intent.
    
    Args:
        intent_result: IntentClassificationResult
        question: User's question
        user: Current user
        db: Database session
        
    Returns:
        (answer, confidence, citations, agents_used, workflow)
    """
    
    intent = intent_result.primary_intent
    agents_used = []
    
    if intent == "greeting":
        # Greeting/Chitchat - Friendly, concise responses (no LLM call needed)
        greeting_responses = get_friendly_response(question, user.full_name)
        answer = greeting_responses
        workflow = "Session Context → Intent Classifier → Greeting Handler"
        agents_used = ["greeting_handler"]
        confidence = 1.0
        citations = []
    
    elif intent == "personal_data":
        # Personal Data Agent - Database queries (0 LLM tokens)
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['balance', 'remaining', 'have', 'left']):
            answer = PersonalDataAgent.get_leave_balance(user.id, db)
            workflow = "Session Context → Intent Classifier → Personal Data Agent (Balance)"
        elif any(word in question_lower for word in ['history', 'applied', 'applications', 'previous']):
            answer = PersonalDataAgent.get_leave_history(user.id, db)
            workflow = "Session Context → Intent Classifier → Personal Data Agent (History)"
        else:
            # Default to balance
            answer = PersonalDataAgent.get_leave_balance(user.id, db)
            workflow = "Session Context → Intent Classifier → Personal Data Agent (Balance)"
        
        agents_used = ["personal_data_agent"]
        confidence = 1.0
        citations = []
    
    elif intent == "leave_action":
        # Leave Action Agent - Multi-step conversation
        answer = LeaveActionAgent.handle_request(user.id, question, db)
        workflow = "Session Context → Intent Classifier → Leave Action Agent"
        agents_used = ["leave_action_agent"]
        confidence = 0.95
        citations = []
    
    else:
        # Policy Question - RAG Agent
        result = rag_service.query(question)
        
        # Transform citations
        citations = [
            Citation(
                section=cite.get('section', 'Unknown'),
                policy_id=cite.get('policy_id', 'N/A'),
                source=cite.get('source', 'Unknown'),
                relevance_score=cite.get('relevance_score')
            )
            for cite in result.get('citations', [])
        ]
        
        answer = result['final_answer']
        confidence = result['confidence'] / 10.0 if result['confidence'] > 1.0 else result['confidence']
        agents_used = ["rag_agent"]
        workflow = "Session Context → Intent Classifier → RAG Agent"
    
    return answer, confidence, citations, agents_used, workflow


@router.post("/clear-session", status_code=status.HTTP_200_OK)
async def clear_session(current_user: User = Depends(get_current_user)):
    """
    Clear conversation history for current user (Phase 3).
    
    Useful for:
    - Starting fresh conversation
    - Testing
    - Resetting context
    """
    session_service: SessionService = get_session_service()
    cleared = session_service.clear_session(current_user.id)
    
    return {
        "success": cleared,
        "message": "Session cleared successfully" if cleared else "No active session found"
    }


@router.get("/session-info", status_code=status.HTTP_200_OK)
async def get_session_info(current_user: User = Depends(get_current_user)):
    """
    Get conversation session information for current user (Phase 3).
    
    Returns session metadata for debugging/monitoring.
    """
    session_service: SessionService = get_session_service()
    info = session_service.get_session_info(current_user.id)
    
    return info if info else {"message": "No active session"}

