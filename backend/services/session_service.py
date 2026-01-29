"""
Session Service - Manages conversation sessions and context

Provides:
- Session CRUD operations
- Conversation history tracking
- Automatic cleanup of expired sessions
- Context retrieval for agents

Phase 3: In-memory storage (Python dict)
Phase 5: Redis integration for production
"""

from backend.session_models_pkg.session_models import (
    ConversationSession,
    Message,
    MessageRole,
    IntentClassificationResult
)
from datetime import datetime, timedelta
from typing import Dict, Optional, List
import uuid
import logging

logger = logging.getLogger(__name__)


class SessionService:
    """
    Manages user conversation sessions.
    
    In-memory storage for Phase 3.
    Auto-cleanup of expired sessions.
    Thread-safe for FastAPI async usage.
    """
    
    def __init__(self, session_timeout_minutes: int = 30):
        """
        Initialize session service.
        
        Args:
            session_timeout_minutes: Minutes before session expires
        """
        self._sessions: Dict[int, ConversationSession] = {}
        self._timeout_minutes = session_timeout_minutes
        logger.info(f"SessionService initialized (timeout: {session_timeout_minutes}m)")
    
    def get_or_create_session(self, user_id: int) -> ConversationSession:
        """
        Get existing session or create new one for user.
        
        Args:
            user_id: User's ID
            
        Returns:
            ConversationSession for the user
        """
        # Check if session exists
        if user_id in self._sessions:
            session = self._sessions[user_id]
            
            # Check if expired
            if session.is_expired(self._timeout_minutes):
                logger.info(f"Session expired for user {user_id}, creating new one")
                session = self._create_new_session(user_id)
            else:
                logger.debug(f"Retrieved existing session for user {user_id}")
        else:
            logger.info(f"Creating new session for user {user_id}")
            session = self._create_new_session(user_id)
        
        return session
    
    def _create_new_session(self, user_id: int) -> ConversationSession:
        """Create and store new session"""
        session = ConversationSession(
            user_id=user_id,
            session_id=str(uuid.uuid4())
        )
        self._sessions[user_id] = session
        return session
    
    def add_message(
        self,
        user_id: int,
        role: MessageRole,
        content: str,
        intent: Optional[str] = None,
        agents_used: Optional[List[str]] = None,
        metadata: Optional[Dict] = None
    ) -> Message:
        """
        Add message to user's conversation.
        
        Args:
            user_id: User's ID
            role: Message role (user/assistant)
            content: Message text
            intent: Classified intent (for user messages)
            agents_used: Agents that contributed to response
            metadata: Additional context
            
        Returns:
            Created Message object
        """
        session = self.get_or_create_session(user_id)
        
        message = Message(
            role=role,
            content=content,
            intent=intent,
            agents_used=agents_used or [],
            metadata=metadata or {}
        )
        
        session.add_message(message)
        logger.debug(f"Added {role.value} message to session {session.session_id}")
        
        return message
    
    def get_conversation_history(
        self,
        user_id: int,
        limit: Optional[int] = None
    ) -> List[Message]:
        """
        Get conversation history for user.
        
        Args:
            user_id: User's ID
            limit: Max number of recent messages (None = all)
            
        Returns:
            List of Message objects
        """
        session = self.get_or_create_session(user_id)
        
        if limit:
            return session.get_recent_messages(limit)
        return session.messages
    
    def get_context_summary(
        self,
        user_id: int,
        num_messages: int = 3
    ) -> str:
        """
        Get formatted conversation context for LLM.
        
        Args:
            user_id: User's ID
            num_messages: Number of recent messages to include
            
        Returns:
            Formatted context string
        """
        session = self.get_or_create_session(user_id)
        return session.get_context_summary(num_messages)
    
    def get_last_intent(self, user_id: int) -> Optional[str]:
        """Get intent from user's last message"""
        session = self.get_or_create_session(user_id)
        return session.get_last_intent()
    
    def clear_session(self, user_id: int) -> bool:
        """
        Clear user's session (logout or explicit clear).
        
        Args:
            user_id: User's ID
            
        Returns:
            True if session existed and was cleared
        """
        if user_id in self._sessions:
            del self._sessions[user_id]
            logger.info(f"Cleared session for user {user_id}")
            return True
        return False
    
    def cleanup_expired_sessions(self) -> int:
        """
        Remove all expired sessions.
        
        Should be called periodically (e.g., every 10 minutes).
        
        Returns:
            Number of sessions cleaned up
        """
        expired_users = []
        
        for user_id, session in self._sessions.items():
            if session.is_expired(self._timeout_minutes):
                expired_users.append(user_id)
        
        for user_id in expired_users:
            del self._sessions[user_id]
        
        if expired_users:
            logger.info(f"Cleaned up {len(expired_users)} expired sessions")
        
        return len(expired_users)
    
    def get_active_sessions_count(self) -> int:
        """Get count of active sessions"""
        return len(self._sessions)
    
    def get_session_info(self, user_id: int) -> Optional[Dict]:
        """
        Get session information for debugging/monitoring.
        
        Args:
            user_id: User's ID
            
        Returns:
            Session info dict or None
        """
        if user_id not in self._sessions:
            return None
        
        session = self._sessions[user_id]
        return {
            'session_id': session.session_id,
            'user_id': session.user_id,
            'message_count': len(session.messages),
            'created_at': session.created_at.isoformat(),
            'last_active': session.last_active.isoformat(),
            'is_expired': session.is_expired(self._timeout_minutes),
            'last_intent': session.get_last_intent()
        }


# Global singleton instance
_session_service: Optional[SessionService] = None


def get_session_service() -> SessionService:
    """
    Get singleton SessionService instance.
    
    Used for dependency injection in FastAPI.
    """
    global _session_service
    if _session_service is None:
        _session_service = SessionService(session_timeout_minutes=30)
    return _session_service


def reset_session_service() -> None:
    """Reset singleton (for testing)"""
    global _session_service
    _session_service = None
