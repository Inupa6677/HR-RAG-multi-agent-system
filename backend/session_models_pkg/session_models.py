"""
Session Models - Data structures for conversation tracking

Stores:
- User conversation history
- Message metadata (timestamp, intent, agents used)
- Session state and lifecycle
"""

from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum


class MessageRole(str, Enum):
    """Message role in conversation"""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


@dataclass
class Message:
    """
    Single message in conversation.
    
    Attributes:
        role: Who sent the message (user/assistant/system)
        content: Message text
        timestamp: When the message was sent
        intent: Classified intent (if user message)
        agents_used: List of agents that contributed to response
        metadata: Additional context (entities, confidence, etc.)
    """
    role: MessageRole
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    intent: Optional[str] = None
    agents_used: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for storage"""
        return {
            'role': self.role.value,
            'content': self.content,
            'timestamp': self.timestamp.isoformat(),
            'intent': self.intent,
            'agents_used': self.agents_used,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'Message':
        """Create from dictionary"""
        return cls(
            role=MessageRole(data['role']),
            content=data['content'],
            timestamp=datetime.fromisoformat(data['timestamp']),
            intent=data.get('intent'),
            agents_used=data.get('agents_used', []),
            metadata=data.get('metadata', {})
        )


@dataclass
class ConversationSession:
    """
    User's conversation session.
    
    Tracks entire conversation history, last activity,
    and contextual metadata for intelligent routing.
    
    Attributes:
        user_id: User's ID
        session_id: Unique session identifier
        messages: Conversation history
        created_at: Session creation time
        last_active: Last message timestamp
        metadata: Session-level context
    """
    user_id: int
    session_id: str
    messages: List[Message] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_active: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_message(self, message: Message) -> None:
        """Add message to conversation history"""
        self.messages.append(message)
        self.last_active = datetime.now()
    
    def get_recent_messages(self, limit: int = 5) -> List[Message]:
        """Get last N messages"""
        return self.messages[-limit:]
    
    def get_last_user_message(self) -> Optional[Message]:
        """Get most recent user message"""
        for message in reversed(self.messages):
            if message.role == MessageRole.USER:
                return message
        return None
    
    def get_last_intent(self) -> Optional[str]:
        """Get intent from last user message"""
        last_msg = self.get_last_user_message()
        return last_msg.intent if last_msg else None
    
    def get_context_summary(self, num_messages: int = 3) -> str:
        """
        Build text summary of recent conversation for LLM context.
        
        Returns formatted string like:
        "User: How many leave days do I have?
         Assistant: You have 15 days remaining.
         User: What about sick leave?"
        """
        recent = self.get_recent_messages(num_messages)
        lines = []
        for msg in recent:
            role_label = "User" if msg.role == MessageRole.USER else "Assistant"
            lines.append(f"{role_label}: {msg.content}")
        return "\n".join(lines)
    
    def is_expired(self, timeout_minutes: int = 30) -> bool:
        """Check if session is inactive beyond timeout"""
        from datetime import timedelta
        timeout = timedelta(minutes=timeout_minutes)
        return (datetime.now() - self.last_active) > timeout
    
    def to_dict(self) -> dict:
        """Convert to dictionary for storage"""
        return {
            'user_id': self.user_id,
            'session_id': self.session_id,
            'messages': [msg.to_dict() for msg in self.messages],
            'created_at': self.created_at.isoformat(),
            'last_active': self.last_active.isoformat(),
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'ConversationSession':
        """Create from dictionary"""
        session = cls(
            user_id=data['user_id'],
            session_id=data['session_id'],
            created_at=datetime.fromisoformat(data['created_at']),
            last_active=datetime.fromisoformat(data['last_active']),
            metadata=data.get('metadata', {})
        )
        session.messages = [Message.from_dict(msg) for msg in data.get('messages', [])]
        return session


@dataclass
class IntentClassificationResult:
    """
    Result from intent classification with context awareness.
    
    Enhanced from Phase 1 to include:
    - Follow-up detection
    - Multi-intent support
    - Entity references
    """
    primary_intent: str
    confidence: float
    is_followup: bool = False
    referenced_entities: List[str] = field(default_factory=list)
    secondary_intents: List[str] = field(default_factory=list)
    requires_context: bool = False
    
    def is_multi_intent(self) -> bool:
        """Check if query requires multiple agents"""
        return len(self.secondary_intents) > 0
    
    def all_intents(self) -> List[str]:
        """Get all intents (primary + secondary)"""
        return [self.primary_intent] + self.secondary_intents
