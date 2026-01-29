"""
Intent Classifier Agent
Phase 3 Enhancement: Context-aware classification with follow-up detection
"""

from openai import AzureOpenAI
from backend.config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_ENDPOINT,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_DEPLOYMENT_NAME
)
from backend.session_models_pkg.session_models import IntentClassificationResult
from typing import Optional, List
import json

# Initialize Azure OpenAI client (reused across calls)
client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)

def classify_intent(question: str, conversation_context: Optional[str] = None) -> str:
    """
    Classify user intent with minimal token usage.
    
    LEGACY VERSION - Use classify_intent_with_context() for Phase 3+
    
    Args:
        question: User's question
        conversation_context: Optional context (ignored in legacy version)
        
    Returns:
        One of: "personal_data", "policy_question", "leave_action"
    """
    
    # Ultra-compact prompt - minimal tokens
    system_prompt = """Classify intent. Reply with ONLY one word:
greeting - casual greeting/chitchat/thanks/bye
personal_data - asks about MY/their own leave balance/history
policy_question - asks about company policies/rules
leave_action - wants to apply/request/book leave"""

    try:
        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            temperature=0,  # Deterministic
            max_tokens=10,  # Only need 1 word
        )
        
        intent = response.choices[0].message.content.strip().lower()
        
        # Validate response
        valid_intents = ["greeting", "personal_data", "policy_question", "leave_action"]
        if intent in valid_intents:
            return intent
        
        # Default to greeting for unclear/casual messages
        return "greeting"
        
    except Exception as e:
        print(f"Intent classification error: {e}")
        # Fallback to policy question on error
        return "policy_question"


def classify_intent_with_context(
    question: str,
    conversation_context: Optional[str] = None
) -> IntentClassificationResult:
    """
    Enhanced intent classification with context awareness (Phase 3).
    
    Features:
    - Detects follow-up questions ("What about...", "And...")
    - Uses conversation context for better routing
    - Identifies multi-intent queries
    - Extracts referenced entities
    
    Args:
        question: Current user question
        conversation_context: Recent conversation (formatted string)
        
    Returns:
        IntentClassificationResult with detailed classification
    """
    
    # Build system prompt with context awareness
    if conversation_context:
        system_prompt = f"""You are an intent classifier with conversation awareness.

Conversation context:
{conversation_context}

Current question: {question}

Classify the intent. Consider:
1. Is this a follow-up question referencing previous conversation?
2. Does it require context from earlier messages?
3. Are there multiple intents (e.g., asking about balance AND wanting to apply)?

Return JSON with:
{{
  "primary_intent": "greeting" | "personal_data" | "policy_question" | "leave_action",
  "is_followup": true/false,
  "requires_context": true/false,
  "referenced_entities": ["entity1", "entity2"],
  "secondary_intents": []
}}

Intents:
- greeting: casual greeting/hello/thanks/goodbye/chitchat
- personal_data: asks about own leave balance/history
- policy_question: asks about policies/rules
- leave_action: wants to apply for leave"""
    else:
        # No context - use simple classification
        system_prompt = """Classify intent. Return JSON:
{"primary_intent": "greeting"|"personal_data"|"policy_question"|"leave_action", "is_followup": false}

Intents:
- greeting: hello/thanks/bye/chitchat
- personal_data: own balance/history
- policy_question: policies/rules  
- leave_action: apply for leave"""
    
    try:
        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=150  # Increased for context-aware response
        )
        
        result = json.loads(response.choices[0].message.content)
        
        return IntentClassificationResult(
            primary_intent=result.get("primary_intent", "policy_question"),
            confidence=1.0,  # Can enhance with confidence scoring later
            is_followup=result.get("is_followup", False),
            referenced_entities=result.get("referenced_entities", []),
            secondary_intents=result.get("secondary_intents", []),
            requires_context=result.get("requires_context", False)
        )
        
    except Exception as e:
        print(f"Context-aware classification error: {e}")
        # Fallback to simple classification
        simple_intent = classify_intent(question)
        return IntentClassificationResult(
            primary_intent=simple_intent,
            confidence=0.8,
            is_followup=False
        )


def detect_followup_keywords(question: str) -> bool:
    """
    Quick heuristic check for follow-up questions.
    
    Faster than LLM call, can be used as pre-filter.
    
    Args:
        question: User's question
        
    Returns:
        True if likely a follow-up
    """
    question_lower = question.lower().strip()
    
    followup_patterns = [
        "what about",
        "how about",
        "and",
        "also",
        "too",
        "as well",
        "that one",
        "those",
        "can i",
        "should i"
    ]
    
    # Check for pronouns/references at start
    starts_with_reference = any(question_lower.startswith(pattern) for pattern in [
        "what about",
        "how about",  
        "and what",
        "and how",
        "that",
        "those",
        "it",
        "can i",
        "should i"
    ])
    
    # Check for patterns anywhere
    contains_pattern = any(pattern in question_lower for pattern in followup_patterns)
    
    return starts_with_reference or (contains_pattern and len(question.split()) < 8)
