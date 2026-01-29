"""
Edge Case Handler for HR RAG System
Week 4, Goal 4: Handle edge cases (no context, ambiguous queries)

This module detects and handles various edge cases that can occur in RAG:
1. Out-of-scope questions (salary, personal info, etc.)
2. Ambiguous queries (vague, unclear intent)
3. Contradictory information in retrieved context
4. Insufficient context (answer not available)

Enterprise approach:
- Uses LLM-based classification for accurate detection
- Provides helpful refusals and clarification requests
- Prevents hallucination by detecting weak evidence
- Professional HR-appropriate responses
"""

import re
from typing import Dict, List, Optional, Tuple
from enum import Enum
from langchain_openai import AzureChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()


class EdgeCaseType(Enum):
    """Types of edge cases the system can detect"""
    OUT_OF_SCOPE = "out_of_scope"
    AMBIGUOUS = "ambiguous"
    CONTRADICTORY = "contradictory"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    NONE = "none"  # No edge case detected


class EdgeCaseHandler:
    """
    Detects and handles edge cases in HR RAG queries.
    
    Uses a combination of:
    - Rule-based detection (keywords, patterns)
    - LLM-based classification (semantic understanding)
    - Context analysis (retrieval quality)
    """
    
    def __init__(self):
        """Initialize edge case handler with Azure OpenAI"""
        self.llm = AzureChatOpenAI(
            deployment_name="gpt-4o",
            api_version="2024-08-01-preview",
            temperature=0  # Deterministic for classification
        )
        
        # Out-of-scope topics (not covered by HR policies)
        self.out_of_scope_keywords = [
            'salary', 'pay', 'compensation', 'bonus', 'raise', 'promotion',
            'performance review', 'rating', 'feedback',
            'termination', 'fired', 'layoff', 'resignation',
            'personal data', 'personal information', 'confidential',
            'legal advice', 'lawsuit', 'complaint',
            'specific person', 'employee name', 'manager name'
        ]
        
        # Ambiguity indicators
        self.ambiguity_keywords = [
            'something', 'anything', 'stuff', 'thing',
            'maybe', 'perhaps', 'kind of', 'sort of',
            'general', 'overview', 'everything'
        ]
        
        # Define refusal templates
        self.refusal_templates = self._create_refusal_templates()
        
    def _create_refusal_templates(self) -> Dict[EdgeCaseType, str]:
        """Create professional refusal/clarification templates"""
        return {
            EdgeCaseType.OUT_OF_SCOPE: """I apologize, but your question appears to be about {topic}, which is outside the scope of the HR policy documents I have access to.

**What I can help with:**
- Leave policies (annual, sick, medical)
- Work from home policies
- OPD claim procedures
- Attendance and probation policies
- General HR policy questions

**For {topic} questions:**
- Please contact your HR representative directly
- Email: hr@techcorp.com
- HR Helpdesk: ext. 1234

Is there an HR policy-related question I can help you with instead?""",

            EdgeCaseType.AMBIGUOUS: """I'd like to help, but your question is a bit unclear. To provide an accurate answer from our HR policies, I need more specific information.

**Your question:** "{question}"

**Please clarify:**
{clarification_needed}

**Example specific questions:**
{examples}

Could you rephrase your question with more details?""",

            EdgeCaseType.CONTRADICTORY: """⚠️ I found potentially contradictory information in our HR policies regarding your question.

**Your question:** "{question}"

**Conflicting information:**
{contradictions}

**Recommendation:**
- Please contact HR directly for clarification: hr@techcorp.com
- Reference the specific policy sections mentioned above
- Ask which policy takes precedence in your situation

I cannot provide a definitive answer when policies conflict. HR will help resolve this.""",

            EdgeCaseType.INSUFFICIENT_CONTEXT: """I don't have enough information in the available HR policy documents to answer your question accurately.

**Your question:** "{question}"

**What I found:**
{context_summary}

**Why I can't answer:**
{reason}

**Next steps:**
1. Contact HR directly: hr@techcorp.com
2. Check if your question relates to:
   {suggestions}

I'd rather say "I don't know" than provide incorrect information. Is there a different HR policy question I can help with?"""
        }
    
    def detect_edge_case(
        self, 
        question: str, 
        retrieved_docs: List[Document],
        retrieval_scores: Optional[List[float]] = None
    ) -> Tuple[EdgeCaseType, Dict]:
        """
        Detect if query has any edge cases.
        
        Args:
            question: User's question
            retrieved_docs: Retrieved documents from vector store
            retrieval_scores: Relevance scores for each document
            
        Returns:
            (EdgeCaseType, metadata_dict)
        """
        # 1. Check out-of-scope (fast rule-based check first)
        is_out, out_metadata = self._check_out_of_scope(question)
        if is_out:
            return EdgeCaseType.OUT_OF_SCOPE, out_metadata
        
        # 2. Check ambiguity (LLM-based for accuracy)
        is_ambiguous, amb_metadata = self._check_ambiguous(question)
        if is_ambiguous:
            return EdgeCaseType.AMBIGUOUS, amb_metadata
        
        # 3. Check insufficient context (based on retrieval quality)
        is_insufficient, insuf_metadata = self._check_insufficient_context(
            question, retrieved_docs, retrieval_scores
        )
        if is_insufficient:
            return EdgeCaseType.INSUFFICIENT_CONTEXT, insuf_metadata
        
        # 4. Check contradictions (analyze retrieved content)
        has_contradictions, contr_metadata = self._check_contradictions(
            question, retrieved_docs
        )
        if has_contradictions:
            return EdgeCaseType.CONTRADICTORY, contr_metadata
        
        # No edge case detected
        return EdgeCaseType.NONE, {}
    
    def _check_out_of_scope(self, question: str) -> Tuple[bool, Dict]:
        """
        Check if question is about topics not covered by HR policies.
        
        Uses rule-based keywords + LLM classification.
        """
        question_lower = question.lower()
        
        # Quick keyword check
        matched_keywords = [
            kw for kw in self.out_of_scope_keywords 
            if kw in question_lower
        ]
        
        if matched_keywords:
            # Use LLM to confirm (avoid false positives)
            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a classifier for HR policy questions.
                
Determine if this question is about topics OUTSIDE the scope of standard HR policies.

OUT OF SCOPE topics include:
- Specific salary/compensation amounts
- Performance reviews/ratings
- Termination/layoffs
- Personal employee data
- Legal advice
- Specific individuals

IN SCOPE topics include:
- Leave policies (sick, annual, medical)
- Work from home policies
- OPD/medical claims procedures
- General attendance rules
- Probation policies
- General HR processes

Respond with only: OUT_OF_SCOPE or IN_SCOPE"""),
                ("user", "Question: {question}")
            ])
            
            chain = prompt | self.llm
            response = chain.invoke({"question": question})
            result = response.content.strip()
            
            if "OUT_OF_SCOPE" in result:
                # Determine specific topic
                topic = self._identify_topic(matched_keywords)
                return True, {
                    'topic': topic,
                    'matched_keywords': matched_keywords,
                    'confidence': 'high'
                }
        
        return False, {}
    
    def _identify_topic(self, keywords: List[str]) -> str:
        """Identify the specific out-of-scope topic"""
        topic_map = {
            'salary': ['salary', 'pay', 'compensation', 'bonus', 'raise'],
            'performance': ['performance review', 'rating', 'feedback'],
            'employment status': ['termination', 'fired', 'layoff', 'resignation', 'promotion'],
            'personal data': ['personal data', 'personal information', 'confidential'],
            'legal matters': ['legal advice', 'lawsuit', 'complaint'],
        }
        
        for topic, topic_keywords in topic_map.items():
            if any(kw in keywords for kw in topic_keywords):
                return topic
        
        return "this topic"
    
    def _check_ambiguous(self, question: str) -> Tuple[bool, Dict]:
        """
        Check if question is too vague or ambiguous.
        
        Uses LLM to detect unclear intent.
        """
        # Quick check for obvious ambiguity indicators
        question_lower = question.lower()
        has_indicators = any(kw in question_lower for kw in self.ambiguity_keywords)
        
        # Check question length (too short = often ambiguous)
        word_count = len(question.split())
        if word_count < 4:
            has_indicators = True
        
        if has_indicators or word_count < 4:
            # Use LLM to analyze ambiguity
            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a question clarity analyzer for an HR policy assistant.

Determine if this question is too AMBIGUOUS to answer accurately.

AMBIGUOUS questions:
- Lack specific details (e.g., "What about leave?")
- Use vague terms ("something", "stuff", "things")
- Have unclear intent (e.g., "Tell me about policies")
- Could mean multiple different things

CLEAR questions:
- Ask about specific policies/procedures
- Include relevant context
- Have clear intent

If AMBIGUOUS, suggest what clarification is needed.

Format your response as:
CLARITY: AMBIGUOUS or CLEAR
CLARIFICATION_NEEDED: [what details are missing, if ambiguous]
EXAMPLES: [2-3 example specific questions, if ambiguous]"""),
                ("user", "Question: {question}")
            ])
            
            chain = prompt | self.llm
            response = chain.invoke({"question": question})
            result = response.content.strip()
            
            if "AMBIGUOUS" in result:
                # Parse clarification needs
                clarification = self._extract_between(result, "CLARIFICATION_NEEDED:", "EXAMPLES:")
                examples = self._extract_after(result, "EXAMPLES:")
                
                return True, {
                    'question': question,
                    'clarification_needed': clarification.strip(),
                    'examples': examples.strip(),
                    'word_count': word_count
                }
        
        return False, {}
    
    def _check_insufficient_context(
        self, 
        question: str,
        retrieved_docs: List[Document],
        scores: Optional[List[float]]
    ) -> Tuple[bool, Dict]:
        """
        Check if retrieved context is insufficient to answer the question.
        
        Criteria:
        - No documents retrieved
        - Very low relevance scores
        - Retrieved content doesn't match question topic
        """
        # Case 1: No documents at all
        if not retrieved_docs:
            return True, {
                'reason': 'No relevant policy documents found',
                'context_summary': 'No documents retrieved from vector store',
                'suggestions': ['Leave policies', 'WFH policies', 'OPD claims', 'Attendance rules']
            }
        
        # Case 2: Low relevance scores
        if scores:
            avg_score = sum(scores) / len(scores)
            max_score = max(scores)
            
            # Threshold tuning (based on testing)
            if max_score < 0.7:  # Top result is not very relevant
                return True, {
                    'reason': f'Low relevance match (best: {max_score:.1%}). Question may not be covered in policies.',
                    'context_summary': f'Found {len(retrieved_docs)} documents, but relevance is low',
                    'suggestions': self._suggest_topics(question)
                }
        
        # Case 3: Content doesn't match question (use LLM)
        context_text = "\n".join([doc.page_content[:200] for doc in retrieved_docs[:3]])
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Determine if the provided context contains enough information to answer the question.

Respond with:
SUFFICIENT or INSUFFICIENT

If INSUFFICIENT, briefly explain why."""),
            ("user", """Question: {question}

Context (first 200 chars of top 3 docs):
{context}

Can this context answer the question?""")
        ])
        
        chain = prompt | self.llm
        response = chain.invoke({
            "question": question,
            "context": context_text
        })
        result = response.content.strip()
        
        if "INSUFFICIENT" in result:
            reason = result.replace("INSUFFICIENT", "").strip()
            return True, {
                'reason': reason or 'Retrieved content does not adequately address the question',
                'context_summary': f'Retrieved {len(retrieved_docs)} documents, but content is not relevant',
                'suggestions': self._suggest_topics(question)
            }
        
        return False, {}
    
    def _check_contradictions(
        self,
        question: str,
        retrieved_docs: List[Document]
    ) -> Tuple[bool, Dict]:
        """
        Check if retrieved documents contain contradictory information.
        
        Uses LLM to detect conflicting policies.
        """
        if len(retrieved_docs) < 2:
            return False, {}
        
        # Get content from top documents
        doc_contents = [
            f"[Doc {i+1}] {doc.page_content[:300]}..."
            for i, doc in enumerate(retrieved_docs[:3])
        ]
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are analyzing HR policy documents for contradictions.

Check if the documents contain CONFLICTING or CONTRADICTORY information about the question.

CONTRADICTIONS exist when:
- Documents state different numbers/amounts
- Documents have different procedures for the same thing
- Documents have conflicting requirements

Respond with:
CONTRADICTORY or CONSISTENT

If CONTRADICTORY, list the specific conflicts."""),
            ("user", """Question: {question}

Documents:
{documents}

Are there contradictions?""")
        ])
        
        chain = prompt | self.llm
        response = chain.invoke({
            "question": question,
            "documents": "\n\n".join(doc_contents)
        })
        result = response.content.strip()
        
        if "CONTRADICTORY" in result:
            conflicts = result.replace("CONTRADICTORY", "").strip()
            return True, {
                'question': question,
                'contradictions': conflicts,
                'num_docs': len(retrieved_docs)
            }
        
        return False, {}
    
    def _suggest_topics(self, question: str) -> List[str]:
        """Suggest alternative topics that might help"""
        # Simple keyword matching to suggest related topics
        suggestions = []
        question_lower = question.lower()
        
        if any(kw in question_lower for kw in ['leave', 'absence', 'off', 'vacation']):
            suggestions.extend(['Annual leave policy', 'Sick leave policy', 'Medical leave procedures'])
        if any(kw in question_lower for kw in ['wfh', 'remote', 'home', 'flexible']):
            suggestions.extend(['Work from home policy', 'Flexible work arrangements'])
        if any(kw in question_lower for kw in ['medical', 'opd', 'claim', 'health']):
            suggestions.extend(['OPD claim procedures', 'Medical leave requirements'])
        if any(kw in question_lower for kw in ['probation', 'new', 'onboarding']):
            suggestions.extend(['Probation period policies', 'New employee guidelines'])
        if any(kw in question_lower for kw in ['attendance', 'time', 'hours']):
            suggestions.extend(['Attendance policy', 'Working hours policy'])
        
        if not suggestions:
            suggestions = ['Leave policies', 'WFH policies', 'OPD claims', 'Attendance rules']
        
        return suggestions[:4]  # Max 4 suggestions
    
    def _extract_between(self, text: str, start: str, end: str) -> str:
        """Extract text between two markers"""
        try:
            start_idx = text.index(start) + len(start)
            end_idx = text.index(end, start_idx)
            return text[start_idx:end_idx]
        except ValueError:
            return ""
    
    def _extract_after(self, text: str, marker: str) -> str:
        """Extract text after a marker"""
        try:
            idx = text.index(marker) + len(marker)
            return text[idx:]
        except ValueError:
            return ""
    
    def format_edge_case_response(
        self,
        edge_case_type: EdgeCaseType,
        metadata: Dict
    ) -> str:
        """
        Format a professional response for detected edge case.
        
        Args:
            edge_case_type: Type of edge case detected
            metadata: Metadata from edge case detection
            
        Returns:
            Formatted response string
        """
        if edge_case_type == EdgeCaseType.NONE:
            return ""  # No edge case, proceed with normal answer
        
        template = self.refusal_templates.get(edge_case_type, "")
        
        # Fill in template with metadata
        if edge_case_type == EdgeCaseType.OUT_OF_SCOPE:
            return template.format(
                topic=metadata.get('topic', 'this topic')
            )
        
        elif edge_case_type == EdgeCaseType.AMBIGUOUS:
            return template.format(
                question=metadata.get('question', ''),
                clarification_needed=metadata.get('clarification_needed', 'More specific details'),
                examples=metadata.get('examples', 'No examples available')
            )
        
        elif edge_case_type == EdgeCaseType.CONTRADICTORY:
            return template.format(
                question=metadata.get('question', ''),
                contradictions=metadata.get('contradictions', 'Conflicting information found')
            )
        
        elif edge_case_type == EdgeCaseType.INSUFFICIENT_CONTEXT:
            return template.format(
                question=metadata.get('question', ''),
                context_summary=metadata.get('context_summary', 'Limited information found'),
                reason=metadata.get('reason', 'Not enough policy information available'),
                suggestions='\n   - '.join(metadata.get('suggestions', ['Contact HR directly']))
            )
        
        return template


# Example usage
if __name__ == "__main__":
    print("🔍 Edge Case Handler - Testing\n")
    print("="*60)
    
    handler = EdgeCaseHandler()
    
    # Test cases
    test_cases = [
        {
            'question': "What's my salary?",
            'docs': [],
            'scores': [],
            'expected': EdgeCaseType.OUT_OF_SCOPE
        },
        {
            'question': "Tell me about leave",
            'docs': [],
            'scores': [],
            'expected': EdgeCaseType.AMBIGUOUS
        },
        {
            'question': "How do I request leave?",
            'docs': [Document(page_content="Sick leave: 12 days")],
            'scores': [0.5],  # Low score
            'expected': EdgeCaseType.INSUFFICIENT_CONTEXT
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n📝 Test {i}: {test['question']}")
        print("-" * 60)
        
        edge_case, metadata = handler.detect_edge_case(
            test['question'],
            test['docs'],
            test['scores']
        )
        
        print(f"✅ Detected: {edge_case.value}")
        print(f"📊 Metadata: {metadata}")
        
        if edge_case != EdgeCaseType.NONE:
            response = handler.format_edge_case_response(edge_case, metadata)
            print(f"\n💬 Response:\n{response}")
        
        print("\n" + "="*60)
