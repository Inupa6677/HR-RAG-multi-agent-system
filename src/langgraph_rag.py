"""
LangGraph RAG Workflow - Phase 3: Answer Validation & Quality Control
This implements a RAG workflow with retrieval routing AND answer validation loops.

Workflow:
  validate_input -> retrieve_docs -> check_quality 
    ├─ High Quality: -> generate_answer -> validate_grounding
    │                                      ├─ Pass: -> finalize -> format_output -> END
    │                                      └─ Fail: -> retry_generation -> validate_grounding (loop, max 2)
    ├─ Medium Quality: -> retry_retrieval -> check_quality (loop, max 2)
    └─ Low Quality: -> refuse -> END
"""

import os
from typing import TypedDict, List, Dict, Any, Optional
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

# Import existing RAG components
import sys
sys.path.append('src')
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_core.documents import Document
from faiss_vector_store import FAISSVectorStore

# Load environment variables
load_dotenv()

# ============================================================================
# STATE DEFINITION
# ============================================================================

class RAGState(TypedDict):
    """
    State that flows through the LangGraph workflow.
    Each node can read and modify these fields.
    """
    # Input
    question: str
    
    # Retrieval
    retrieved_docs: List[Document]
    retrieval_score: float
    
    # Generation
    draft_answer: str
    final_answer: str
    citations: List[Dict[str, Any]]
    
    # Quality metrics
    confidence: float
    
    # Workflow tracking
    retry_count: int  # Retrieval retries
    generation_retry_count: int  # Generation retries (Phase 3)
    workflow_path: List[str]  # Track which nodes executed
    route_decision: Optional[str]  # Track routing decisions
    
    # Query expansion (for retries)
    original_question: str
    expanded_query: Optional[str]
    
    # Validation (Phase 3)
    validation_score: float
    validation_passed: bool
    
    # Error handling
    error: Optional[str]


# ============================================================================
# INITIALIZE AZURE OPENAI COMPONENTS
# ============================================================================

def initialize_components():
    """Initialize Azure OpenAI and FAISS components"""
    
    # Azure OpenAI LLM
    llm = AzureChatOpenAI(
        deployment_name="gpt-4o",
        temperature=0.0,
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )
    
    # Embeddings
    embeddings = AzureOpenAIEmbeddings(
        deployment="text-embedding-3-small",
        model="text-embedding-3-small",
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    )
    
    # Load FAISS vector store (using our custom FAISSVectorStore from Week 3)
    faiss_store = FAISSVectorStore(
        dimension=1536,
        persist_directory="faiss_db"
    )
    faiss_store.load(index_name="hr_policies")
    
    return llm, faiss_store, embeddings


# ============================================================================
# NODE 1: VALIDATE INPUT
# ============================================================================

def validate_input(state: RAGState) -> RAGState:
    """
    Validates and sanitizes the input question.
    - Checks for empty questions
    - Normalizes whitespace
    - Logs to workflow_path
    """
    print(f"\n{'='*60}")
    print(f"[NODE: validate_input]")
    print(f"{'='*60}")
    
    # Track workflow
    if 'workflow_path' not in state or state['workflow_path'] is None:
        state['workflow_path'] = []
    state['workflow_path'].append('validate_input')
    
    question = state.get('question', '').strip()
    
    # Validation
    if not question:
        print("❌ Validation failed: Empty question")
        state['error'] = "Question cannot be empty"
        state['final_answer'] = "Please provide a question."
        return state
    
    if len(question) < 3:
        print("❌ Validation failed: Question too short")
        state['error'] = "Question too short"
        state['final_answer'] = "Please provide a more detailed question."
        return state
    
    # Normalize whitespace
    question = ' '.join(question.split())
    state['question'] = question
    
    print(f"✅ Question validated: {question}")
    print(f"   Length: {len(question)} characters")
    
    return state


# ============================================================================
# NODE 2: RETRIEVE DOCUMENTS
# ============================================================================

def retrieve_docs(state: RAGState, faiss_store, embeddings) -> RAGState:
    """
    Retrieves relevant documents from FAISS.
    - Performs similarity search
    - Calculates average retrieval score
    - Stores documents in state
    """
    print(f"\n{'='*60}")
    print(f"[NODE: retrieve_docs]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('retrieve_docs')
    
    # Check if validation failed
    if state.get('error'):
        print("⏭️  Skipping retrieval (validation failed)")
        return state
    
    question = state['question']
    print(f"📥 Retrieving documents for: {question}")
    
    # Search FAISS (it handles embedding internally)
    results = faiss_store.search(question, top_k=3)
    
    # Convert to LangChain Documents
    retrieved_docs = []
    scores = []
    for result in results:
        doc = Document(
            page_content=result['text'],
            metadata=result['metadata']
        )
        retrieved_docs.append(doc)
        scores.append(result['distance'])
    
    # Calculate average score
    avg_score = sum(scores) / len(scores) if scores else 0.0
    
    # Store in state
    state['retrieved_docs'] = retrieved_docs
    state['retrieval_score'] = avg_score
    
    print(f"✅ Retrieved {len(retrieved_docs)} documents")
    print(f"   Average similarity score: {avg_score:.4f}")
    if scores:
        print(f"   Score range: {min(scores):.4f} - {max(scores):.4f}")
    
    # Preview first document
    if retrieved_docs:
        first_doc = retrieved_docs[0]
        preview = first_doc.page_content[:100] + "..." if len(first_doc.page_content) > 100 else first_doc.page_content
        print(f"   First doc preview: {preview}")
    
    return state


# ============================================================================
# NODE 2.5: CHECK RETRIEVAL QUALITY (PHASE 2)
# ============================================================================

def check_retrieval_quality(state: RAGState) -> RAGState:
    """
    Evaluates retrieval quality and decides next step.
    NOTE: FAISS L2 distance - LOWER is BETTER
    - High quality (distance < 1.0): Generate answer directly
    - Medium quality (1.0-1.5): Retry with query expansion  
    - Low quality (>1.5): Refuse
    """
    print(f"\n{'='*60}")
    print(f"[NODE: check_retrieval_quality]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('check_quality')
    
    # Check if previous steps failed
    if state.get('error'):
        print("⏭️  Skipping quality check (previous step failed)")
        state['route_decision'] = 'error'
        return state
    
    retrieval_score = state.get('retrieval_score', 999.0)
    retry_count = state.get('retry_count', 0)
    
    print(f"📊 Analyzing retrieval quality...")
    print(f"   Retrieval score (L2 distance): {retrieval_score:.4f} (lower is better)")
    print(f"   Retry count: {retry_count}")
    
    # Determine routing (lower L2 distance = better match)
    if retrieval_score < 1.0:
        # High quality - generate directly
        decision = 'generate'
        quality = "HIGH"
        print(f"✅ {quality} QUALITY (score < 1.0) → Generate answer directly")
    elif retrieval_score < 1.5 and retry_count < 2:
        # Medium quality - retry with expansion
        decision = 'retry'
        quality = "MEDIUM"
        print(f"⚠️  {quality} QUALITY (1.0-1.5) → Retry with query expansion")
    else:
        # Low quality or max retries exceeded
        decision = 'refuse'
        quality = "LOW" if retrieval_score >= 1.5 else "MAX_RETRIES"
        reason = "Low retrieval score (>1.5)" if retrieval_score >= 1.5 else "Max retries exceeded"
        print(f"❌ {quality} → Refuse ({reason})")
    
    state['route_decision'] = decision
    print(f"   Route: {decision}")
    
    return state


# ============================================================================
# NODE: RETRY RETRIEVAL WITH QUERY EXPANSION (PHASE 2)
# ============================================================================

def retry_retrieval(state: RAGState, llm, faiss_store) -> RAGState:
    """
    Expands the query and retries retrieval.
    - Uses GPT-4o to expand query with synonyms and clarifications
    - Increments retry count
    - Performs new search
    """
    print(f"\n{'='*60}")
    print(f"[NODE: retry_retrieval]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('retry_retrieval')
    
    # Store original question if first retry
    if not state.get('original_question'):
        state['original_question'] = state['question']
    
    original = state['original_question']
    current_retry = state['retry_count']
    
    print(f"🔄 Retry attempt {current_retry + 1}/2")
    print(f"   Original question: {original}")
    
    # Expand query using GPT-4o
    print(f"\n1️⃣ Expanding query with GPT-4o...")
    
    expansion_prompt = f"""You are helping improve a search query for an HR policy database.

Original question: "{original}"

Expand this question by:
1. Adding relevant synonyms (e.g., "leave" → "leave, vacation, PTO, time off")
2. Making it more specific to HR policies
3. Keeping it concise (max 2-3 sentences)

Expanded query:"""
    
    response = llm.invoke(expansion_prompt)
    expanded_query = response.content.strip()
    
    print(f"   Expanded: {expanded_query}")
    
    # Store expanded query
    state['expanded_query'] = expanded_query
    state['question'] = expanded_query  # Update question for retrieval
    
    # Increment retry count
    state['retry_count'] = current_retry + 1
    
    print(f"\n2️⃣ Searching with expanded query...")
    
    # Search FAISS with expanded query
    results = faiss_store.search(expanded_query, top_k=3)
    
    # Convert to LangChain Documents
    retrieved_docs = []
    scores = []
    for result in results:
        doc = Document(
            page_content=result['text'],
            metadata=result['metadata']
        )
        retrieved_docs.append(doc)
        scores.append(result['distance'])
    
    # Calculate average score
    avg_score = sum(scores) / len(scores) if scores else 999.0
    
    # Update state
    state['retrieved_docs'] = retrieved_docs
    state['retrieval_score'] = avg_score
    
    print(f"✅ Retry search completed")
    print(f"   New retrieval score: {avg_score:.4f} (was {state.get('retrieval_score', 0):.4f})")
    print(f"   Retrieved {len(retrieved_docs)} documents")
    
    # Check if improved
    improvement = "✅ Improved" if avg_score < 1.0 else "⚠️  Still low quality"
    print(f"   {improvement}")
    
    return state


# ============================================================================
# NODE: REFUSE (PHASE 2)
# ============================================================================

def refuse(state: RAGState) -> RAGState:
    """
    Generates professional refusal message when confidence is too low.
    - Explains why answer cannot be provided
    - Suggests helpful next steps
    """
    print(f"\n{'='*60}")
    print(f"[NODE: refuse]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('refuse')
    
    question = state.get('original_question') or state.get('question', '')
    retrieval_score = state.get('retrieval_score', 999.0)
    retry_count = state.get('retry_count', 0)
    
    print(f"❌ Refusing to answer")
    print(f"   Reason: Low confidence")
    print(f"   Retrieval score: {retrieval_score:.4f}")
    print(f"   Retries attempted: {retry_count}")
    
    # Generate professional refusal
    refusal_message = f"""I don't have enough information in the available HR policy documents to answer your question accurately.

**Your question:** "{question}"

**What I found:**
- Retrieved documents with low relevance (score: {retrieval_score:.2f})
- Attempted {retry_count} query refinement(s) without success

**Suggested next steps:**
1. **Rephrase your question** with more specific HR policy terms
2. **Contact HR directly** at hr@company.com for personalized assistance
3. **Check if** your question relates to policies not yet added to the system

**Example of specific questions that work well:**
- "How many days of annual leave do employees get?"
- "What is the procedure for requesting parental leave?"
- "What are the remote work eligibility criteria?"

I'm designed to only provide answers I'm confident are accurate based on official HR policies. Thank you for understanding!"""
    
    state['final_answer'] = refusal_message
    state['confidence'] = 2.0  # Very low confidence
    
    print(f"✅ Refusal message generated")
    
    return state


# ============================================================================
# NODE 3: GENERATE ANSWER (UPDATED FOR PHASE 2)
# ============================================================================

def generate_answer(state: RAGState, llm) -> RAGState:
    """
    Generates answer using Azure OpenAI GPT-4o.
    - Uses retrieved documents as context
    - Applies prompt template
    - Extracts inline citations
    """
    print(f"\n{'='*60}")
    print(f"[NODE: generate_answer]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('generate_answer')
    
    # Check if previous steps failed
    if state.get('error'):
        print("⏭️  Skipping generation (previous step failed)")
        return state
    
    question = state['question']
    retrieved_docs = state['retrieved_docs']
    
    print(f"🤖 Generating answer for: {question}")
    print(f"   Using {len(retrieved_docs)} context documents")
    
    # Build context from retrieved documents
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        section = doc.metadata.get('section', 'Unknown')
        content = doc.page_content
        context_parts.append(f"[{i}] {section}\n{content}")
    
    context = "\n\n".join(context_parts)
    
    # Simple prompt (using v4 professional style)
    prompt = f"""You are an HR Policy Assistant. Answer the question based ONLY on the provided context.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer using ONLY information from the context above
2. Include inline citations [1], [2], [3] for each claim
3. If the context doesn't contain the answer, say "I don't have information about that in the HR policies"
4. Be professional and concise
5. Structure your answer clearly

ANSWER:"""
    
    # Generate answer
    response = llm.invoke(prompt)
    answer = response.content
    
    # Store in state
    state['draft_answer'] = answer
    state['final_answer'] = answer  # For Phase 1, draft = final
    
    print(f"✅ Answer generated ({len(answer)} characters)")
    print(f"   Preview: {answer[:150]}...")
    
    # Extract citations (simple regex)
    import re
    citations = re.findall(r'\[(\d+)\]', answer)
    state['citations'] = [{'number': int(c)} for c in set(citations)]
    print(f"   Citations found: {sorted([int(c) for c in set(citations)])}")
    
    return state


# ============================================================================
# NODE: VALIDATE GROUNDING (PHASE 3)
# ============================================================================

def validate_grounding(state: RAGState, llm) -> RAGState:
    """
    Validates that the generated answer is grounded in the context.
    - Checks faithfulness (no hallucinations)
    - Validates citations are accurate
    - Sets validation_score and validation_passed
    """
    print(f"\n{'='*60}")
    print(f"[NODE: validate_grounding]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('validate_grounding')
    
    answer = state.get('final_answer', '')
    retrieved_docs = state.get('retrieved_docs', [])
    question = state.get('original_question') or state.get('question', '')
    
    print(f"🔍 Validating answer grounding...")
    print(f"   Answer length: {len(answer)} characters")
    print(f"   Context documents: {len(retrieved_docs)}")
    
    # Build context string
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        section = doc.metadata.get('section', 'Unknown')
        content = doc.page_content
        context_parts.append(f"[{i}] {section}\n{content}")
    
    context = "\n\n".join(context_parts)
    
    # Validate faithfulness with LLM
    print(f"\n1️⃣ Checking faithfulness (no hallucinations)...")
    
    faithfulness_prompt = f"""You are evaluating if an answer is faithful to the source context.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:
{answer}

Rate the faithfulness on a scale of 0-10:
- 10: Every claim is directly supported by the context
- 8-9: Mostly supported, minor interpretations
- 6-7: Some claims lack support
- 4-5: Multiple unsupported claims
- 0-3: Major hallucinations or contradictions

Provide ONLY a number (0-10) and brief reasoning.

Format:
Score: X
Reasoning: [one sentence]"""
    
    response = llm.invoke(faithfulness_prompt)
    validation_text = response.content.strip()
    
    # Extract score
    import re
    score_match = re.search(r'Score:\s*(\d+(?:\.\d+)?)', validation_text)
    if score_match:
        validation_score = float(score_match.group(1))
    else:
        # Fallback: look for first number
        number_match = re.search(r'(\d+(?:\.\d+)?)', validation_text)
        validation_score = float(number_match.group(1)) if number_match else 5.0
    
    print(f"   Faithfulness score: {validation_score}/10")
    
    # Check if validation passed
    VALIDATION_THRESHOLD = 8.0
    validation_passed = validation_score >= VALIDATION_THRESHOLD
    
    state['validation_score'] = validation_score
    state['validation_passed'] = validation_passed
    
    if validation_passed:
        print(f"✅ VALIDATION PASSED (score >= {VALIDATION_THRESHOLD})")
    else:
        print(f"❌ VALIDATION FAILED (score < {VALIDATION_THRESHOLD})")
        print(f"   Reason: {validation_text}")
    
    return state


# ============================================================================
# NODE: RETRY GENERATION (PHASE 3)
# ============================================================================

def retry_generation(state: RAGState, llm) -> RAGState:
    """
    Retries answer generation with a stricter prompt.
    - Uses more cautious instructions
    - Emphasizes grounding requirements
    - Increments generation_retry_count
    """
    print(f"\n{'='*60}")
    print(f"[NODE: retry_generation]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('retry_generation')
    
    current_retry = state.get('generation_retry_count', 0)
    print(f"🔄 Generation retry attempt {current_retry + 1}/2")
    
    question = state.get('original_question') or state.get('question', '')
    retrieved_docs = state.get('retrieved_docs', [])
    
    print(f"   Question: {question}")
    print(f"   Using STRICTER prompt for better grounding")
    
    # Build context
    context_parts = []
    for i, doc in enumerate(retrieved_docs, 1):
        section = doc.metadata.get('section', 'Unknown')
        content = doc.page_content
        context_parts.append(f"[{i}] {section}\n{content}")
    
    context = "\n\n".join(context_parts)
    
    # STRICT prompt (emphasize grounding)
    strict_prompt = f"""You are an HR Policy Assistant. Answer the question based ONLY on the provided context.

CONTEXT:
{context}

QUESTION: {question}

CRITICAL INSTRUCTIONS:
1. **ONLY use information EXPLICITLY stated in the context above**
2. **Include inline citations [1], [2], [3] for EVERY claim**
3. **Do NOT infer, assume, or add information not in the context**
4. **If the context doesn't fully answer the question, say so**
5. **Be extremely cautious - accuracy over completeness**

ANSWER (be very strict about grounding):"""
    
    # Generate answer
    response = llm.invoke(strict_prompt)
    answer = response.content
    
    # Store in state
    state['draft_answer'] = answer
    state['final_answer'] = answer
    
    # Increment retry count
    state['generation_retry_count'] = current_retry + 1
    
    print(f"✅ Regenerated answer ({len(answer)} characters)")
    print(f"   Preview: {answer[:150]}...")
    
    # Extract citations
    import re
    citations = re.findall(r'\[(\d+)\]', answer)
    state['citations'] = [{'number': int(c)} for c in set(citations)]
    print(f"   Citations: {sorted([int(c) for c in set(citations)])}")
    
    return state


# ============================================================================
# NODE: FINALIZE (PHASE 3)
# ============================================================================

def finalize(state: RAGState) -> RAGState:
    """
    Finalizes the answer after validation passes.
    - Marks answer as approved
    - Calculates final confidence
    - Prepares for output
    """
    print(f"\n{'='*60}")
    print(f"[NODE: finalize]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('finalize')
    
    validation_score = state.get('validation_score', 0.0)
    retrieval_score = state.get('retrieval_score', 999.0)
    generation_retries = state.get('generation_retry_count', 0)
    
    print(f"✅ Answer approved for output")
    print(f"   Validation score: {validation_score}/10")
    print(f"   Retrieval quality: {retrieval_score:.4f}")
    print(f"   Generation retries: {generation_retries}")
    
    # Calculate final confidence (weighted average)
    # Higher validation score + lower retrieval distance = higher confidence
    retrieval_confidence = 10.0 if retrieval_score < 0.7 else (8.0 if retrieval_score < 1.0 else 6.0)
    final_confidence = (validation_score * 0.7) + (retrieval_confidence * 0.3)
    
    state['confidence'] = final_confidence
    
    print(f"   Final confidence: {final_confidence:.1f}/10")
    
    return state


# ============================================================================
# NODE 4: FORMAT OUTPUT (UPDATED FOR PHASE 3)
# ============================================================================

def format_output(state: RAGState) -> RAGState:
    """
    Formats the final output with metadata.
    Note: Confidence is now calculated in finalize node (Phase 3)
    """
    print(f"\n{'='*60}")
    print(f"[NODE: format_output]")
    print(f"{'='*60}")
    
    # Track workflow
    state['workflow_path'].append('format_output')
    
    # Check if previous steps failed
    if state.get('error'):
        print("⏭️  Using error message as output")
        return state
    
    print(f"📄 Formatting final output")
    
    # Confidence already calculated in finalize or refuse nodes
    confidence = state.get('confidence', 0.0)
    
    print(f"✅ Output formatted")
    print(f"   Confidence: {confidence}/10")
    print(f"   Citations: {len(state.get('citations', []))}")
    print(f"   Workflow path: {' → '.join(state['workflow_path'])}")
    
    return state


# ============================================================================
# ROUTING FUNCTION (PHASE 2)
# ============================================================================

def route_after_quality_check(state: RAGState) -> str:
    """
    Routing function that decides next node based on retrieval quality.
    
    Returns:
        'generate': High quality, generate answer directly
        'retry': Medium quality, retry with query expansion
        'refuse': Low quality or max retries, refuse to answer
    """
    decision = state.get('route_decision', 'refuse')
    
    # Map decision to next node
    if decision == 'generate':
        return 'generate_answer'
    elif decision == 'retry':
        return 'retry_retrieval'
    else:
        return 'refuse'


# ============================================================================
# ROUTING FUNCTION (PHASE 3)
# ============================================================================

def route_after_validation(state: RAGState) -> str:
    """
    Routing function after answer validation.
    
    Returns:
        'finalize': Validation passed, finalize answer
        'retry_generation': Validation failed, retry with stricter prompt
        'format_output': Max retries exceeded, use current answer
    """
    validation_passed = state.get('validation_passed', False)
    generation_retry_count = state.get('generation_retry_count', 0)
    
    if validation_passed:
        return 'finalize'
    elif generation_retry_count < 2:
        return 'retry_generation'
    else:
        # Max retries exceeded, accept current answer
        return 'finalize'


# ============================================================================
# BUILD THE GRAPH (PHASE 3: VALIDATION & QUALITY CONTROL)
# ============================================================================

def create_rag_workflow():
    """
    Creates the LangGraph RAG workflow with validation loop.
    
    Workflow:
      validate_input → retrieve_docs → check_quality 
        ├─ High Quality: → generate_answer → validate_grounding
        │                                      ├─ Pass: → finalize → format_output → END
        │                                      └─ Fail: → retry_generation → validate_grounding (loop)
        ├─ Medium Quality: → retry_retrieval → check_quality (loop)
        └─ Low Quality: → refuse → END
    """
    
    # Initialize components
    llm, faiss_store, embeddings = initialize_components()
    
    # Create state graph
    workflow = StateGraph(RAGState)
    
    # Add nodes
    workflow.add_node("validate_input", validate_input)
    workflow.add_node("retrieve_docs", lambda state: retrieve_docs(state, faiss_store, embeddings))
    workflow.add_node("check_quality", check_retrieval_quality)
    workflow.add_node("retry_retrieval", lambda state: retry_retrieval(state, llm, faiss_store))
    workflow.add_node("refuse", refuse)
    workflow.add_node("generate_answer", lambda state: generate_answer(state, llm))
    workflow.add_node("validate_grounding", lambda state: validate_grounding(state, llm))
    workflow.add_node("retry_generation", lambda state: retry_generation(state, llm))
    workflow.add_node("finalize", finalize)
    workflow.add_node("format_output", format_output)
    
    # Define flow
    workflow.set_entry_point("validate_input")
    workflow.add_edge("validate_input", "retrieve_docs")
    workflow.add_edge("retrieve_docs", "check_quality")
    
    # CONDITIONAL ROUTING after quality check (Phase 2)
    workflow.add_conditional_edges(
        "check_quality",
        route_after_quality_check,
        {
            "generate_answer": "generate_answer",
            "retry_retrieval": "retry_retrieval",
            "refuse": "refuse"
        }
    )
    
    # After retry, check quality again (creates retry loop)
    workflow.add_edge("retry_retrieval", "check_quality")
    
    # VALIDATION LOOP (Phase 3)
    workflow.add_edge("generate_answer", "validate_grounding")
    
    workflow.add_conditional_edges(
        "validate_grounding",
        route_after_validation,
        {
            "finalize": "finalize",
            "retry_generation": "retry_generation"
        }
    )
    
    # After retry generation, validate again (creates validation loop)
    workflow.add_edge("retry_generation", "validate_grounding")
    
    # Success path
    workflow.add_edge("finalize", "format_output")
    workflow.add_edge("format_output", END)
    
    # Failure path
    workflow.add_edge("refuse", END)
    
    # Compile
    app = workflow.compile()
    
    return app


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def ask_question(question: str):
    """Ask a question using the LangGraph RAG workflow"""
    
    print("\n" + "="*60)
    print("LANGGRAPH RAG WORKFLOW - PHASE 1")
    print("="*60)
    print(f"Question: {question}")
    
    # Create workflow
    app = create_rag_workflow()
    
    # Initial state
    initial_state: RAGState = {
        'question': question,
        'retrieved_docs': [],
        'retrieval_score': 0.0,
        'draft_answer': '',
        'final_answer': '',
        'citations': [],
        'confidence': 0.0,
        'retry_count': 0,
        'generation_retry_count': 0,
        'workflow_path': [],
        'route_decision': None,
        'original_question': '',
        'expanded_query': None,
        'validation_score': 0.0,
        'validation_passed': False,
        'error': None
    }
    
    # Execute workflow
    final_state = app.invoke(initial_state)
    
    # Display results
    print(f"\n{'='*60}")
    print("FINAL RESULT")
    print(f"{'='*60}")
    print(f"\n{final_state['final_answer']}")
    print(f"\n{'─'*60}")
    print(f"Confidence: {final_state['confidence']}/10")
    print(f"Validation Score: {final_state.get('validation_score', 0.0)}/10")
    print(f"Citations: {len(final_state['citations'])}")
    print(f"Retrieval Score: {final_state['retrieval_score']:.4f}")
    print(f"Retrieval Retries: {final_state['retry_count']}")
    print(f"Generation Retries: {final_state.get('generation_retry_count', 0)}")
    print(f"Route Taken: {final_state.get('route_decision', 'N/A')}")
    if final_state.get('expanded_query'):
        print(f"Query Expanded: Yes")
    print(f"Workflow: {' → '.join(final_state['workflow_path'])}")
    
    return final_state


if __name__ == "__main__":
    # Test with different scenarios
    print("\n" + "="*80)
    print("TESTING PHASE 3: ANSWER VALIDATION & QUALITY CONTROL")
    print("="*80)
    
    # Test 1: High quality question (should pass validation)
    print("\n1️⃣ HIGH QUALITY TEST (should pass validation)")
    question1 = "How many days of annual leave do I get?"
    result1 = ask_question(question1)
    
    # Test 2: Question that might need validation retry
    print("\n\n2️⃣ VALIDATION TEST")
    question2 = "Can I carry forward unused leave?"
    result2 = ask_question(question2)
