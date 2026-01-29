"""
HR Policy RAG System using LangChain
Week 4, Goal 1: Integrate FAISS retriever with GPT-4o (LangChain RetrievalQA)

This module implements a complete RAG system that:
1. Loads our FAISS vector store from Week 3
2. Converts it to LangChain retriever interface
3. Combines retriever with GPT-4o for answer generation
4. Returns answers with source citations
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from typing import Dict, List, Any, Optional
import time

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# LangChain imports
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Import our FAISS vector store from Week 3
from faiss_vector_store import FAISSVectorStore

# Import Week 4 Prompt Manager
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from prompts import PromptManager

# Import Week 4 Citation System
from citation_system import CitationExtractor

# Import Week 4 Edge Case Handler
from edge_case_handler import EdgeCaseHandler, EdgeCaseType


class HRPolicyRAG:
    """
    Complete RAG system for HR policy question answering.
    
    Combines FAISS retrieval with GPT-4o generation to provide
    accurate, grounded answers with source citations.
    """
    
    def __init__(
        self,
        vector_store_path: str = "faiss_db",
        index_name: str = "hr_policies",
        top_k: int = 3,
        temperature: float = 0.0,
        prompt_version: str = "v4_professional"
    ):
        """
        Initialize the RAG system.
        
        Args:
            vector_store_path: Path to FAISS database directory
            index_name: Name of the FAISS index
            top_k: Number of chunks to retrieve
            temperature: LLM temperature (0.0 = deterministic)
            prompt_version: Prompt version to use (v1_basic, v2_citations, v3_strict, v4_professional)
        """
        print("🚀 Initializing HR Policy RAG System")
        print("=" * 80)
        
        # Load environment variables
        load_dotenv()
        
        # Configuration
        self.vector_store_path = Path(vector_store_path)
        self.index_name = index_name
        self.top_k = top_k
        self.temperature = temperature
        self.prompt_version = prompt_version
        
        # Step 1: Load FAISS vector store
        print("\n📦 STEP 1: Loading FAISS Vector Store")
        print("-" * 80)
        self.faiss_store = self._load_faiss_store()
        
        # Step 2: Initialize embeddings (needed for LangChain integration)
        print("\n🔧 STEP 2: Initializing Azure OpenAI Embeddings")
        print("-" * 80)
        self.embeddings = self._initialize_embeddings()
        
        # Step 3: Convert FAISS to LangChain retriever
        print("\n🔗 STEP 3: Converting FAISS to LangChain Retriever")
        print("-" * 80)
        self.retriever = self._create_retriever()
        
        # Step 4: Initialize GPT-4o LLM
        print("\n🤖 STEP 4: Initializing GPT-4o LLM")
        print("-" * 80)
        self.llm = self._initialize_llm()
        
        # Step 5: Initialize Prompt Manager
        print("\n📝 STEP 5: Initializing Prompt Manager")
        print("-" * 80)
        self.prompt_manager = self._initialize_prompt_manager()
        
        # Step 6: Initialize Citation Extractor
        print("\n📎 STEP 6: Initializing Citation System")
        print("-" * 80)
        self.citation_extractor = CitationExtractor()
        print("✅ Citation system initialized")
        
        # Step 7: Initialize Edge Case Handler
        print("\n🛡️  STEP 7: Initializing Edge Case Handler")
        print("-" * 80)
        self.edge_case_handler = EdgeCaseHandler()
        print("✅ Edge case handler initialized")
        
        # Step 8: Create RetrievalQA chain
        print("\n⛓️  STEP 8: Building RetrievalQA Chain")
        print("-" * 80)
        self.qa_chain = self._create_qa_chain()
        
        print("\n" + "=" * 80)
        print("✅ RAG System Initialized Successfully!")
        print("=" * 80)
    
    def _load_faiss_store(self) -> FAISSVectorStore:
        """
        Load our existing FAISS vector store from Week 3.
        
        Returns:
            FAISSVectorStore instance with loaded index
        """
        print(f"Loading from: {self.vector_store_path}")
        
        # Create FAISS store instance with the persist directory
        store = FAISSVectorStore(
            dimension=1536,
            persist_directory=str(self.vector_store_path)
        )
        
        # Load the saved index (only needs index_name parameter)
        store.load(index_name=self.index_name)
        
        print(f"✅ Loaded FAISS index with {store.index.ntotal} vectors")
        
        return store
    
    def _initialize_embeddings(self) -> AzureOpenAIEmbeddings:
        """
        Initialize Azure OpenAI embeddings for LangChain.
        
        This is needed for LangChain's retriever to embed queries.
        
        Returns:
            AzureOpenAIEmbeddings instance
        """
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        
        print(f"Endpoint: {endpoint}")
        print(f"Deployment: {deployment}")
        print(f"API Version: {api_version}")
        
        embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            azure_deployment=deployment,
            chunk_size=16
        )
        
        print("✅ Embeddings initialized")
        
        return embeddings
    
    def _create_retriever(self):
        """
        Convert FAISS store to LangChain retriever interface.
        
        LangChain's RetrievalQA expects a retriever with:
        - get_relevant_documents(query) method
        - Returns List[Document]
        
        We'll create a custom retriever that wraps our FAISS store.
        
        Returns:
            Custom retriever instance
        """
        print(f"Creating retriever with top_k={self.top_k}")
        
        # Create custom retriever class
        class FAISSRetriever:
            """Custom retriever that wraps our FAISS vector store."""
            
            def __init__(self, faiss_store, embeddings, top_k):
                self.faiss_store = faiss_store
                self.embeddings = embeddings
                self.top_k = top_k
            
            def get_relevant_documents(self, query: str) -> List[Document]:
                """
                Retrieve relevant documents for a query.
                
                Args:
                    query: User question
                
                Returns:
                    List of LangChain Document objects
                """
                # Search FAISS (it handles embedding internally)
                results = self.faiss_store.search(
                    query=query,
                    top_k=self.top_k
                )
                
                # Convert to LangChain Documents
                documents = []
                for result in results:
                    doc = Document(
                        page_content=result['text'],
                        metadata={
                            'policy_id': result['metadata'].get('policy_id', 'UNKNOWN'),
                            'source_document': result['metadata'].get('source_document', 'unknown'),
                            'topic': result['metadata'].get('topic', 'unknown'),
                            'chunk_index': result['metadata'].get('chunk_index', 0),
                            'score': result['score']
                        }
                    )
                    documents.append(doc)
                
                return documents
            
            async def aget_relevant_documents(self, query: str) -> List[Document]:
                """Async version (required by LangChain interface)."""
                return self.get_relevant_documents(query)
        
        retriever = FAISSRetriever(
            faiss_store=self.faiss_store,
            embeddings=self.embeddings,
            top_k=self.top_k
        )
        
        print("✅ Retriever created")
        
        return retriever
    
    def _initialize_llm(self) -> AzureChatOpenAI:
        """
        Initialize GPT-4o for answer generation.
        
        Returns:
            AzureChatOpenAI instance configured for factual answering
        """
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
        
        print(f"Endpoint: {endpoint}")
        print(f"Deployment: {deployment}")
        print(f"Temperature: {self.temperature} (deterministic)")
        
        llm = AzureChatOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            azure_deployment=deployment,
            temperature=self.temperature,  # 0.0 = deterministic, factual
            max_tokens=500  # Limit response length
        )
        
        print("✅ LLM initialized (GPT-4o)")
        
        return llm
    
    def _initialize_prompt_manager(self) -> PromptManager:
        """
        Initialize the Prompt Manager for version control.
        
        Returns:
            PromptManager instance
        """
        print(f"Default version: {self.prompt_version}")
        
        manager = PromptManager(default_version=self.prompt_version)
        
        return manager
    
    def _create_qa_chain(self):
        """
        Create QA chain using LCEL (LangChain Expression Language).
        
        The chain:
        1. Takes user question
        2. Retrieves relevant chunks via retriever
        3. Formats chunks as context
        4. Sends to LLM with prompt
        5. Returns answer
        
        Returns:
            Runnable chain instance
        """
        # Get prompt template from PromptManager
        print(f"Using prompt version: {self.prompt_version}")
        prompt = self.prompt_manager.get_prompt_template()
        
        print("Creating QA chain using LCEL...")
        print(f"Chain: retriever → format_docs → prompt → llm → parser")
        
        def format_docs(docs):
            """Format documents as context string."""
            return "\n\n".join([doc.page_content for doc in docs])
        
        # Build chain using LCEL
        # retriever | format_docs | prompt | llm | output_parser
        chain = (
            {
                "context": lambda x: format_docs(self.retriever.get_relevant_documents(x["question"])),
                "question": lambda x: x["question"]
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print("✅ QA chain created using LCEL")
        
        # Store retriever separately for source documents
        self.chain = chain
        
        return chain
    
    def ask(self, question: str, prompt_version: Optional[str] = None) -> Dict[str, Any]:
        """
        Ask a question and get an answer with sources.
        
        Args:
            question: User's question
            prompt_version: Optional prompt version to use (overrides default)
        
        Returns:
            Dictionary with:
            - answer: Generated answer text
            - sources: List of source documents
            - metadata: Additional info (scores, timing, prompt version)
        """
        print(f"\n{'=' * 80}")
        print(f"❓ QUESTION: {question}")
        print(f"{'=' * 80}")
        
        # Switch prompt version if specified
        if prompt_version and prompt_version != self.prompt_manager.current_version:
            print(f"\n🔄 Switching to prompt version: {prompt_version}")
            self.prompt_manager.switch_version(prompt_version)
            # Rebuild the chain with new prompt
            self.qa_chain = self._create_qa_chain()
        
        # Display current prompt version
        version_info = self.prompt_manager.get_version_info()
        print(f"📝 Using prompt: {version_info['name']}")
        
        start_time = time.time()
        
        # Retrieve source documents first
        print("\n🔍 Retrieving relevant context...")
        source_docs = self.retriever.get_relevant_documents(question)
        
        # Extract relevance scores
        retrieval_scores = [doc.metadata.get('score', 0) for doc in source_docs]
        
        # Check for edge cases BEFORE generating answer
        print("🛡️  Checking for edge cases...")
        edge_case_type, edge_case_metadata = self.edge_case_handler.detect_edge_case(
            question, source_docs, retrieval_scores
        )
        
        # If edge case detected, return early with refusal/clarification
        if edge_case_type != EdgeCaseType.NONE:
            print(f"⚠️  Edge case detected: {edge_case_type.value}")
            answer = self.edge_case_handler.format_edge_case_response(
                edge_case_type, edge_case_metadata
            )
            elapsed_time = time.time() - start_time
            
            # Return without citations (no answer generated)
            return {
                'question': question,
                'answer': answer,
                'sources': source_docs,
                'citations': [],
                'citation_validation': {'valid': True, 'used_citations': [], 'unused_citations': [], 'invalid_citations': [], 'citation_coverage': 0},
                'edge_case': {
                    'detected': True,
                    'type': edge_case_type.value,
                    'metadata': edge_case_metadata
                },
                'metadata': {
                    'num_sources': len(source_docs),
                    'response_time': elapsed_time,
                    'retrieval_scores': retrieval_scores,
                    'prompt_version': self.prompt_manager.current_version,
                    'prompt_name': version_info['name'],
                    'citation_coverage': 0
                }
            }
        
        print("✅ No edge cases detected, proceeding with answer generation")
        
        # Generate answer using the chain
        print("🤖 Generating answer...")
        answer = self.qa_chain.invoke({"question": question})
        
        elapsed_time = time.time() - start_time
        
        print(f"\n✅ Answer generated in {elapsed_time:.2f} seconds")
        print(f"📚 Used {len(source_docs)} source documents")
        
        # Extract and validate citations
        citations = self.citation_extractor.extract_citations(source_docs)
        validation = self.citation_extractor.validate_citations(answer, citations)
        
        # Format response
        response = {
            'question': question,
            'answer': answer,
            'sources': source_docs,
            'citations': citations,
            'citation_validation': validation,
            'edge_case': {
                'detected': False,
                'type': None,
                'metadata': {}
            },
            'metadata': {
                'num_sources': len(source_docs),
                'response_time': elapsed_time,
                'retrieval_scores': retrieval_scores,
                'prompt_version': self.prompt_manager.current_version,
                'prompt_name': version_info['name'],
                'citation_coverage': validation['citation_coverage']
            }
        }
        
        return response
    
    def display_response(self, response: Dict[str, Any]):
        """
        Display the response in a formatted way with citations.
        
        Args:
            response: Response dictionary from ask()
        """
        # Check if edge case was detected
        edge_case = response.get('edge_case', {})
        if edge_case.get('detected', False):
            print("\n" + "=" * 80)
            print(f"⚠️  EDGE CASE DETECTED: {edge_case['type'].upper()}")
            print("=" * 80)
        
        print("\n" + "=" * 80)
        print("📝 ANSWER")
        print("=" * 80)
        print(response['answer'])
        
        # Display edge case details if detected
        if edge_case.get('detected', False):
            print("\n" + "=" * 80)
            print("🛡️  EDGE CASE DETAILS")
            print("=" * 80)
            print(f"Type: {edge_case['type']}")
            edge_metadata = edge_case.get('metadata', {})
            if edge_metadata:
                for key, value in edge_metadata.items():
                    print(f"{key}: {value}")
        
        # Display citations section (only if not edge case)
        if not edge_case.get('detected', False):
            citations = response.get('citations', [])
            if citations:
                print(self.citation_extractor.format_citations_section(citations))
                
                # Show citation validation
                validation = response.get('citation_validation', {})
                if validation:
                    print("\n" + "=" * 80)
                    print("✅ CITATION VALIDATION")
                    print("=" * 80)
                    print(f"Citation Coverage: {validation['citation_coverage']:.0%}")
                    print(f"Used Citations: {validation['used_citations']}")
                    if validation['unused_citations']:
                        print(f"⚠️  Unused Sources: {validation['unused_citations']}")
                    if validation['invalid_citations']:
                        print(f"❌ Invalid Citations: {validation['invalid_citations']}")
        
        # Display metadata
        metadata = response['metadata']
        print("\n" + "=" * 80)
        print("⏱️  METADATA")
        print("=" * 80)
        print(f"Response Time: {metadata['response_time']:.2f} seconds")
        print(f"Number of Sources: {metadata['num_sources']}")
        print(f"Prompt Version: {metadata.get('prompt_name', 'Unknown')}")
        
        # Calculate average relevance
        scores = metadata['retrieval_scores']
        if scores:
            avg_relevance = (1 - sum(scores) / len(scores)) * 100
            print(f"Average Relevance: {avg_relevance:.1f}%")
        
        print("=" * 80)


def main():
    """
    Main function to demonstrate Goal 1: Basic RAG integration.
    """
    print("🎯 WEEK 4, GOAL 1: FAISS + GPT-4o RAG Integration")
    print("=" * 80)
    print()
    
    try:
        # Initialize RAG system
        rag = HRPolicyRAG(
            vector_store_path="faiss_db",
            index_name="hr_policies",
            top_k=3,
            temperature=0.0
        )
        
        # Test questions
        test_questions = [
            "How many sick leaves can I take per year?",
            "What is the work from home policy?",
            "How long is the probation period?"
        ]
        
        print("\n\n" + "=" * 80)
        print("🧪 TESTING RAG SYSTEM")
        print("=" * 80)
        
        for question in test_questions:
            # Ask question
            response = rag.ask(question)
            
            # Display response
            rag.display_response(response)
            
            print("\n" + "-" * 80 + "\n")
        
        print("\n" + "=" * 80)
        print("✅ GOAL 1 COMPLETE: FAISS + GPT-4o Integration Working!")
        print("=" * 80)
        print("\n🎓 What We Learned:")
        print("1. ✅ Loaded existing FAISS vector store from Week 3")
        print("2. ✅ Created custom retriever wrapping FAISS for LangChain")
        print("3. ✅ Initialized GPT-4o with temperature=0.0 (deterministic)")
        print("4. ✅ Built RetrievalQA chain combining retrieval + generation")
        print("5. ✅ Generated answers with source citations")
        print("\n🎯 Next Goal: Engineer prompts for better grounding and citations")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
