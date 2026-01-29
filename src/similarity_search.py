"""
HR Policy Similarity Search using Cosine Similarity
Week 2, Tasks 5-6: In-memory storage + similarity search

This module implements cosine similarity search to find
the most relevant chunks for a given user query.
"""

import os
import numpy as np
from dotenv import load_dotenv
from langchain_openai import AzureOpenAIEmbeddings
from typing import List, Dict, Any, Tuple

# Import our previous modules
from document_loader import HRPolicyDocumentLoader
from document_chunker import HRPolicyChunker
from embedding_generator import HRPolicyEmbeddingGenerator


class HRPolicySimilaritySearch:
    """
    Implements cosine similarity search over embedded HR policy chunks.
    
    Uses in-memory storage (list of dicts) for simplicity in Week 2.
    Next week we'll upgrade to a proper vector database.
    """
    
    def __init__(self, embedded_chunks: List[Dict[str, Any]] = None):
        """
        Initialize similarity search with embedded chunks.
        
        Args:
            embedded_chunks: List of dicts containing text, embedding, metadata
        """
        # Load environment for embeddings
        load_dotenv()
        
        # Store embedded chunks in memory
        self.embedded_chunks = embedded_chunks if embedded_chunks else []
        
        # Initialize embedding model for query encoding
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        )
        
        print(f"✅ Similarity search initialized with {len(self.embedded_chunks)} chunks")
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Cosine similarity = (A · B) / (||A|| × ||B||)
        Since our vectors are already normalized (L2 norm = 1),
        this simplifies to just the dot product.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Similarity score between -1 and 1 (higher is more similar)
        """
        # Convert to numpy arrays if not already
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        
        # For normalized vectors, cosine similarity = dot product
        # This is faster than the full formula
        similarity = np.dot(v1, v2)
        
        return float(similarity)
    
    def search(
        self, 
        query: str, 
        top_k: int = 5,
        min_score: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Search for the most similar chunks to the query.
        
        Args:
            query: User's question or search query
            top_k: Number of top results to return
            min_score: Minimum similarity score threshold (0-1)
            
        Returns:
            List of dicts with chunk info + similarity scores, sorted by score
        """
        print(f"\n{'=' * 80}")
        print(f"🔍 SIMILARITY SEARCH")
        print(f"{'=' * 80}")
        print(f"Query: \"{query}\"")
        print(f"Top K: {top_k}")
        print(f"Min Score: {min_score}")
        print(f"{'=' * 80}")
        
        # Step 1: Generate embedding for the query
        print(f"\n1️⃣ Generating query embedding...")
        query_embedding = self.embeddings.embed_query(query)
        query_vector = np.array(query_embedding)
        print(f"   ✅ Query embedded: {len(query_embedding)} dimensions")
        
        # Step 2: Calculate similarity with all chunks
        print(f"\n2️⃣ Calculating similarities with {len(self.embedded_chunks)} chunks...")
        similarities = []
        
        for chunk in self.embedded_chunks:
            chunk_vector = np.array(chunk['embedding'])
            score = self.cosine_similarity(query_vector, chunk_vector)
            
            # Only include if above threshold
            if score >= min_score:
                similarities.append({
                    'chunk_id': chunk['id'],
                    'score': score,
                    'text': chunk['text'],
                    'metadata': chunk['metadata']
                })
        
        print(f"   ✅ Calculated {len(similarities)} similarities")
        print(f"   📊 Scores above threshold: {len(similarities)}/{len(self.embedded_chunks)}")
        
        # Step 3: Sort by similarity score (descending)
        print(f"\n3️⃣ Sorting results by relevance...")
        similarities.sort(key=lambda x: x['score'], reverse=True)
        
        # Step 4: Return top K results
        top_results = similarities[:top_k]
        print(f"   ✅ Returning top {len(top_results)} results")
        
        return top_results
    
    def display_results(self, results: List[Dict[str, Any]]):
        """
        Display search results in a readable format.
        
        Args:
            results: List of search results from search()
        """
        print(f"\n{'=' * 80}")
        print(f"📋 SEARCH RESULTS ({len(results)} found)")
        print(f"{'=' * 80}")
        
        if not results:
            print("No results found matching your query.")
            return
        
        for i, result in enumerate(results, 1):
            metadata = result['metadata']
            score = result['score']
            text = result['text']
            
            print(f"\n{'─' * 80}")
            print(f"Rank #{i} | Similarity: {score:.4f} ({score * 100:.2f}%)")
            print(f"{'─' * 80}")
            print(f"📄 Source: {metadata['source_document']}")
            print(f"🏷️  Policy ID: {metadata['policy_id']}")
            print(f"📌 Topic: {metadata['topic']}")
            print(f"📦 Chunk: {metadata['chunk_index'] + 1}/{metadata['total_chunks']}")
            print(f"\n📝 Content Preview (first 400 chars):")
            print(f"{'-' * 80}")
            preview = text[:400] + "..." if len(text) > 400 else text
            print(preview)
            print(f"{'-' * 80}")
        
        print(f"\n{'=' * 80}")
    
    def analyze_search_quality(self, query: str, results: List[Dict[str, Any]]):
        """
        Analyze the quality of search results.
        
        Args:
            query: Original query
            results: Search results
        """
        print(f"\n{'=' * 80}")
        print(f"📊 SEARCH QUALITY ANALYSIS")
        print(f"{'=' * 80}")
        
        if not results:
            print("No results to analyze.")
            return
        
        scores = [r['score'] for r in results]
        
        print(f"\nScore Statistics:")
        print(f"  Highest Score: {max(scores):.4f}")
        print(f"  Lowest Score: {min(scores):.4f}")
        print(f"  Average Score: {np.mean(scores):.4f}")
        print(f"  Score Range: {max(scores) - min(scores):.4f}")
        
        # Document diversity
        sources = [r['metadata']['source_document'] for r in results]
        unique_sources = set(sources)
        
        print(f"\nDocument Diversity:")
        print(f"  Unique Documents: {len(unique_sources)}/{len(results)}")
        print(f"  Documents in Results:")
        for source in unique_sources:
            count = sources.count(source)
            print(f"    - {source}: {count} chunks")
        
        # Score distribution
        high_conf = sum(1 for s in scores if s >= 0.8)
        med_conf = sum(1 for s in scores if 0.6 <= s < 0.8)
        low_conf = sum(1 for s in scores if s < 0.6)
        
        print(f"\nConfidence Distribution:")
        print(f"  High (≥0.8): {high_conf} results")
        print(f"  Medium (0.6-0.8): {med_conf} results")
        print(f"  Low (<0.6): {low_conf} results")
        
        print(f"{'=' * 80}")


def demo_queries(search_engine: HRPolicySimilaritySearch):
    """
    Demonstrate similarity search with various sample queries.
    
    Args:
        search_engine: Initialized similarity search engine
    """
    print("\n" + "=" * 80)
    print("🎯 DEMO: TESTING SIMILARITY SEARCH WITH SAMPLE QUERIES")
    print("=" * 80)
    
    # Sample queries covering different topics
    demo_questions = [
        {
            "query": "How many sick leaves can I take per year?",
            "topic": "Leave Policy"
        },
        {
            "query": "What is the work from home policy?",
            "topic": "WFH Policy"
        },
        {
            "query": "How do I claim my medical expenses?",
            "topic": "OPD Claims"
        },
        {
            "query": "What happens if I'm late to work?",
            "topic": "Attendance"
        },
        {
            "query": "What is the probation period duration?",
            "topic": "Probation"
        }
    ]
    
    for i, question in enumerate(demo_questions, 1):
        print(f"\n{'#' * 80}")
        print(f"DEMO QUERY {i}/{len(demo_questions)}: {question['topic']}")
        print(f"{'#' * 80}")
        
        # Search
        results = search_engine.search(
            query=question['query'],
            top_k=3,  # Get top 3 results for demo
            min_score=0.5  # Only show reasonably relevant results
        )
        
        # Display
        search_engine.display_results(results)
        
        # Analyze
        search_engine.analyze_search_quality(question['query'], results)
        
        print("\n")


def main():
    """
    Main function to demonstrate similarity search.
    """
    print("🚀 HR Policy Similarity Search - Week 2 Final Task")
    print("=" * 80)
    print()
    
    try:
        # Step 1: Load and prepare data (using our previous pipeline)
        print("STEP 1: Loading Documents")
        print("-" * 80)
        loader = HRPolicyDocumentLoader()
        documents = loader.load_documents()
        print(f"✅ Loaded {len(documents)} documents\n")
        
        print("=" * 80)
        print("STEP 2: Chunking Documents")
        print("-" * 80)
        chunker = HRPolicyChunker(chunk_size=1000, chunk_overlap=150)
        chunks = chunker.chunk_documents(documents)
        print(f"✅ Created {len(chunks)} chunks\n")
        
        print("=" * 80)
        print("STEP 3: Generating Embeddings")
        print("-" * 80)
        embedding_gen = HRPolicyEmbeddingGenerator()
        embedded_chunks = embedding_gen.generate_embeddings(chunks)
        print(f"✅ Generated {len(embedded_chunks)} embeddings\n")
        
        # Step 2: Initialize similarity search
        print("=" * 80)
        print("STEP 4: Initializing Similarity Search Engine")
        print("-" * 80)
        search_engine = HRPolicySimilaritySearch(embedded_chunks)
        print()
        
        # Step 3: Run demo queries
        print("=" * 80)
        print("STEP 5: Running Demo Queries")
        print("-" * 80)
        demo_queries(search_engine)
        
        # Interactive mode
        print("\n" + "=" * 80)
        print("💡 TRY YOUR OWN QUERY")
        print("=" * 80)
        
        user_query = input("\nEnter your question (or press Enter to skip): ").strip()
        
        if user_query:
            results = search_engine.search(user_query, top_k=5, min_score=0.5)
            search_engine.display_results(results)
            search_engine.analyze_search_quality(user_query, results)
        
        print("\n" + "=" * 80)
        print("✅ WEEK 2 COMPLETED! 🎉")
        print("=" * 80)
        print(f"📊 What we built:")
        print(f"   ✅ Document Loading: {len(documents)} policies loaded")
        print(f"   ✅ Text Chunking: {len(chunks)} chunks created")
        print(f"   ✅ Embeddings: {len(embedded_chunks)} vectors generated")
        print(f"   ✅ In-Memory Storage: List of dicts with metadata")
        print(f"   ✅ Similarity Search: Cosine similarity with top-k retrieval")
        print()
        print(f"🎯 Ready for Week 3: Vector Databases & Advanced Retrieval!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
