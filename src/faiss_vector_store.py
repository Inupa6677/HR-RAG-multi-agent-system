"""
FAISS Vector Store Implementation
Week 3, Tasks 1-2: Set up FAISS and migrate embeddings

This module implements a persistent vector database using FAISS
with metadata support for filtering and citation extraction.
"""

import os
import json
import pickle
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dotenv import load_dotenv
from langchain_openai import AzureOpenAIEmbeddings

# Import our previous modules
from document_loader import HRPolicyDocumentLoader
from document_chunker import HRPolicyChunker
from embedding_generator import HRPolicyEmbeddingGenerator


class FAISSVectorStore:
    """
    FAISS-based vector store with metadata support.
    
    Features:
    - Persistent storage of vectors and metadata
    - Fast similarity search using FAISS
    - Metadata filtering
    - Citation extraction
    """
    
    def __init__(self, dimension: int = 1536, persist_directory: str = "./faiss_db"):
        """
        Initialize FAISS vector store.
        
        Args:
            dimension: Embedding vector dimension (1536 for text-embedding-3-small)
            persist_directory: Directory to save FAISS index and metadata
        """
        self.dimension = dimension
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize FAISS index
        # Using IndexFlatL2 for exact search (best for learning/small datasets)
        self.index = faiss.IndexFlatL2(dimension)
        
        # Add ID mapping to track which vector belongs to which chunk
        self.index = faiss.IndexIDMap(self.index)
        
        # Store metadata separately (FAISS only handles vectors)
        self.metadata_store: Dict[int, Dict[str, Any]] = {}
        self.id_to_text: Dict[int, str] = {}
        
        # Initialize Azure OpenAI for query embedding
        load_dotenv()
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        )
        
        print(f"✅ FAISS Vector Store initialized")
        print(f"   Dimension: {self.dimension}")
        print(f"   Index Type: IndexFlatL2 (exact search)")
        print(f"   Persist Directory: {self.persist_directory}")
    
    def add_embeddings(self, embedded_chunks: List[Dict[str, Any]]):
        """
        Add embedded chunks to FAISS index.
        
        Args:
            embedded_chunks: List of dicts with 'id', 'embedding', 'text', 'metadata'
        """
        print(f"\n📦 Adding {len(embedded_chunks)} embeddings to FAISS index...")
        
        # Prepare data
        vectors = []
        ids = []
        
        for chunk in embedded_chunks:
            chunk_id = chunk['id']
            embedding = chunk['embedding']
            text = chunk['text']
            metadata = chunk['metadata']
            
            # Collect vectors and IDs
            vectors.append(embedding)
            ids.append(chunk_id)
            
            # Store metadata and text separately
            self.metadata_store[chunk_id] = metadata
            self.id_to_text[chunk_id] = text
        
        # Convert to numpy arrays
        vectors_array = np.array(vectors, dtype=np.float32)
        ids_array = np.array(ids, dtype=np.int64)
        
        # Add to FAISS index
        self.index.add_with_ids(vectors_array, ids_array)
        
        print(f"✅ Added {len(embedded_chunks)} vectors to index")
        print(f"   Total vectors in index: {self.index.ntotal}")
    
    def save(self, index_name: str = "hr_policies"):
        """
        Save FAISS index and metadata to disk.
        
        Args:
            index_name: Name for the saved index files
        """
        print(f"\n💾 Saving FAISS index to disk...")
        
        # Save FAISS index
        index_path = self.persist_directory / f"{index_name}.index"
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        metadata_path = self.persist_directory / f"{index_name}_metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'metadata_store': self.metadata_store,
                'id_to_text': self.id_to_text
            }, f)
        
        print(f"✅ Saved FAISS index: {index_path}")
        print(f"✅ Saved metadata: {metadata_path}")
        print(f"   Index size: {index_path.stat().st_size / 1024:.2f} KB")
        print(f"   Metadata size: {metadata_path.stat().st_size / 1024:.2f} KB")
    
    def load(self, index_name: str = "hr_policies"):
        """
        Load FAISS index and metadata from disk.
        
        Args:
            index_name: Name of the saved index files
        """
        print(f"\n📂 Loading FAISS index from disk...")
        
        # Load FAISS index
        index_path = self.persist_directory / f"{index_name}.index"
        self.index = faiss.read_index(str(index_path))
        
        # Load metadata
        metadata_path = self.persist_directory / f"{index_name}_metadata.pkl"
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            self.metadata_store = data['metadata_store']
            self.id_to_text = data['id_to_text']
        
        print(f"✅ Loaded FAISS index: {index_path}")
        print(f"✅ Loaded metadata for {len(self.metadata_store)} chunks")
        print(f"   Total vectors: {self.index.ntotal}")
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks with optional metadata filtering.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            filters: Dict of metadata filters (e.g., {'policy_id': 'HR-LEAVE-001'})
            
        Returns:
            List of search results with scores, text, and metadata
        """
        print(f"\n{'=' * 80}")
        print(f"🔍 FAISS SIMILARITY SEARCH")
        print(f"{'=' * 80}")
        print(f"Query: \"{query}\"")
        print(f"Top K: {top_k}")
        if filters:
            print(f"Filters: {filters}")
        print(f"{'=' * 80}")
        
        # Generate query embedding
        print(f"\n1️⃣ Generating query embedding...")
        query_embedding = self.embeddings.embed_query(query)
        query_vector = np.array([query_embedding], dtype=np.float32)
        
        # Search in FAISS (get more results if filtering)
        search_k = top_k * 10 if filters else top_k
        print(f"\n2️⃣ Searching FAISS index (retrieving top {search_k})...")
        
        distances, indices = self.index.search(query_vector, search_k)
        
        # Process results
        print(f"\n3️⃣ Processing results...")
        results = []
        
        for distance, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty results
                continue
            
            chunk_id = int(idx)
            
            # Apply metadata filters
            if filters:
                metadata = self.metadata_store[chunk_id]
                match = all(
                    metadata.get(key) == value 
                    for key, value in filters.items()
                )
                if not match:
                    continue
            
            # Calculate similarity score from L2 distance
            # L2 distance to cosine similarity approximation
            similarity = 1.0 / (1.0 + float(distance))
            
            results.append({
                'chunk_id': chunk_id,
                'score': similarity,
                'distance': float(distance),
                'text': self.id_to_text[chunk_id],
                'metadata': self.metadata_store[chunk_id]
            })
            
            # Stop when we have enough results
            if len(results) >= top_k:
                break
        
        print(f"✅ Found {len(results)} results")
        if filters:
            print(f"   (After filtering from {search_k} candidates)")
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dict with statistics
        """
        stats = {
            'total_vectors': self.index.ntotal,
            'dimension': self.dimension,
            'total_metadata': len(self.metadata_store)
        }
        
        # Count by policy
        policy_counts = {}
        topic_counts = {}
        
        for metadata in self.metadata_store.values():
            policy_id = metadata.get('policy_id', 'UNKNOWN')
            topic = metadata.get('topic', 'unknown')
            
            policy_counts[policy_id] = policy_counts.get(policy_id, 0) + 1
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        stats['by_policy'] = policy_counts
        stats['by_topic'] = topic_counts
        
        return stats


def main():
    """
    Main function to demonstrate FAISS vector store.
    """
    print("🚀 FAISS Vector Store - Week 3 Implementation")
    print("=" * 80)
    print()
    
    try:
        # Step 1: Load and prepare data from Week 2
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
        
        # Step 2: Create FAISS vector store
        print("=" * 80)
        print("STEP 4: Creating FAISS Vector Store")
        print("-" * 80)
        vector_store = FAISSVectorStore(dimension=1536)
        print()
        
        # Step 3: Add embeddings to FAISS
        print("=" * 80)
        print("STEP 5: Adding Embeddings to FAISS")
        print("-" * 80)
        vector_store.add_embeddings(embedded_chunks)
        
        # Step 4: Save to disk
        print("=" * 80)
        print("STEP 6: Saving to Disk")
        print("-" * 80)
        vector_store.save("hr_policies")
        
        # Step 5: Display statistics
        print("\n" + "=" * 80)
        print("📊 VECTOR STORE STATISTICS")
        print("=" * 80)
        stats = vector_store.get_statistics()
        
        print(f"\nOverall:")
        print(f"  Total Vectors: {stats['total_vectors']}")
        print(f"  Dimension: {stats['dimension']}")
        
        print(f"\nBy Policy:")
        for policy_id, count in sorted(stats['by_policy'].items()):
            print(f"  {policy_id}: {count} chunks")
        
        print(f"\nBy Topic:")
        for topic, count in sorted(stats['by_topic'].items()):
            print(f"  {topic}: {count} chunks")
        
        # Step 6: Test basic search
        print("\n" + "=" * 80)
        print("STEP 7: Testing Search (No Filters)")
        print("-" * 80)
        
        results = vector_store.search(
            query="How many sick leaves can I take?",
            top_k=3
        )
        
        print(f"\n📋 Search Results:")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. Score: {result['score']:.4f} | Policy: {result['metadata']['policy_id']}")
            print(f"   Source: {result['metadata']['source_document']}")
            print(f"   Preview: {result['text'][:150]}...")
        
        # Step 7: Test with filters
        print("\n" + "=" * 80)
        print("STEP 8: Testing Search WITH Metadata Filters")
        print("-" * 80)
        
        results = vector_store.search(
            query="What are the rules?",
            top_k=3,
            filters={'policy_id': 'HR-WFH-003'}  # Only WFH policy
        )
        
        print(f"\n📋 Filtered Search Results (WFH Policy Only):")
        for i, result in enumerate(results, 1):
            print(f"\n{i}. Score: {result['score']:.4f} | Policy: {result['metadata']['policy_id']}")
            print(f"   Source: {result['metadata']['source_document']}")
            print(f"   Preview: {result['text'][:150]}...")
        
        print("\n" + "=" * 80)
        print("✅ FAISS VECTOR STORE SETUP COMPLETE!")
        print("=" * 80)
        print(f"📊 Summary:")
        print(f"   - {stats['total_vectors']} vectors indexed")
        print(f"   - Metadata filtering: ✅ Working")
        print(f"   - Persistent storage: ✅ Saved to disk")
        print(f"   - Ready for Week 3 tasks!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
