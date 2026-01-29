"""
HR Policy Embedding Generator using Azure OpenAI
Week 2, Task 4: Generate embeddings using Azure OpenAI

This module creates vector embeddings for document chunks using
Azure's text-embedding-3-small model via LangChain.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import AzureOpenAIEmbeddings
from langchain_core.documents import Document
from typing import List, Dict, Any
import time
import numpy as np

# Import our previous modules
from document_loader import HRPolicyDocumentLoader
from document_chunker import HRPolicyChunker


class HRPolicyEmbeddingGenerator:
    """
    Generates embeddings for HR policy chunks using Azure OpenAI.
    
    Uses Azure's text-embedding-3-small model (1536 dimensions) for
    converting text chunks into semantic vector representations.
    """
    
    def __init__(self):
        """
        Initialize the embedding generator with Azure OpenAI credentials.
        """
        # Load environment variables
        load_dotenv()
        
        # Get Azure OpenAI configuration
        self.endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        self.api_key = os.getenv("AZURE_OPENAI_API_KEY")
        self.api_version = os.getenv("AZURE_OPENAI_API_VERSION")
        self.deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        
        # Validate configuration
        if not all([self.endpoint, self.api_key, self.api_version, self.deployment]):
            raise ValueError("Missing Azure OpenAI configuration in .env file")
        
        print(f"🔧 Initializing Azure OpenAI Embeddings")
        print(f"   Endpoint: {self.endpoint}")
        print(f"   Deployment: {self.deployment}")
        print(f"   API Version: {self.api_version}")
        
        # Initialize LangChain's Azure OpenAI Embeddings
        # Set disallowed_special=() to avoid tiktoken issues
        self.embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=self.endpoint,
            api_key=self.api_key,
            api_version=self.api_version,
            azure_deployment=self.deployment,
            chunk_size=16,  # Process 16 chunks at a time (API batch limit)
            show_progress_bar=True,  # Show progress during embedding
            request_timeout=60.0  # Increase timeout for better stability
        )
        
        print(f"✅ Embedding model initialized successfully")
    
    def generate_embeddings(self, chunks: List[Document]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for all chunks and store in structured format.
        
        Args:
            chunks: List of LangChain Document objects (chunks)
            
        Returns:
            List of dictionaries containing chunk metadata, text, and embeddings
        """
        print(f"\n{'=' * 80}")
        print(f"🧮 GENERATING EMBEDDINGS FOR {len(chunks)} CHUNKS")
        print(f"{'=' * 80}")
        
        embedded_chunks = []
        start_time = time.time()
        
        # Extract texts from chunks
        print(f"\n📝 Extracting text from chunks...")
        texts = [chunk.page_content for chunk in chunks]
        
        # Generate embeddings in batches using LangChain
        print(f"🚀 Generating embeddings (batching 16 at a time)...")
        print(f"   Model: {self.deployment}")
        print(f"   Expected Dimension: 1536 (text-embedding-3-small)")
        
        try:
            # LangChain automatically batches requests
            embeddings_list = self.embeddings.embed_documents(texts)
            
            elapsed_time = time.time() - start_time
            
            print(f"✅ Generated {len(embeddings_list)} embeddings in {elapsed_time:.2f} seconds")
            print(f"   Average: {elapsed_time/len(embeddings_list):.3f} seconds per chunk")
            
            # Combine chunks with their embeddings
            print(f"\n📦 Packaging chunks with embeddings and metadata...")
            
            for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings_list)):
                embedded_chunk = {
                    'id': idx,
                    'text': chunk.page_content,
                    'embedding': embedding,
                    'metadata': {
                        'source_document': chunk.metadata.get('source_document', 'unknown'),
                        'policy_id': chunk.metadata.get('policy_id', 'UNKNOWN'),
                        'topic': chunk.metadata.get('topic', 'unknown'),
                        'chunk_index': chunk.metadata.get('chunk_index', 0),
                        'total_chunks': chunk.metadata.get('total_chunks', 0),
                        'chunk_size': chunk.metadata.get('chunk_size', 0),
                        'original_doc_size': chunk.metadata.get('original_doc_size', 0),
                        'file_size': chunk.metadata.get('file_size', 0)
                    }
                }
                embedded_chunks.append(embedded_chunk)
                
                # Progress indicator
                if (idx + 1) % 10 == 0:
                    print(f"   Processed {idx + 1}/{len(chunks)} chunks...")
            
            print(f"✅ All chunks packaged successfully")
            
        except Exception as e:
            print(f"❌ Error generating embeddings: {str(e)}")
            raise
        
        return embedded_chunks
    
    def analyze_embeddings(self, embedded_chunks: List[Dict[str, Any]]):
        """
        Analyze and display statistics about the embeddings.
        
        Args:
            embedded_chunks: List of chunks with embeddings
        """
        print(f"\n{'=' * 80}")
        print(f"📊 EMBEDDING ANALYSIS")
        print(f"{'=' * 80}")
        
        # Basic statistics
        total_chunks = len(embedded_chunks)
        embedding_dims = len(embedded_chunks[0]['embedding']) if embedded_chunks else 0
        
        print(f"\nBasic Statistics:")
        print(f"  Total Embedded Chunks: {total_chunks}")
        print(f"  Embedding Dimensions: {embedding_dims}")
        print(f"  Total Vectors: {total_chunks:,}")
        print(f"  Total Vector Elements: {total_chunks * embedding_dims:,}")
        
        # Memory calculation
        # Each float64 = 8 bytes
        memory_bytes = total_chunks * embedding_dims * 8
        memory_mb = memory_bytes / (1024 * 1024)
        
        print(f"\nMemory Usage:")
        print(f"  Raw Embeddings: {memory_mb:.2f} MB")
        print(f"  Per Chunk: {memory_bytes / total_chunks / 1024:.2f} KB")
        
        # Embedding statistics
        print(f"\nEmbedding Vector Statistics:")
        
        # Sample first embedding for analysis
        sample_embedding = np.array(embedded_chunks[0]['embedding'])
        
        print(f"  Sample Vector (first chunk):")
        print(f"    Mean: {np.mean(sample_embedding):.6f}")
        print(f"    Std Dev: {np.std(sample_embedding):.6f}")
        print(f"    Min: {np.min(sample_embedding):.6f}")
        print(f"    Max: {np.max(sample_embedding):.6f}")
        print(f"    L2 Norm: {np.linalg.norm(sample_embedding):.6f}")
        
        # Distribution by document
        print(f"\nEmbeddings per Document:")
        doc_counts = {}
        for chunk in embedded_chunks:
            source = chunk['metadata']['source_document']
            doc_counts[source] = doc_counts.get(source, 0) + 1
        
        for doc, count in sorted(doc_counts.items()):
            print(f"  {doc}: {count} embeddings")
        
        print(f"{'=' * 80}")
    
    def display_sample_embeddings(self, embedded_chunks: List[Dict[str, Any]], num_samples: int = 2):
        """
        Display sample embeddings for inspection.
        
        Args:
            embedded_chunks: List of chunks with embeddings
            num_samples: Number of samples to display
        """
        print(f"\n{'=' * 80}")
        print(f"🔍 SAMPLE EMBEDDINGS (First {num_samples})")
        print(f"{'=' * 80}")
        
        for i, chunk in enumerate(embedded_chunks[:num_samples], 1):
            metadata = chunk['metadata']
            text = chunk['text']
            embedding = chunk['embedding']
            
            print(f"\n--- Embedded Chunk {i} ---")
            print(f"ID: {chunk['id']}")
            print(f"Source: {metadata['source_document']}")
            print(f"Policy ID: {metadata['policy_id']}")
            print(f"Chunk {metadata['chunk_index'] + 1}/{metadata['total_chunks']}")
            print(f"Text Length: {len(text)} characters")
            
            print(f"\nText Preview (first 200 chars):")
            print(f"  {text[:200]}...")
            
            print(f"\nEmbedding Vector:")
            print(f"  Dimensions: {len(embedding)}")
            print(f"  First 10 values: {embedding[:10]}")
            print(f"  L2 Norm: {np.linalg.norm(embedding):.6f}")
            print("-" * 80)
        
        print(f"\n{'=' * 80}")
    
    def save_embeddings(self, embedded_chunks: List[Dict[str, Any]], output_file: str = "embeddings_storage.npy"):
        """
        Save embeddings to disk (optional - for Week 2 we use in-memory).
        
        Args:
            embedded_chunks: List of chunks with embeddings
            output_file: Output filename
        """
        print(f"\n💾 Saving embeddings to disk...")
        
        # Create output directory
        output_dir = Path("data/embeddings")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / output_file
        
        # Save using numpy (efficient for vectors)
        embeddings_array = np.array([chunk['embedding'] for chunk in embedded_chunks])
        np.save(output_path, embeddings_array)
        
        print(f"✅ Embeddings saved to: {output_path}")
        print(f"   Shape: {embeddings_array.shape}")
        print(f"   Size: {output_path.stat().st_size / 1024:.2f} KB")


def main():
    """
    Main function to demonstrate embedding generation.
    """
    print("🚀 HR Policy Embedding Generator - Azure OpenAI Implementation")
    print("=" * 80)
    print()
    
    try:
        # Step 1: Load documents
        print("STEP 1: Loading Documents")
        print("-" * 80)
        loader = HRPolicyDocumentLoader()
        documents = loader.load_documents()
        print(f"✅ Loaded {len(documents)} documents\n")
        
        # Step 2: Chunk documents
        print("=" * 80)
        print("STEP 2: Chunking Documents")
        print("-" * 80)
        chunker = HRPolicyChunker(chunk_size=1000, chunk_overlap=150)
        chunks = chunker.chunk_documents(documents)
        print(f"✅ Created {len(chunks)} chunks\n")
        
        # Step 3: Initialize embedding generator
        print("=" * 80)
        print("STEP 3: Initializing Embedding Generator")
        print("-" * 80)
        embedding_gen = HRPolicyEmbeddingGenerator()
        print()
        
        # Step 4: Generate embeddings
        print("=" * 80)
        print("STEP 4: Generating Embeddings")
        print("-" * 80)
        embedded_chunks = embedding_gen.generate_embeddings(chunks)
        
        # Step 5: Analyze embeddings
        embedding_gen.analyze_embeddings(embedded_chunks)
        
        # Step 6: Display samples
        embedding_gen.display_sample_embeddings(embedded_chunks, num_samples=2)
        
        # Step 7: Save embeddings (optional)
        embedding_gen.save_embeddings(embedded_chunks)
        
        print("\n" + "=" * 80)
        print("✅ EMBEDDING GENERATION COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"📊 Summary:")
        print(f"   - Documents Loaded: {len(documents)}")
        print(f"   - Chunks Created: {len(chunks)}")
        print(f"   - Embeddings Generated: {len(embedded_chunks)}")
        print(f"   - Vector Dimensions: 1536")
        print(f"   - Ready for similarity search! 🎯")
        print("=" * 80)
        
        return embedded_chunks
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return []


if __name__ == "__main__":
    # Run the main function
    embedded_data = main()
