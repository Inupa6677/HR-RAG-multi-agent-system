"""
HR Policy Document Chunker using LangChain
Week 2, Task 3: Implement chunking function

This module chunks loaded documents into smaller, manageable pieces
for embedding and retrieval in the RAG system.
"""

from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List
import sys

# Import our document loader
from document_loader import HRPolicyDocumentLoader


class HRPolicyChunker:
    """
    Chunks HR policy documents using LangChain's RecursiveCharacterTextSplitter.
    
    This class provides intelligent chunking that respects document structure
    while maintaining semantic coherence across chunks.
    """
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        separators: List[str] = None
    ):
        """
        Initialize the document chunker.
        
        Args:
            chunk_size: Maximum size of each chunk (in characters)
            chunk_overlap: Number of characters to overlap between chunks
            separators: List of separators to use for splitting (in priority order)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Default separators optimized for HR policy documents
        # Priority: Paragraph → Line → Sentence → Word → Character
        if separators is None:
            self.separators = [
                "\n\n",    # Paragraph breaks (highest priority)
                "\n",      # Line breaks
                ". ",      # Sentence ends
                "! ",      # Exclamation ends
                "? ",      # Question ends
                "; ",      # Semicolon (lists, clauses)
                ": ",      # Colon (definitions)
                " ",       # Word boundaries
                ""         # Character-level (last resort)
            ]
        else:
            self.separators = separators
        
        # Initialize LangChain's RecursiveCharacterTextSplitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,  # Use character count
            separators=self.separators,
            keep_separator=True   # Keep separators in chunks for context
        )
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk a list of documents into smaller pieces.
        
        Args:
            documents: List of LangChain Document objects to chunk
            
        Returns:
            List of chunked Document objects with enhanced metadata
        """
        print(f"📄 Chunking {len(documents)} documents...")
        print(f"   Chunk Size: {self.chunk_size} characters")
        print(f"   Chunk Overlap: {self.chunk_overlap} characters")
        print("=" * 80)
        
        all_chunks = []
        
        for doc_index, document in enumerate(documents, 1):
            # Get document metadata
            source = document.metadata.get('filename', 'unknown')
            policy_id = document.metadata.get('policy_id', 'UNKNOWN')
            
            print(f"\n{doc_index}. Processing: {source}")
            print(f"   Original Size: {len(document.page_content):,} characters")
            
            # Split document into chunks using LangChain
            chunks = self.text_splitter.split_documents([document])
            
            # Enhance metadata for each chunk
            for chunk_index, chunk in enumerate(chunks):
                # Add chunk-specific metadata
                chunk.metadata.update({
                    'chunk_index': chunk_index,
                    'total_chunks': len(chunks),
                    'chunk_size': len(chunk.page_content),
                    'source_document': source,
                    'original_doc_size': len(document.page_content)
                })
                
                all_chunks.append(chunk)
            
            print(f"   Created Chunks: {len(chunks)}")
            print(f"   Avg Chunk Size: {sum(len(c.page_content) for c in chunks) // len(chunks)} characters")
        
        print("\n" + "=" * 80)
        print(f"✅ Total chunks created: {len(all_chunks)}")
        print("=" * 80)
        
        return all_chunks
    
    def analyze_chunks(self, chunks: List[Document]):
        """
        Analyze and display statistics about the chunks.
        
        Args:
            chunks: List of chunked documents
        """
        print("\n" + "=" * 80)
        print("📊 CHUNK ANALYSIS")
        print("=" * 80)
        
        # Overall statistics
        total_chunks = len(chunks)
        chunk_sizes = [len(chunk.page_content) for chunk in chunks]
        
        print(f"\nOverall Statistics:")
        print(f"  Total Chunks: {total_chunks}")
        print(f"  Total Characters: {sum(chunk_sizes):,}")
        print(f"  Average Chunk Size: {sum(chunk_sizes) / len(chunk_sizes):.0f} characters")
        print(f"  Min Chunk Size: {min(chunk_sizes)} characters")
        print(f"  Max Chunk Size: {max(chunk_sizes)} characters")
        
        # Size distribution
        small = sum(1 for size in chunk_sizes if size < 500)
        medium = sum(1 for size in chunk_sizes if 500 <= size < 1000)
        large = sum(1 for size in chunk_sizes if size >= 1000)
        
        print(f"\nSize Distribution:")
        print(f"  Small (<500 chars): {small} chunks ({small/total_chunks*100:.1f}%)")
        print(f"  Medium (500-999): {medium} chunks ({medium/total_chunks*100:.1f}%)")
        print(f"  Large (1000+): {large} chunks ({large/total_chunks*100:.1f}%)")
        
        # By document
        print(f"\nChunks per Document:")
        doc_chunks = {}
        for chunk in chunks:
            source = chunk.metadata.get('source_document', 'unknown')
            doc_chunks[source] = doc_chunks.get(source, 0) + 1
        
        for doc, count in sorted(doc_chunks.items()):
            print(f"  {doc}: {count} chunks")
        
        print("=" * 80)
    
    def display_sample_chunks(self, chunks: List[Document], num_samples: int = 3):
        """
        Display sample chunks for inspection.
        
        Args:
            chunks: List of chunks
            num_samples: Number of samples to display
        """
        print("\n" + "=" * 80)
        print(f"📝 SAMPLE CHUNKS (First {num_samples})")
        print("=" * 80)
        
        for i, chunk in enumerate(chunks[:num_samples], 1):
            metadata = chunk.metadata
            content = chunk.page_content
            
            print(f"\n--- Chunk {i} ---")
            print(f"Source: {metadata.get('source_document', 'N/A')}")
            print(f"Policy ID: {metadata.get('policy_id', 'N/A')}")
            print(f"Chunk {metadata.get('chunk_index', 0) + 1}/{metadata.get('total_chunks', 0)}")
            print(f"Size: {len(content)} characters")
            print(f"\nContent Preview (first 300 chars):")
            print("-" * 80)
            print(content[:300] + "..." if len(content) > 300 else content)
            print("-" * 80)
        
        print("\n" + "=" * 80)


def main():
    """
    Main function to demonstrate document chunking.
    """
    print("🚀 HR Policy Document Chunker - LangChain Implementation")
    print("=" * 80)
    print()
    
    try:
        # Step 1: Load documents
        print("STEP 1: Loading Documents")
        print("-" * 80)
        loader = HRPolicyDocumentLoader()
        documents = loader.load_documents()
        print(f"✅ Loaded {len(documents)} documents")
        
        # Step 2: Initialize chunker
        print("\n" + "=" * 80)
        print("STEP 2: Initializing Chunker")
        print("-" * 80)
        chunker = HRPolicyChunker(
            chunk_size=1000,      # Optimal for HR policies
            chunk_overlap=150     # 15% overlap for context preservation
        )
        print("✅ Chunker configured:")
        print(f"   - Chunk Size: {chunker.chunk_size} characters")
        print(f"   - Overlap: {chunker.chunk_overlap} characters")
        print(f"   - Separators: {len(chunker.separators)} levels")
        
        # Step 3: Chunk documents
        print("\n" + "=" * 80)
        print("STEP 3: Chunking Documents")
        print("-" * 80)
        chunks = chunker.chunk_documents(documents)
        
        # Step 4: Analyze results
        chunker.analyze_chunks(chunks)
        
        # Step 5: Display samples
        chunker.display_sample_chunks(chunks, num_samples=3)
        
        print("\n✅ Document chunking completed successfully!")
        print(f"📦 Total: {len(chunks)} chunks ready for embedding")
        
        return chunks
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return []


if __name__ == "__main__":
    # Run the main function
    chunked_documents = main()
