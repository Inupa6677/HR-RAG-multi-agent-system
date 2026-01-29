"""
HR Policy Document Loader using LangChain
Week 2, Task 2: Implement document loader (read files from directory)

This module loads HR policy documents from the data/hr_policies directory
using LangChain's DirectoryLoader and TextLoader.
"""

from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from typing import List
from langchain_core.documents import Document


class HRPolicyDocumentLoader:
    """
    Loads HR policy documents from a directory using LangChain.
    
    This class provides a clean interface for loading markdown policy documents
    and extracting metadata from filenames and content.
    """
    
    def __init__(self, policies_directory: str = "data/hr_policies"):
        """
        Initialize the document loader.
        
        Args:
            policies_directory: Path to directory containing policy markdown files
        """
        self.policies_directory = Path(policies_directory)
        
        # Validate directory exists
        if not self.policies_directory.exists():
            raise ValueError(f"Directory not found: {self.policies_directory}")
    
    def load_documents(self) -> List[Document]:
        """
        Load all markdown documents from the policies directory.
        
        Returns:
            List of LangChain Document objects with content and metadata
        """
        print(f"📂 Loading documents from: {self.policies_directory}")
        print("=" * 80)
        
        # LangChain's DirectoryLoader - automatically loads all files matching pattern
        loader = DirectoryLoader(
            str(self.policies_directory),
            glob="*.md",  # Only load markdown files
            loader_cls=TextLoader,  # Use TextLoader for each file
            loader_kwargs={'encoding': 'utf-8'},  # Handle UTF-8 encoding
            show_progress=True,  # Show loading progress
            use_multithreading=True  # Load files in parallel for performance
        )
        
        # Load all documents
        documents = loader.load()
        
        print(f"\n✅ Successfully loaded {len(documents)} documents")
        print("=" * 80)
        
        # Enhance metadata for each document
        enhanced_documents = []
        for doc in documents:
            enhanced_doc = self._enhance_metadata(doc)
            enhanced_documents.append(enhanced_doc)
        
        return enhanced_documents
    
    def _enhance_metadata(self, document: Document) -> Document:
        """
        Enhance document metadata by extracting additional information.
        
        Args:
            document: LangChain Document object
            
        Returns:
            Document with enhanced metadata
        """
        # Get filename from source path
        source_path = Path(document.metadata.get('source', ''))
        filename = source_path.name
        
        # Extract topic from filename (e.g., "leave_policy.md" -> "leave")
        topic = filename.replace('_policy.md', '').replace('.md', '')
        
        # Try to extract Policy ID from content (first 500 chars)
        content_preview = document.page_content[:500]
        policy_id = self._extract_policy_id(content_preview)
        
        # Add enhanced metadata
        document.metadata.update({
            'filename': filename,
            'topic': topic,
            'policy_id': policy_id,
            'file_size': len(document.page_content),
            'source_type': 'hr_policy'
        })
        
        return document
    
    def _extract_policy_id(self, content: str) -> str:
        """
        Extract Policy ID from document content.
        
        Args:
            content: Document content to search
            
        Returns:
            Policy ID if found, otherwise 'UNKNOWN'
        """
        import re
        
        # Look for pattern like "**Policy ID:** HR-LEAVE-001"
        pattern = r'\*\*Policy ID:\*\*\s+([A-Z]+-[A-Z]+-\d+)'
        match = re.search(pattern, content)
        
        if match:
            return match.group(1)
        return 'UNKNOWN'
    
    def print_summary(self, documents: List[Document]):
        """
        Print a summary of loaded documents.
        
        Args:
            documents: List of loaded documents
        """
        print("\n" + "=" * 80)
        print("📊 DOCUMENT SUMMARY")
        print("=" * 80)
        
        for i, doc in enumerate(documents, 1):
            metadata = doc.metadata
            content_length = len(doc.page_content)
            
            print(f"\n{i}. {metadata.get('filename', 'Unknown')}")
            print(f"   Policy ID: {metadata.get('policy_id', 'N/A')}")
            print(f"   Topic: {metadata.get('topic', 'N/A')}")
            print(f"   Content Length: {content_length:,} characters")
            print(f"   Source: {metadata.get('source', 'N/A')}")
        
        print("\n" + "=" * 80)
        print(f"Total Documents: {len(documents)}")
        print(f"Total Characters: {sum(len(doc.page_content) for doc in documents):,}")
        print("=" * 80)


def main():
    """
    Main function to demonstrate document loading.
    """
    print("🚀 HR Policy Document Loader - LangChain Implementation")
    print("=" * 80)
    print()
    
    try:
        # Initialize loader
        loader = HRPolicyDocumentLoader()
        
        # Load all documents
        documents = loader.load_documents()
        
        # Print summary
        loader.print_summary(documents)
        
        # Show sample content from first document
        print("\n" + "=" * 80)
        print("📄 SAMPLE CONTENT (First 500 characters of first document)")
        print("=" * 80)
        if documents:
            print(documents[0].page_content[:500] + "...")
        
        print("\n✅ Document loading completed successfully!")
        
        return documents
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return []


if __name__ == "__main__":
    # Run the main function
    loaded_documents = main()
