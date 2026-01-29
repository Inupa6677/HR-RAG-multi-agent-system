"""
Citation System - Week 4, Goal 3
=================================

This module implements explicit citation extraction and formatting
to ensure answers are properly attributed to source documents.

Features:
- Extract citations from source documents
- Format inline citations [1], [2], etc.
- Generate footnotes with source details
- Validate citation accuracy
"""

from typing import List, Dict, Any, Tuple
from langchain_core.documents import Document
import re


class CitationExtractor:
    """
    Extracts and formats citations from source documents.
    
    Ensures all claims in answers are traceable to source documents.
    """
    
    def __init__(self):
        """Initialize the citation extractor."""
        pass
    
    def extract_citations(self, sources: List[Document]) -> List[Dict[str, Any]]:
        """
        Extract citation information from source documents.
        
        Args:
            sources: List of source documents from retrieval
            
        Returns:
            List of citation dictionaries with:
            - citation_id: [1], [2], etc.
            - policy_id: HR-LEAVE-001, etc.
            - filename: leave_policy.md
            - section: Section number if available
            - relevance_score: Similarity score
            - excerpt: Text preview
        """
        citations = []
        
        for idx, doc in enumerate(sources, 1):
            metadata = doc.metadata
            
            # Extract citation details
            citation = {
                'citation_id': idx,
                'policy_id': metadata.get('policy_id', 'Unknown'),
                'filename': metadata.get('filename', 'Unknown'),
                'section': self._extract_section(doc.page_content),
                'chunk_index': metadata.get('chunk_index', 0),
                'relevance_score': metadata.get('score', 0),
                'excerpt': self._create_excerpt(doc.page_content)
            }
            
            citations.append(citation)
        
        return citations
    
    def _extract_section(self, content: str) -> str:
        """
        Extract section number/title from content.
        
        Args:
            content: Document content
            
        Returns:
            Section identifier (e.g., "Section 3.2" or "3.1 Annual Leave")
        """
        # Look for markdown headers or section patterns
        patterns = [
            r'^##\s+([\d\.]+\s+.+?)$',  # ## 3.2 Sick Leave
            r'^###\s+([\d\.]+\s+.+?)$',  # ### 3.2.1 Entitlement
            r'^\*\*Section\s+([\d\.]+)',  # **Section 3.2**
            r'^Section\s+([\d\.]+)',     # Section 3.2
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.MULTILINE)
            if match:
                return match.group(1).strip()
        
        # Default: extract first header-like line
        lines = content.split('\n')
        for line in lines[:5]:  # Check first 5 lines
            if line.startswith('#') or line.startswith('**'):
                return line.strip('#* ')[:50]
        
        return "Content"
    
    def _create_excerpt(self, content: str, max_length: int = 150) -> str:
        """
        Create a short excerpt from content.
        
        Args:
            content: Full content
            max_length: Maximum excerpt length
            
        Returns:
            Truncated excerpt
        """
        # Remove markdown formatting
        clean_content = re.sub(r'[#*`\-]', '', content)
        clean_content = ' '.join(clean_content.split())  # Normalize whitespace
        
        if len(clean_content) <= max_length:
            return clean_content
        
        # Truncate at word boundary
        excerpt = clean_content[:max_length].rsplit(' ', 1)[0]
        return excerpt + '...'
    
    def format_inline_citations(self, answer: str, num_sources: int) -> str:
        """
        Add inline citation markers to answer if not already present.
        
        Note: Ideally, the LLM should add [1], [2] markers itself.
        This is a fallback to add citation at the end.
        
        Args:
            answer: Generated answer text
            num_sources: Number of source documents
            
        Returns:
            Answer with citation markers
        """
        # Check if answer already has citations like [1], [2]
        if re.search(r'\[\d+\]', answer):
            return answer  # Already has citations
        
        # Add generic citation at end
        if num_sources == 1:
            return f"{answer} [1]"
        elif num_sources > 1:
            citation_str = ', '.join([f"[{i}]" for i in range(1, num_sources + 1)])
            return f"{answer} ({citation_str})"
        
        return answer
    
    def format_citations_section(self, citations: List[Dict[str, Any]]) -> str:
        """
        Format citations as a footnotes section.
        
        Args:
            citations: List of citation dictionaries
            
        Returns:
            Formatted citations text
        """
        if not citations:
            return ""
        
        lines = [
            "\n" + "=" * 80,
            "📚 SOURCES & CITATIONS",
            "=" * 80,
            ""
        ]
        
        for cite in citations:
            citation_id = cite['citation_id']
            policy_id = cite['policy_id']
            filename = cite['filename']
            section = cite['section']
            score = cite['relevance_score']
            excerpt = cite['excerpt']
            
            # Format relevance score as percentage
            score_pct = (1 - score) * 100 if score < 1 else score * 100
            
            lines.extend([
                f"[{citation_id}] {policy_id} - {filename}",
                f"    Section: {section}",
                f"    Relevance: {score_pct:.1f}%",
                f"    Excerpt: {excerpt}",
                ""
            ])
        
        return '\n'.join(lines)
    
    def validate_citations(
        self,
        answer: str,
        citations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Validate that answer citations match available sources.
        
        Args:
            answer: Generated answer with citation markers
            citations: Available citations
            
        Returns:
            Validation report with:
            - valid: Boolean
            - used_citations: List of citation IDs used
            - unused_citations: Citations not referenced
            - invalid_citations: Referenced citations that don't exist
        """
        # Extract citation markers from answer [1], [2], etc.
        cited_ids = set()
        for match in re.finditer(r'\[(\d+)\]', answer):
            cited_ids.add(int(match.group(1)))
        
        available_ids = {c['citation_id'] for c in citations}
        
        # Check validity
        used = cited_ids & available_ids
        unused = available_ids - cited_ids
        invalid = cited_ids - available_ids
        
        return {
            'valid': len(invalid) == 0,
            'used_citations': sorted(list(used)),
            'unused_citations': sorted(list(unused)),
            'invalid_citations': sorted(list(invalid)),
            'citation_coverage': len(used) / len(available_ids) if available_ids else 0
        }


class CitationFormatter:
    """
    Formats citations in different styles (APA, footnotes, inline, etc.)
    """
    
    @staticmethod
    def format_apa_style(citation: Dict[str, Any]) -> str:
        """
        Format citation in APA-like style.
        
        Args:
            citation: Citation dictionary
            
        Returns:
            APA-formatted citation
        """
        policy_id = citation['policy_id']
        filename = citation['filename']
        section = citation['section']
        
        # TechCorp HR Policy format
        return f"TechCorp. ({policy_id}). {filename}. Section: {section}."
    
    @staticmethod
    def format_footnote(citation: Dict[str, Any]) -> str:
        """
        Format citation as footnote.
        
        Args:
            citation: Citation dictionary
            
        Returns:
            Footnote-formatted citation
        """
        return f"{citation['policy_id']}, {citation['section']}"
    
    @staticmethod
    def format_inline(citation: Dict[str, Any]) -> str:
        """
        Format citation for inline use.
        
        Args:
            citation: Citation dictionary
            
        Returns:
            Inline citation format
        """
        return f"({citation['policy_id']}, {citation['section']})"


# Convenience function
def add_citations_to_response(
    answer: str,
    sources: List[Document]
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """
    Add citations to a RAG answer.
    
    Args:
        answer: Generated answer text
        sources: Source documents from retrieval
        
    Returns:
        Tuple of:
        - answer_with_citations: Answer with inline markers
        - citations: List of citation dictionaries
        - validation: Citation validation report
    """
    extractor = CitationExtractor()
    
    # Extract citations
    citations = extractor.extract_citations(sources)
    
    # Add inline citations if needed
    answer_with_citations = extractor.format_inline_citations(answer, len(sources))
    
    # Validate
    validation = extractor.validate_citations(answer_with_citations, citations)
    
    return answer_with_citations, citations, validation


if __name__ == "__main__":
    # Demo the citation system
    print("🎯 Citation System Demo")
    print("=" * 80)
    
    # Mock source document
    from langchain_core.documents import Document
    
    mock_sources = [
        Document(
            page_content="""## 3.2 Sick Leave

- **Entitlement:** 12 days of sick leave per calendar year.
- **Carry Forward:** Unused sick leave cannot be carried forward.
- **Encashment:** Sick leave cannot be encashed.""",
            metadata={
                'policy_id': 'HR-LEAVE-001',
                'filename': 'leave_policy.md',
                'chunk_index': 1,
                'score': 0.35
            }
        ),
        Document(
            page_content="""### 4.3 Medical Leave

1. Inform supervisor immediately if unable to report to work.
2. Submit medical certificate within 48 hours for absences > 2 days.
3. For extended medical leave (> 15 days), HR approval required.""",
            metadata={
                'policy_id': 'HR-LEAVE-001',
                'filename': 'leave_policy.md',
                'chunk_index': 5,
                'score': 0.42
            }
        )
    ]
    
    mock_answer = "You are entitled to 12 days of sick leave per calendar year [1]. If you need to take sick leave, inform your supervisor immediately [2]."
    
    # Extract citations
    extractor = CitationExtractor()
    citations = extractor.extract_citations(mock_sources)
    
    print("\n📋 Extracted Citations:")
    print("-" * 80)
    for cite in citations:
        print(f"[{cite['citation_id']}] {cite['policy_id']} - {cite['section']}")
        print(f"    {cite['excerpt']}")
        print()
    
    # Format citations section
    print(extractor.format_citations_section(citations))
    
    # Validate citations
    validation = extractor.validate_citations(mock_answer, citations)
    print("\n✅ Citation Validation:")
    print("-" * 80)
    print(f"Valid: {validation['valid']}")
    print(f"Used: {validation['used_citations']}")
    print(f"Unused: {validation['unused_citations']}")
    print(f"Coverage: {validation['citation_coverage']:.0%}")
