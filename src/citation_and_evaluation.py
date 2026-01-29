"""
Citation Extraction and Evaluation System
Week 3, Tasks 4-6: Metadata filtering, Citations, and Evaluation

This module implements citation formatting and evaluation metrics
for the FAISS-based RAG system.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from faiss_vector_store import FAISSVectorStore


@dataclass
class Citation:
    """Structured citation information"""
    policy_id: str
    source_document: str
    topic: str
    chunk_index: int
    total_chunks: int
    snippet: str
    score: float
    
    def format(self, style: str = "apa") -> str:
        """
        Format citation in different styles.
        
        Args:
            style: Citation style ('apa', 'simple', 'markdown')
        """
        if style == "apa":
            return (
                f"{self.policy_id}. {self.source_document}. "
                f"Section {self.chunk_index + 1}/{self.total_chunks}. "
                f"Retrieved with {self.score:.1%} confidence."
            )
        elif style == "markdown":
            return (
                f"**[{self.policy_id}]** - *{self.source_document}* "
                f"(Section {self.chunk_index + 1}, {self.score:.1%} match)"
            )
        else:  # simple
            return f"[{self.policy_id}] {self.source_document}"


class CitationExtractor:
    """
    Extracts and formats citations from search results.
    """
    
    def __init__(self, vector_store: FAISSVectorStore):
        """
        Initialize citation extractor.
        
        Args:
            vector_store: FAISS vector store instance
        """
        self.vector_store = vector_store
    
    def search_with_citations(
        self,
        query: str,
        top_k: int = 5,
        filters: Dict[str, Any] = None,
        snippet_length: int = 200
    ) -> Tuple[List[Citation], List[Dict[str, Any]]]:
        """
        Search and return results with formatted citations.
        
        Args:
            query: Search query
            top_k: Number of results
            filters: Metadata filters
            snippet_length: Length of text snippet for citation
            
        Returns:
            Tuple of (citations, raw_results)
        """
        # Perform search
        results = self.vector_store.search(query, top_k, filters)
        
        # Extract citations
        citations = []
        for result in results:
            metadata = result['metadata']
            text = result['text']
            
            # Create snippet (first N chars or sentence)
            snippet = text[:snippet_length]
            if len(text) > snippet_length:
                snippet += "..."
            
            citation = Citation(
                policy_id=metadata.get('policy_id', 'UNKNOWN'),
                source_document=metadata.get('source_document', 'unknown'),
                topic=metadata.get('topic', 'unknown'),
                chunk_index=metadata.get('chunk_index', 0),
                total_chunks=metadata.get('total_chunks', 0),
                snippet=snippet,
                score=result['score']
            )
            citations.append(citation)
        
        return citations, results
    
    def display_citations(self, citations: List[Citation], style: str = "markdown"):
        """
        Display citations in a readable format.
        
        Args:
            citations: List of Citation objects
            style: Citation formatting style
        """
        print(f"\n{'=' * 80}")
        print(f"📚 CITATIONS ({len(citations)} sources)")
        print(f"{'=' * 80}")
        
        for i, citation in enumerate(citations, 1):
            print(f"\n{i}. {citation.format(style)}")
            print(f"   Snippet: \"{citation.snippet}\"")
            print(f"   Topic: {citation.topic}")


class EvaluationDataset:
    """
    Manages test questions for RAG evaluation.
    """
    
    def __init__(self, dataset_path: str = "data/evaluation/test_questions.json"):
        """
        Initialize evaluation dataset.
        
        Args:
            dataset_path: Path to save/load test questions
        """
        self.dataset_path = Path(dataset_path)
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        self.questions: List[Dict[str, Any]] = []
    
    def create_test_questions(self) -> List[Dict[str, Any]]:
        """
        Create 10 test questions covering different scenarios.
        
        Returns:
            List of test question dicts
        """
        test_questions = [
            {
                "id": 1,
                "query": "How many days of annual leave do I get?",
                "expected_policy": "HR-LEAVE-001",
                "expected_topic": "leave",
                "difficulty": "easy",
                "category": "entitlement"
            },
            {
                "id": 2,
                "query": "Can I work from home full-time?",
                "expected_policy": "HR-WFH-003",
                "expected_topic": "wfh",
                "difficulty": "easy",
                "category": "eligibility"
            },
            {
                "id": 3,
                "query": "What medical expenses are covered in OPD claims?",
                "expected_policy": "HR-OPD-002",
                "expected_topic": "opd_claims",
                "difficulty": "medium",
                "category": "coverage"
            },
            {
                "id": 4,
                "query": "What happens if I'm late to work multiple times?",
                "expected_policy": "HR-ATT-004",
                "expected_topic": "attendance",
                "difficulty": "medium",
                "category": "violations"
            },
            {
                "id": 5,
                "query": "How long is the probation period?",
                "expected_policy": "HR-PROB-005",
                "expected_topic": "probation",
                "difficulty": "easy",
                "category": "duration"
            },
            {
                "id": 6,
                "query": "How do I submit my OPD claim online?",
                "expected_policy": "HR-OPD-002",
                "expected_topic": "opd_claims",
                "difficulty": "medium",
                "category": "procedure"
            },
            {
                "id": 7,
                "query": "Do I need manager approval for ad-hoc WFH?",
                "expected_policy": "HR-WFH-003",
                "expected_topic": "wfh",
                "difficulty": "medium",
                "category": "approval"
            },
            {
                "id": 8,
                "query": "Can I carry forward unused annual leave?",
                "expected_policy": "HR-LEAVE-001",
                "expected_topic": "leave",
                "difficulty": "hard",
                "category": "carryforward"
            },
            {
                "id": 9,
                "query": "What are the performance review criteria during probation?",
                "expected_policy": "HR-PROB-005",
                "expected_topic": "probation",
                "difficulty": "hard",
                "category": "evaluation"
            },
            {
                "id": 10,
                "query": "Is biometric attendance mandatory for flexi-hours employees?",
                "expected_policy": "HR-ATT-004",
                "expected_topic": "attendance",
                "difficulty": "hard",
                "category": "compliance"
            }
        ]
        
        self.questions = test_questions
        return test_questions
    
    def save(self):
        """Save test questions to JSON file."""
        with open(self.dataset_path, 'w') as f:
            json.dump(self.questions, f, indent=2)
        print(f"✅ Saved {len(self.questions)} test questions to {self.dataset_path}")
    
    def load(self):
        """Load test questions from JSON file."""
        with open(self.dataset_path, 'r') as f:
            self.questions = json.load(f)
        print(f"✅ Loaded {len(self.questions)} test questions from {self.dataset_path}")


class RAGEvaluator:
    """
    Evaluates RAG system quality using test questions.
    """
    
    def __init__(self, vector_store: FAISSVectorStore, citation_extractor: CitationExtractor):
        """
        Initialize evaluator.
        
        Args:
            vector_store: FAISS vector store
            citation_extractor: Citation extractor instance
        """
        self.vector_store = vector_store
        self.citation_extractor = citation_extractor
    
    def evaluate(
        self,
        test_questions: List[Dict[str, Any]],
        top_k: int = 3
    ) -> Dict[str, Any]:
        """
        Evaluate RAG system on test questions.
        
        Args:
            test_questions: List of test questions
            top_k: Number of results to retrieve per query
            
        Returns:
            Dict with evaluation metrics
        """
        print(f"\n{'=' * 80}")
        print(f"📊 EVALUATING RAG SYSTEM")
        print(f"{'=' * 80}")
        print(f"Test Questions: {len(test_questions)}")
        print(f"Top-K: {top_k}")
        print(f"{'=' * 80}\n")
        
        results = []
        
        for i, question in enumerate(test_questions, 1):
            query = question['query']
            expected_policy = question['expected_policy']
            expected_topic = question['expected_topic']
            
            print(f"\n{i}. Testing: \"{query}\"")
            print(f"   Expected: {expected_policy} ({expected_topic})")
            
            # Search
            citations, search_results = self.citation_extractor.search_with_citations(
                query, top_k, filters=None
            )
            
            # Check if expected policy is in top-k
            retrieved_policies = [r['metadata']['policy_id'] for r in search_results]
            policy_found = expected_policy in retrieved_policies
            
            # Check if expected policy is rank #1
            rank_1_correct = retrieved_policies[0] == expected_policy if retrieved_policies else False
            
            # Get position of expected policy
            try:
                policy_rank = retrieved_policies.index(expected_policy) + 1
            except ValueError:
                policy_rank = None
            
            results.append({
                'question_id': question['id'],
                'query': query,
                'expected_policy': expected_policy,
                'retrieved_policies': retrieved_policies,
                'policy_found_in_top_k': policy_found,
                'rank_1_correct': rank_1_correct,
                'policy_rank': policy_rank,
                'top_score': search_results[0]['score'] if search_results else 0,
                'difficulty': question['difficulty']
            })
            
            status = "✅" if policy_found else "❌"
            rank_info = f"Rank #{policy_rank}" if policy_rank else "Not found"
            print(f"   Result: {status} {rank_info} | Top score: {search_results[0]['score']:.4f}")
        
        # Calculate metrics
        metrics = self._calculate_metrics(results, top_k)
        return metrics
    
    def _calculate_metrics(self, results: List[Dict[str, Any]], k: int) -> Dict[str, Any]:
        """
        Calculate evaluation metrics.
        
        Args:
            results: List of evaluation results
            k: Top-K value
            
        Returns:
            Dict with calculated metrics
        """
        total = len(results)
        
        # Recall@K: Percentage of queries where correct doc is in top-k
        recall_at_k = sum(1 for r in results if r['policy_found_in_top_k']) / total
        
        # Precision@K: Average precision (1/rank for found items)
        precision_at_k = sum(
            1/r['policy_rank'] if r['policy_rank'] else 0
            for r in results
        ) / total
        
        # MRR (Mean Reciprocal Rank)
        mrr = sum(
            1/r['policy_rank'] if r['policy_rank'] else 0
            for r in results
        ) / total
        
        # Accuracy@1 (top result is correct)
        accuracy_at_1 = sum(1 for r in results if r['rank_1_correct']) / total
        
        # By difficulty
        by_difficulty = {}
        for difficulty in ['easy', 'medium', 'hard']:
            diff_results = [r for r in results if r['difficulty'] == difficulty]
            if diff_results:
                by_difficulty[difficulty] = {
                    'total': len(diff_results),
                    'recall_at_k': sum(1 for r in diff_results if r['policy_found_in_top_k']) / len(diff_results),
                    'accuracy_at_1': sum(1 for r in diff_results if r['rank_1_correct']) / len(diff_results)
                }
        
        metrics = {
            'total_questions': total,
            'top_k': k,
            f'recall_at_{k}': recall_at_k,
            f'precision_at_{k}': precision_at_k,
            'mrr': mrr,
            'accuracy_at_1': accuracy_at_1,
            'by_difficulty': by_difficulty,
            'detailed_results': results
        }
        
        return metrics
    
    def display_metrics(self, metrics: Dict[str, Any]):
        """
        Display evaluation metrics in a readable format.
        
        Args:
            metrics: Metrics dict from evaluate()
        """
        print(f"\n{'=' * 80}")
        print(f"📈 EVALUATION RESULTS")
        print(f"={'=' * 80}")
        
        print(f"\n🎯 Overall Performance:")
        print(f"   Total Questions: {metrics['total_questions']}")
        print(f"   Top-K: {metrics['top_k']}")
        print(f"   Recall@{metrics['top_k']}: {metrics[f'recall_at_{metrics['top_k']}']:.2%}")
        print(f"   Precision@{metrics['top_k']}: {metrics[f'precision_at_{metrics['top_k']}']:.2%}")
        print(f"   MRR (Mean Reciprocal Rank): {metrics['mrr']:.4f}")
        print(f"   Accuracy@1 (Top result correct): {metrics['accuracy_at_1']:.2%}")
        
        print(f"\n📊 Performance by Difficulty:")
        for difficulty, stats in metrics['by_difficulty'].items():
            print(f"\n   {difficulty.upper()}:")
            print(f"      Questions: {stats['total']}")
            print(f"      Recall@{metrics['top_k']}: {stats['recall_at_k']:.2%}")
            print(f"      Accuracy@1: {stats['accuracy_at_1']:.2%}")
        
        print(f"\n{'=' * 80}")


def main():
    """
    Main function demonstrating citation extraction and evaluation.
    """
    print("🚀 Citation Extraction & Evaluation - Week 3 Tasks 4-6")
    print("=" * 80)
    print()
    
    try:
        # Load FAISS vector store
        print("STEP 1: Loading FAISS Vector Store")
        print("-" * 80)
        vector_store = FAISSVectorStore(dimension=1536)
        vector_store.load("hr_policies")
        print()
        
        # Initialize citation extractor
        print("=" * 80)
        print("STEP 2: Testing Citation Extraction")
        print("-" * 80)
        citation_extractor = CitationExtractor(vector_store)
        
        # Test with citations
        citations, results = citation_extractor.search_with_citations(
            query="What is the probation period?",
            top_k=3,
            snippet_length=150
        )
        
        citation_extractor.display_citations(citations, style="markdown")
        
        # Test with metadata filtering
        print("\n" + "=" * 80)
        print("STEP 3: Testing Metadata Filtering")
        print("-" * 80)
        
        citations, results = citation_extractor.search_with_citations(
            query="What are the rules?",
            top_k=3,
            filters={'topic': 'leave'},  # Only leave policy
            snippet_length=150
        )
        
        print(f"\n🔍 Filtered Search (topic='leave'):")
        citation_extractor.display_citations(citations, style="apa")
        
        # Create evaluation dataset
        print("\n" + "=" * 80)
        print("STEP 4: Creating Evaluation Dataset")
        print("-" * 80)
        
        dataset = EvaluationDataset()
        test_questions = dataset.create_test_questions()
        dataset.save()
        
        print(f"\n📝 Created {len(test_questions)} test questions:")
        for q in test_questions:
            print(f"   {q['id']}. [{q['difficulty'].upper()}] {q['query']}")
        
        # Run evaluation
        print("\n" + "=" * 80)
        print("STEP 5: Running Evaluation")
        print("-" * 80)
        
        evaluator = RAGEvaluator(vector_store, citation_extractor)
        metrics = evaluator.evaluate(test_questions, top_k=3)
        
        # Display metrics
        evaluator.display_metrics(metrics)
        
        # Save metrics
        print("\n" + "=" * 80)
        print("STEP 6: Saving Evaluation Results")
        print("-" * 80)
        
        metrics_path = Path("data/evaluation/metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"✅ Saved evaluation metrics to {metrics_path}")
        
        print("\n" + "=" * 80)
        print("✅ WEEK 3 COMPLETE!")
        print("=" * 80)
        print(f"📊 What we achieved:")
        print(f"   ✅ FAISS vector store with metadata")
        print(f"   ✅ Metadata filtering")
        print(f"   ✅ Citation extraction")
        print(f"   ✅ 10 test questions created")
        print(f"   ✅ Evaluation metrics calculated")
        print(f"   ✅ Recall@3: {metrics['recall_at_3']:.2%}")
        print(f"   ✅ Accuracy@1: {metrics['accuracy_at_1']:.2%}")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
