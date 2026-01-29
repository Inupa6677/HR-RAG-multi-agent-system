"""
Answer Quality Evaluator
Week 4, Goal 6: Evaluate answer quality using LLM-as-judge

This module evaluates RAG answer quality across 5 dimensions:
1. Faithfulness: Is the answer grounded in the context (no hallucinations)?
2. Relevance: Does the answer address the question?
3. Citation Accuracy: Are citations correct and complete?
4. Completeness: Does the answer cover all aspects of the question?
5. Coherence: Is the answer well-structured and clear?

Uses GPT-4o as a judge to score answers on a 0-10 scale with reasoning.
This is an enterprise best practice for RAG evaluation.
"""

import os
import json
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()


@dataclass
class EvaluationResult:
    """Result of evaluating a single answer"""
    question: str
    answer: str
    context: str
    
    # Scores (0-10)
    faithfulness_score: float
    relevance_score: float
    citation_accuracy_score: float
    completeness_score: float
    coherence_score: float
    
    # Overall quality
    quality_score: float  # Average of all scores
    
    # Reasoning
    faithfulness_reasoning: str
    relevance_reasoning: str
    citation_reasoning: str
    completeness_reasoning: str
    coherence_reasoning: str
    
    # Pass/Fail thresholds
    passed: bool  # True if quality_score >= 7.0


class AnswerEvaluator:
    """
    Evaluates RAG answer quality using LLM-as-judge approach.
    
    This is a production-grade evaluation system that uses GPT-4o to:
    - Score answers on multiple dimensions
    - Provide reasoning for each score
    - Identify specific issues (hallucinations, missing info, etc.)
    - Enable A/B testing of different prompts/models
    """
    
    def __init__(self, temperature: float = 0.0):
        """
        Initialize the evaluator with Azure OpenAI.
        
        Args:
            temperature: LLM temperature for evaluation (0.0 = deterministic)
        """
        self.llm = AzureChatOpenAI(
            deployment_name="gpt-4o",
            api_version="2024-08-01-preview",
            temperature=temperature
        )
        
        # Quality thresholds
        self.thresholds = {
            'excellent': 9.0,
            'good': 7.0,
            'acceptable': 5.0,
            'poor': 3.0
        }
    
    def evaluate(
        self,
        question: str,
        answer: str,
        context: str,
        citations: Optional[List[Dict]] = None
    ) -> EvaluationResult:
        """
        Evaluate a single answer across all dimensions.
        
        Args:
            question: The user's question
            answer: The generated answer to evaluate
            context: The retrieved context used to generate the answer
            citations: Optional list of citation metadata
            
        Returns:
            EvaluationResult with scores and reasoning
        """
        # Evaluate each dimension
        faithfulness = self._evaluate_faithfulness(question, answer, context)
        relevance = self._evaluate_relevance(question, answer)
        citation_accuracy = self._evaluate_citation_accuracy(answer, context, citations)
        completeness = self._evaluate_completeness(question, answer, context)
        coherence = self._evaluate_coherence(answer)
        
        # Calculate overall quality score
        quality_score = (
            faithfulness['score'] +
            relevance['score'] +
            citation_accuracy['score'] +
            completeness['score'] +
            coherence['score']
        ) / 5.0
        
        # Determine pass/fail
        passed = quality_score >= self.thresholds['good']
        
        # Create result
        result = EvaluationResult(
            question=question,
            answer=answer,
            context=context,
            faithfulness_score=faithfulness['score'],
            relevance_score=relevance['score'],
            citation_accuracy_score=citation_accuracy['score'],
            completeness_score=completeness['score'],
            coherence_score=coherence['score'],
            quality_score=quality_score,
            faithfulness_reasoning=faithfulness['reasoning'],
            relevance_reasoning=relevance['reasoning'],
            citation_reasoning=citation_accuracy['reasoning'],
            completeness_reasoning=completeness['reasoning'],
            coherence_reasoning=coherence['reasoning'],
            passed=passed
        )
        
        return result
    
    def _evaluate_faithfulness(self, question: str, answer: str, context: str) -> Dict:
        """
        Evaluate faithfulness: Is the answer grounded in the context?
        
        This is the MOST IMPORTANT metric for RAG systems.
        Detects hallucinations and unsupported claims.
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert evaluator for RAG systems.

Evaluate the FAITHFULNESS of the answer: Are all claims in the answer supported by the context?

**Scoring Guide (0-10):**
- 10: All claims fully supported, no hallucinations
- 8-9: Mostly supported, minor extrapolations
- 6-7: Partially supported, some unsupported claims
- 4-5: Several unsupported claims or inaccuracies
- 2-3: Mostly hallucinated or contradicts context
- 0-1: Completely fabricated, no grounding

**Focus on:**
- Factual accuracy (numbers, dates, names must match context)
- No information added beyond context
- No contradictions with context
- Proper refusals when context insufficient

Respond in this exact format:
SCORE: [0-10]
REASONING: [1-2 sentences explaining the score]
ISSUES: [List specific unsupported claims, if any]"""),
            ("user", """Question: {question}

Context:
{context}

Answer to evaluate:
{answer}

Evaluate faithfulness:""")
        ])
        
        chain = prompt | self.llm
        response = chain.invoke({
            "question": question,
            "context": context[:2000],  # Limit context length
            "answer": answer
        })
        
        return self._parse_evaluation_response(response.content)
    
    def _evaluate_relevance(self, question: str, answer: str) -> Dict:
        """
        Evaluate relevance: Does the answer address the question?
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert evaluator for RAG systems.

Evaluate the RELEVANCE of the answer: Does it directly address the question?

**Scoring Guide (0-10):**
- 10: Perfectly addresses question, complete answer
- 8-9: Addresses question well, minor gaps
- 6-7: Partially addresses question, some relevant info
- 4-5: Tangentially related, misses key points
- 2-3: Mostly off-topic or irrelevant
- 0-1: Completely irrelevant

**Focus on:**
- Does it answer what was asked?
- Is it specific to the question (not generic)?
- Does it address all parts of multi-part questions?

Respond in this exact format:
SCORE: [0-10]
REASONING: [1-2 sentences explaining the score]"""),
            ("user", """Question: {question}

Answer to evaluate:
{answer}

Evaluate relevance:""")
        ])
        
        chain = prompt | self.llm
        response = chain.invoke({
            "question": question,
            "answer": answer
        })
        
        return self._parse_evaluation_response(response.content)
    
    def _evaluate_citation_accuracy(
        self,
        answer: str,
        context: str,
        citations: Optional[List[Dict]]
    ) -> Dict:
        """
        Evaluate citation accuracy: Are citations correct and complete?
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert evaluator for RAG systems.

Evaluate CITATION ACCURACY: Are citations correct, complete, and properly formatted?

**Scoring Guide (0-10):**
- 10: All claims cited, citations accurate, proper formatting
- 8-9: Most claims cited, citations accurate
- 6-7: Some citations present, mostly accurate
- 4-5: Few citations, some inaccuracies
- 2-3: Citations missing or mostly incorrect
- 0-1: No citations or completely wrong

**Focus on:**
- Are inline citations present ([1], [2], etc.)?
- Does every claim have a citation?
- Are citation markers used correctly?
- Are there citations for factual statements?

Respond in this exact format:
SCORE: [0-10]
REASONING: [1-2 sentences explaining the score]"""),
            ("user", """Answer to evaluate:
{answer}

Context (for reference):
{context}

Evaluate citation accuracy:""")
        ])
        
        chain = prompt | self.llm
        response = chain.invoke({
            "answer": answer,
            "context": context[:1500]
        })
        
        return self._parse_evaluation_response(response.content)
    
    def _evaluate_completeness(self, question: str, answer: str, context: str) -> Dict:
        """
        Evaluate completeness: Does the answer cover all aspects?
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert evaluator for RAG systems.

Evaluate COMPLETENESS: Does the answer cover all aspects of the question?

**Scoring Guide (0-10):**
- 10: Comprehensive, covers all aspects, includes helpful details
- 8-9: Covers main aspects, minor details missing
- 6-7: Covers some aspects, noticeable gaps
- 4-5: Incomplete, missing important information
- 2-3: Very incomplete, minimal information
- 0-1: Almost no useful information

**Focus on:**
- Are all parts of the question answered?
- Are important details included (requirements, procedures, etc.)?
- Is relevant context provided?
- Are follow-up needs anticipated?

Respond in this exact format:
SCORE: [0-10]
REASONING: [1-2 sentences explaining the score]
MISSING: [List what's missing, if anything]"""),
            ("user", """Question: {question}

Answer to evaluate:
{answer}

Context (what was available):
{context}

Evaluate completeness:""")
        ])
        
        chain = prompt | self.llm
        response = chain.invoke({
            "question": question,
            "answer": answer,
            "context": context[:1500]
        })
        
        return self._parse_evaluation_response(response.content)
    
    def _evaluate_coherence(self, answer: str) -> Dict:
        """
        Evaluate coherence: Is the answer well-structured and clear?
        """
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert evaluator for RAG systems.

Evaluate COHERENCE: Is the answer well-structured, clear, and professional?

**Scoring Guide (0-10):**
- 10: Excellent structure, very clear, professional tone
- 8-9: Well-structured, clear, good tone
- 6-7: Acceptable structure, mostly clear
- 4-5: Poor structure, somewhat unclear
- 2-3: Confusing, hard to follow
- 0-1: Incoherent, incomprehensible

**Focus on:**
- Logical flow and organization
- Clarity of language
- Professional tone
- Proper formatting (if applicable)
- Readability

Respond in this exact format:
SCORE: [0-10]
REASONING: [1-2 sentences explaining the score]"""),
            ("user", """Answer to evaluate:
{answer}

Evaluate coherence:""")
        ])
        
        chain = prompt | self.llm
        response = chain.invoke({"answer": answer})
        
        return self._parse_evaluation_response(response.content)
    
    def _parse_evaluation_response(self, response: str) -> Dict:
        """Parse LLM evaluation response into structured format"""
        lines = response.strip().split('\n')
        
        score = 0.0
        reasoning = ""
        issues = ""
        missing = ""
        
        for line in lines:
            line = line.strip()
            if line.startswith("SCORE:"):
                try:
                    score_text = line.replace("SCORE:", "").strip()
                    # Extract just the number (handle "8-9" or "8/10" formats)
                    score_text = score_text.split('-')[0].split('/')[0].strip()
                    score = float(score_text)
                except ValueError:
                    score = 0.0
            elif line.startswith("REASONING:"):
                reasoning = line.replace("REASONING:", "").strip()
            elif line.startswith("ISSUES:"):
                issues = line.replace("ISSUES:", "").strip()
            elif line.startswith("MISSING:"):
                missing = line.replace("MISSING:", "").strip()
        
        # If reasoning is empty, combine subsequent lines
        if not reasoning and len(lines) > 1:
            reasoning = " ".join(lines[1:]).strip()
        
        return {
            'score': score,
            'reasoning': reasoning,
            'issues': issues,
            'missing': missing
        }
    
    def evaluate_batch(
        self,
        test_cases: List[Dict[str, Any]]
    ) -> List[EvaluationResult]:
        """
        Evaluate multiple answers in batch.
        
        Args:
            test_cases: List of dicts with keys: question, answer, context, citations
            
        Returns:
            List of EvaluationResults
        """
        results = []
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n{'='*80}")
            print(f"Evaluating {i}/{len(test_cases)}: {test_case['question'][:60]}...")
            print(f"{'='*80}")
            
            result = self.evaluate(
                question=test_case['question'],
                answer=test_case['answer'],
                context=test_case.get('context', ''),
                citations=test_case.get('citations', [])
            )
            
            results.append(result)
            
            # Print summary
            print(f"Quality Score: {result.quality_score:.1f}/10 {'✅' if result.passed else '❌'}")
            print(f"  Faithfulness: {result.faithfulness_score:.1f}")
            print(f"  Relevance: {result.relevance_score:.1f}")
            print(f"  Citations: {result.citation_accuracy_score:.1f}")
            print(f"  Completeness: {result.completeness_score:.1f}")
            print(f"  Coherence: {result.coherence_score:.1f}")
        
        return results
    
    def generate_report(self, results: List[EvaluationResult]) -> Dict:
        """
        Generate evaluation report with statistics.
        
        Args:
            results: List of evaluation results
            
        Returns:
            Dictionary with aggregate statistics
        """
        if not results:
            return {}
        
        # Calculate averages
        avg_faithfulness = sum(r.faithfulness_score for r in results) / len(results)
        avg_relevance = sum(r.relevance_score for r in results) / len(results)
        avg_citations = sum(r.citation_accuracy_score for r in results) / len(results)
        avg_completeness = sum(r.completeness_score for r in results) / len(results)
        avg_coherence = sum(r.coherence_score for r in results) / len(results)
        avg_quality = sum(r.quality_score for r in results) / len(results)
        
        # Pass rate
        passed = sum(1 for r in results if r.passed)
        pass_rate = passed / len(results)
        
        # Quality distribution
        excellent = sum(1 for r in results if r.quality_score >= self.thresholds['excellent'])
        good = sum(1 for r in results if self.thresholds['good'] <= r.quality_score < self.thresholds['excellent'])
        acceptable = sum(1 for r in results if self.thresholds['acceptable'] <= r.quality_score < self.thresholds['good'])
        poor = sum(1 for r in results if r.quality_score < self.thresholds['acceptable'])
        
        report = {
            'total_evaluated': len(results),
            'passed': passed,
            'pass_rate': pass_rate,
            'average_scores': {
                'faithfulness': avg_faithfulness,
                'relevance': avg_relevance,
                'citation_accuracy': avg_citations,
                'completeness': avg_completeness,
                'coherence': avg_coherence,
                'overall_quality': avg_quality
            },
            'distribution': {
                'excellent': excellent,
                'good': good,
                'acceptable': acceptable,
                'poor': poor
            },
            'failed_cases': [
                {
                    'question': r.question,
                    'quality_score': r.quality_score,
                    'issues': {
                        'faithfulness': r.faithfulness_score if r.faithfulness_score < 7 else None,
                        'relevance': r.relevance_score if r.relevance_score < 7 else None,
                        'citations': r.citation_accuracy_score if r.citation_accuracy_score < 7 else None,
                        'completeness': r.completeness_score if r.completeness_score < 7 else None
                    }
                }
                for r in results if not r.passed
            ]
        }
        
        return report
    
    def print_report(self, report: Dict):
        """Print formatted evaluation report"""
        print("\n" + "="*80)
        print("📊 EVALUATION REPORT")
        print("="*80)
        
        print(f"\n📈 Overall Statistics:")
        print(f"  Total Evaluated: {report['total_evaluated']}")
        print(f"  Passed: {report['passed']}/{report['total_evaluated']}")
        print(f"  Pass Rate: {report['pass_rate']:.1%}")
        
        print(f"\n📊 Average Scores (0-10):")
        scores = report['average_scores']
        print(f"  Overall Quality: {scores['overall_quality']:.1f}")
        print(f"  ├─ Faithfulness: {scores['faithfulness']:.1f}")
        print(f"  ├─ Relevance: {scores['relevance']:.1f}")
        print(f"  ├─ Citation Accuracy: {scores['citation_accuracy']:.1f}")
        print(f"  ├─ Completeness: {scores['completeness']:.1f}")
        print(f"  └─ Coherence: {scores['coherence']:.1f}")
        
        print(f"\n🎯 Quality Distribution:")
        dist = report['distribution']
        print(f"  Excellent (9-10): {dist['excellent']}")
        print(f"  Good (7-9):      {dist['good']}")
        print(f"  Acceptable (5-7): {dist['acceptable']}")
        print(f"  Poor (<5):       {dist['poor']}")
        
        if report['failed_cases']:
            print(f"\n❌ Failed Cases ({len(report['failed_cases'])}):")
            for i, case in enumerate(report['failed_cases'][:5], 1):
                print(f"\n  {i}. {case['question'][:70]}...")
                print(f"     Quality: {case['quality_score']:.1f}/10")
                issues = [k for k, v in case['issues'].items() if v is not None]
                if issues:
                    print(f"     Issues: {', '.join(issues)}")
        
        print("\n" + "="*80)


# Example usage
if __name__ == "__main__":
    print("🧪 Answer Evaluator - Testing\n")
    print("="*80)
    
    evaluator = AnswerEvaluator()
    
    # Test case: Good answer
    test_good = {
        'question': "How many days of sick leave do I get?",
        'answer': "According to the HR Leave Policy (HR-LEAVE-001), full-time employees are entitled to 12 days of sick leave per calendar year [1]. This leave can be taken for personal illness or medical appointments.",
        'context': "HR-LEAVE-001: Leave Policy\n\n3.2 Sick Leave\n\nFull-time employees are entitled to 12 days of sick leave per calendar year. Sick leave can be used for personal illness, medical appointments, or caring for immediate family members who are ill.",
        'citations': [{'citation_id': 1, 'policy_id': 'HR-LEAVE-001'}]
    }
    
    print("\n✅ Testing GOOD answer:")
    print(f"Question: {test_good['question']}")
    result = evaluator.evaluate(**test_good)
    
    print(f"\nResults:")
    print(f"  Quality Score: {result.quality_score:.1f}/10")
    print(f"  Faithfulness: {result.faithfulness_score:.1f} - {result.faithfulness_reasoning}")
    print(f"  Relevance: {result.relevance_score:.1f} - {result.relevance_reasoning}")
    print(f"  Citations: {result.citation_accuracy_score:.1f} - {result.citation_reasoning}")
    print(f"  Status: {'PASS ✅' if result.passed else 'FAIL ❌'}")
    
    print("\n" + "="*80)
