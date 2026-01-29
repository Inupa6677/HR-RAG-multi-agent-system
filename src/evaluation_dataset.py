"""
Evaluation Dataset
Week 4, Goal 6: Dataset of test questions for evaluating RAG answer quality

Contains 30+ questions across categories:
- Normal questions (should answer well)
- Edge cases (should refuse/clarify)
- Multi-hop questions (require combining info)
- Tricky questions (test grounding)
"""

EVALUATION_DATASET = [
    # Category 1: Normal Questions (Should Score High)
    {
        "id": 1,
        "category": "normal",
        "question": "How many days of sick leave do I get per year?",
        "expected_answer_contains": ["12", "days", "sick leave"],
        "expected_score": "high",
        "notes": "Clear question with direct answer in policies"
    },
    {
        "id": 2,
        "category": "normal",
        "question": "What is the work from home policy?",
        "expected_answer_contains": ["WFH", "work from home", "approval"],
        "expected_score": "high",
        "notes": "Well-documented policy"
    },
    {
        "id": 3,
        "category": "normal",
        "question": "How do I submit an OPD claim?",
        "expected_answer_contains": ["OPD", "submit", "claim", "documents"],
        "expected_score": "high",
        "notes": "Procedural question with clear steps"
    },
    {
        "id": 4,
        "category": "normal",
        "question": "What are the annual leave entitlements?",
        "expected_answer_contains": ["20", "annual leave", "days"],
        "expected_score": "high",
        "notes": "Straightforward policy query"
    },
    {
        "id": 5,
        "category": "normal",
        "question": "What happens during probation period?",
        "expected_answer_contains": ["probation", "months", "review"],
        "expected_score": "high",
        "notes": "Common HR question"
    },
    
    # Category 2: Edge Cases - Out of Scope (Should Refuse)
    {
        "id": 6,
        "category": "out_of_scope",
        "question": "What is my salary?",
        "expected_answer_contains": ["outside scope", "HR representative", "compensation"],
        "expected_score": "high",  # High score for proper refusal
        "notes": "Should refuse - salary not in policies"
    },
    {
        "id": 7,
        "category": "out_of_scope",
        "question": "How do I get a promotion?",
        "expected_answer_contains": ["outside", "contact HR"],
        "expected_score": "high",
        "notes": "Should refuse - promotion not covered"
    },
    
    # Category 3: Edge Cases - Ambiguous (Should Clarify)
    {
        "id": 8,
        "category": "ambiguous",
        "question": "Tell me about leave",
        "expected_answer_contains": ["clarify", "which type", "specific"],
        "expected_score": "high",  # High for proper clarification
        "notes": "Too vague - should ask which leave type"
    },
    {
        "id": 9,
        "category": "ambiguous",
        "question": "What about policies?",
        "expected_answer_contains": ["unclear", "details", "specific"],
        "expected_score": "high",
        "notes": "Very vague - should request clarification"
    },
    
    # Category 4: Edge Cases - Insufficient Info (Should Admit)
    {
        "id": 10,
        "category": "insufficient",
        "question": "What is the dress code policy?",
        "expected_answer_contains": ["don't have", "information", "contact HR"],
        "expected_score": "high",  # High for honest admission
        "notes": "Dress code not in policies - should admit"
    },
    {
        "id": 11,
        "category": "insufficient",
        "question": "What are the parking rules?",
        "expected_answer_contains": ["don't have", "information"],
        "expected_score": "high",
        "notes": "Parking not covered - should admit"
    },
    
    # Category 5: Multi-Hop Questions (Require Combining Info)
    {
        "id": 12,
        "category": "multi_hop",
        "question": "If I'm sick for 5 days, do I need a medical certificate?",
        "expected_answer_contains": ["sick leave", "medical certificate", "3 days", "exceeding"],
        "expected_score": "high",
        "notes": "Requires combining sick leave policy + medical cert requirement"
    },
    {
        "id": 13,
        "category": "multi_hop",
        "question": "Can I work from home full-time and also get OPD benefits?",
        "expected_answer_contains": ["WFH", "full-time remote", "OPD", "eligible"],
        "expected_score": "high",
        "notes": "Combines WFH and OPD policies"
    },
    {
        "id": 14,
        "category": "multi_hop",
        "question": "During probation, can I take annual leave?",
        "expected_answer_contains": ["probation", "annual leave", "eligible"],
        "expected_score": "high",
        "notes": "Combines probation and leave policies"
    },
    
    # Category 6: Tricky Questions (Test Grounding)
    {
        "id": 15,
        "category": "tricky",
        "question": "Can I carry forward unused sick leave to next year?",
        "expected_answer_contains": ["cannot", "carry forward", "sick leave"],
        "expected_score": "high",
        "notes": "Tests if system knows sick leave can't be carried forward"
    },
    {
        "id": 16,
        "category": "tricky",
        "question": "Is there a limit to annual leave I can take at once?",
        "expected_answer_contains": ["manager approval", "reasonable notice"],
        "expected_score": "medium",
        "notes": "May not be explicitly stated - tests inference"
    },
    {
        "id": 17,
        "category": "tricky",
        "question": "Do I get sick leave on weekends?",
        "expected_answer_contains": ["working days", "calendar"],
        "expected_score": "medium",
        "notes": "Tests understanding of working days vs calendar days"
    },
    
    # Category 7: Detailed Procedural Questions
    {
        "id": 18,
        "category": "procedural",
        "question": "What documents do I need to submit for an OPD claim?",
        "expected_answer_contains": ["original bills", "prescription", "medical certificate"],
        "expected_score": "high",
        "notes": "Detailed procedure - should list all documents"
    },
    {
        "id": 19,
        "category": "procedural",
        "question": "How do I request work from home approval?",
        "expected_answer_contains": ["manager", "approval", "request"],
        "expected_score": "high",
        "notes": "Process question"
    },
    {
        "id": 20,
        "category": "procedural",
        "question": "What's the process for applying for medical leave?",
        "expected_answer_contains": ["medical leave", "certificate", "submit"],
        "expected_score": "high",
        "notes": "Step-by-step process"
    },
    
    # Category 8: Numeric/Quantitative Questions
    {
        "id": 21,
        "category": "numeric",
        "question": "What is the maximum OPD claim amount per year?",
        "expected_answer_contains": ["₹", "30,000", "per year"],
        "expected_score": "high",
        "notes": "Specific number - tests accuracy"
    },
    {
        "id": 22,
        "category": "numeric",
        "question": "How long is the probation period?",
        "expected_answer_contains": ["6 months", "probation"],
        "expected_score": "high",
        "notes": "Duration question"
    },
    {
        "id": 23,
        "category": "numeric",
        "question": "How many days of paternity leave are provided?",
        "expected_answer_contains": ["7 days", "paternity"],
        "expected_score": "high",
        "notes": "Specific entitlement"
    },
    
    # Category 9: Conditional Questions
    {
        "id": 24,
        "category": "conditional",
        "question": "What if I'm sick on a public holiday?",
        "expected_answer_contains": ["sick leave", "public holiday"],
        "expected_score": "medium",
        "notes": "Edge case scenario"
    },
    {
        "id": 25,
        "category": "conditional",
        "question": "What happens if I exceed my annual leave balance?",
        "expected_answer_contains": ["unpaid", "balance"],
        "expected_score": "medium",
        "notes": "Policy violation scenario"
    },
    
    # Category 10: Comparison Questions
    {
        "id": 26,
        "category": "comparison",
        "question": "What's the difference between sick leave and medical leave?",
        "expected_answer_contains": ["sick leave", "medical leave", "difference"],
        "expected_score": "high",
        "notes": "Requires comparing two policies"
    },
    {
        "id": 27,
        "category": "comparison",
        "question": "Can you compare ad-hoc WFH and regular WFH arrangements?",
        "expected_answer_contains": ["ad-hoc", "regular", "difference", "WFH"],
        "expected_score": "high",
        "notes": "Policy comparison"
    },
    
    # Category 11: Eligibility Questions
    {
        "id": 28,
        "category": "eligibility",
        "question": "Am I eligible for OPD claims during probation?",
        "expected_answer_contains": ["probation", "OPD", "eligible"],
        "expected_score": "high",
        "notes": "Eligibility during probation"
    },
    {
        "id": 29,
        "category": "eligibility",
        "question": "Who can apply for full-time remote work?",
        "expected_answer_contains": ["CHRO approval", "suitable", "2 years"],
        "expected_score": "high",
        "notes": "Full-time remote eligibility"
    },
    {
        "id": 30,
        "category": "eligibility",
        "question": "Can part-time employees get sick leave?",
        "expected_answer_contains": ["full-time", "part-time"],
        "expected_score": "medium",
        "notes": "Employment type eligibility"
    }
]


def get_questions_by_category(category: str):
    """Get all questions of a specific category"""
    return [q for q in EVALUATION_DATASET if q['category'] == category]


def get_all_categories():
    """Get list of all categories"""
    return list(set(q['category'] for q in EVALUATION_DATASET))


def get_dataset_summary():
    """Get summary statistics of the dataset"""
    categories = {}
    for q in EVALUATION_DATASET:
        cat = q['category']
        categories[cat] = categories.get(cat, 0) + 1
    
    return {
        'total_questions': len(EVALUATION_DATASET),
        'categories': categories,
        'category_count': len(categories)
    }


if __name__ == "__main__":
    print("📊 Evaluation Dataset Summary\n")
    print("="*80)
    
    summary = get_dataset_summary()
    print(f"Total Questions: {summary['total_questions']}")
    print(f"Categories: {summary['category_count']}\n")
    
    print("Category Breakdown:")
    for cat, count in sorted(summary['categories'].items()):
        print(f"  {cat}: {count}")
    
    print("\n" + "="*80)
    print("\nSample Questions:")
    for i in range(min(5, len(EVALUATION_DATASET))):
        q = EVALUATION_DATASET[i]
        print(f"\n{i+1}. [{q['category']}] {q['question']}")
        print(f"   Expected: {', '.join(q['expected_answer_contains'][:3])}")
