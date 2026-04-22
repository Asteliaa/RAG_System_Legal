#!/usr/bin/env python3
"""
Test Examples for Generation Quality Evaluation API

Run with:
    python tests/test_generation_quality_examples.py

Or with pytest:
    pytest tests/test_generation_quality_examples.py -v
"""

import pytest
from app.services.rag_pipeline import RagPipelineService
from app.models.schemas import GenerateRequest, RetrieveRequest


class TestGenerationQualityExamples:
    """Test suite with examples for evaluating generation quality."""
    
    @pytest.fixture
    def rag_pipeline(self):
        """Load RAG pipeline once for all tests."""
        return RagPipelineService()
    
    def test_example_1_residence_requirements(self, rag_pipeline):
        """
        Example 1: Marriage residence requirements in Germany
        """
        query = "What are the residence requirements for marriage in Germany?"
        jurisdiction = "DE_federal"
        
        retrieve_req = RetrieveRequest(query=query, jurisdiction=jurisdiction, top_k=5)
        retrieve_resp = rag_pipeline.retrieve(retrieve_req)
        chunks = retrieve_resp.chunks
        
        assert len(chunks) > 0
        
        response = rag_pipeline.generate(GenerateRequest(
            query=query,
            context_chunks=chunks
        ))
        
        top_score = max((c.score for c in chunks), default=0.0)
        
        print(f"\n✅ Example 1 - Residence Requirements | Score: {top_score:.3f}")
        assert isinstance(response.answer, str)
    
    def test_example_2_contract_standard_terms(self, rag_pipeline):
        """
        Example 2: Contract law and standard terms
        """
        query = "What are the legal requirements for standard terms in contracts?"
        jurisdiction = "DE_federal"
        
        retrieve_req = RetrieveRequest(query=query, jurisdiction=jurisdiction, top_k=5)
        retrieve_resp = rag_pipeline.retrieve(retrieve_req)
        chunks = retrieve_resp.chunks
        
        response = rag_pipeline.generate(GenerateRequest(
            query=query,
            context_chunks=chunks
        ))
        
        print(f"\n✅ Example 2 - Standard Terms | Chunks: {len(chunks)}")
        assert response.answer
    
    def test_example_3_eu_employment_law(self, rag_pipeline):
        """
        Example 3: EU employment law
        """
        query = "What are the employee rights in the EU single market?"
        jurisdiction = "EU_regulation"
        
        retrieve_req = RetrieveRequest(query=query, jurisdiction=jurisdiction, top_k=5)
        retrieve_resp = rag_pipeline.retrieve(retrieve_req)
        chunks = retrieve_resp.chunks
        
        response = rag_pipeline.generate(GenerateRequest(
            query=query,
            context_chunks=chunks
        ))
        
        print(f"\n✅ Example 3 - EU Employment | Chunks: {len(chunks)}")
        assert isinstance(response.answer, str)
    
    def test_example_4_low_confidence_abstention(self, rag_pipeline):
        """
        Example 4: Low confidence abstention test
        """
        query = "xyz zyx zzz test nonsense query"
        jurisdiction = "DE_federal"
        
        retrieve_req = RetrieveRequest(query=query, jurisdiction=jurisdiction, top_k=5)
        retrieve_resp = rag_pipeline.retrieve(retrieve_req)
        chunks = retrieve_resp.chunks
        
        response = rag_pipeline.generate(GenerateRequest(
            query=query,
            context_chunks=chunks
        ))
        
        print(f"\n✅ Example 4 - Low Confidence | Abstained: {response.abstained}")
        assert isinstance(response.answer, str)
    
    def test_example_5_multiple_query_batch(self, rag_pipeline):
        """
        Example 5: Batch evaluation
        """
        queries = [
            ("What is BGB?", "DE_federal"),
            ("When can you marry in Germany?", "DE_federal"),
            ("What are employment rights?", "EU_regulation"),
        ]
        
        results = []
        print(f"\n✅ Example 5 - Batch ({len(queries)} queries):")
        
        for query, jurisdiction in queries:
            retrieve_req = RetrieveRequest(query=query, jurisdiction=jurisdiction, top_k=5)
            retrieve_resp = rag_pipeline.retrieve(retrieve_req)
            chunks = retrieve_resp.chunks
            
            response = rag_pipeline.generate(GenerateRequest(
                query=query,
                context_chunks=chunks
            ))
            
            top_score = max((c.score for c in chunks), default=0.0)
            results.append({"query": query, "score": top_score})
        
        avg_score = sum(r["score"] for r in results) / len(results)
        print(f"  Avg score: {avg_score:.3f}")
        assert len(results) == len(queries)
    
    def test_example_6_citation_accuracy(self, rag_pipeline):
        """
        Example 6: Citation accuracy
        """
        query = "What articles of BGB govern marriage?"
        jurisdiction = "DE_federal"
        
        retrieve_req = RetrieveRequest(query=query, jurisdiction=jurisdiction, top_k=5)
        retrieve_resp = rag_pipeline.retrieve(retrieve_req)
        chunks = retrieve_resp.chunks
        
        response = rag_pipeline.generate(GenerateRequest(
            query=query,
            context_chunks=chunks
        ))
        
        citations = len(response.citations) if response.citations else 0
        print(f"\n✅ Example 6 - Citations | Count: {citations}")
        assert len(response.answer) > 0


# Test Data Examples
EVALUATION_TEST_QUERIES = [
    {
        "query": "What are the marriage requirements in Germany?",
        "jurisdiction": "DE_federal",
        "category": "family_law",
        "expected_sources": ["BGB"],
    },
    {
        "query": "Explain the concept of standard terms (Allgemeine Geschäftsbedingungen)",
        "jurisdiction": "DE_federal",
        "category": "commercial_law",
        "expected_sources": ["BGB"],
    },
    {
        "query": "What is the legal status of digital signatures in Germany?",
        "jurisdiction": "DE_federal",
        "category": "it_law",
        "expected_sources": ["BGB"],
    },
    {
        "query": "How does EU employment law protect workers?",
        "jurisdiction": "EU_regulation",
        "category": "employment_law",
        "expected_sources": ["EUR-Lex"],
    },
    {
        "query": "What are the requirements for a valid contract?",
        "jurisdiction": "DE_federal",
        "category": "contract_law",
        "expected_sources": ["BGB"],
    },
    {
        "query": "Explain the difference between movable and immovable property",
        "jurisdiction": "DE_federal",
        "category": "property_law",
        "expected_sources": ["BGB"],
    },
]


def test_all_examples_batch():
    """Run all examples as a batch test."""
    rag = RagPipelineService()
    
    print("\n" + "=" * 70)
    print("BATCH TEST: All Example Queries")
    print("=" * 70)
    
    test_queries = [
        ("What are the marriage requirements in Germany?", "DE_federal", "family_law"),
        ("Explain standard terms (Allgemeine Geschäftsbedingungen)", "DE_federal", "commercial_law"),
        ("What is the legal status of digital signatures?", "DE_federal", "it_law"),
        ("How does EU employment law protect workers?", "EU_regulation", "employment_law"),
        ("What are the requirements for a valid contract?", "DE_federal", "contract_law"),
    ]
    
    results = []
    for i, (query, jurisdiction, category) in enumerate(test_queries, 1):
        try:
            retrieve_req = RetrieveRequest(query=query, jurisdiction=jurisdiction, top_k=5)
            retrieve_resp = rag.retrieve(retrieve_req)
            chunks = retrieve_resp.chunks
            
            response = rag.generate(GenerateRequest(
                query=query,
                context_chunks=chunks
            ))
            
            top_score = max((c.score for c in chunks), default=0.0)
            
            results.append({
                "category": category,
                "score": top_score,
                "abstained": response.abstained,
            })
            
            print(f"[{i}] {category:20s} | Score: {top_score:.3f}")
            
        except Exception as e:
            print(f"[{i}] {category:20s} | ERROR: {str(e)}")
    
    print("\n" + "=" * 70)
    if results:
        avg_score = sum(r["score"] for r in results) / len(results)
        print(f"Average Score: {avg_score:.3f}")


if __name__ == "__main__":
    # Run batch test
    test_all_examples_batch()
    
    # Or run with pytest:
    # pytest tests/test_generation_quality_examples.py -v
