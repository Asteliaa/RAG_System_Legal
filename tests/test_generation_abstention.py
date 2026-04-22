from app.models.schemas import GenerateRequest, RetrievedChunk
from app.services.rag_pipeline import RagPipelineService


def test_generate_abstains_on_low_confidence_context() -> None:
    service = RagPipelineService()
    low_confidence_chunks = [
        RetrievedChunk(
            chunk_id="c1",
            parent_doc_id="d1",
            jurisdiction="EU",
            source="eurlex",
            title="Sample",
            article_or_paragraph="Art. 1",
            chunk_text="Sample legal text.",
            score=0.1,
            retrieval_source="rerank",
        ),
        RetrievedChunk(
            chunk_id="c2",
            parent_doc_id="d1",
            jurisdiction="EU",
            source="eurlex",
            title="Sample 2",
            article_or_paragraph="Art. 2",
            chunk_text="Another sample legal text.",
            score=0.1,
            retrieval_source="rerank",
        ),
    ]

    response = service.generate(
        GenerateRequest(query="What is lawful processing?", context_chunks=low_confidence_chunks)
    )

    assert response.abstained is True
    assert response.abstention_reason == "low_confidence_context"


def test_generate_uses_fallback_without_llm_credentials() -> None:
    service = RagPipelineService()
    confident_chunks = [
        RetrievedChunk(
            chunk_id="gdpr-6-1",
            parent_doc_id="gdpr-6",
            jurisdiction="EU",
            source="eurlex",
            title="GDPR Art. 6",
            article_or_paragraph="Art. 6",
            chunk_text="Processing is lawful if one legal basis applies.",
            score=0.95,
            retrieval_source="rerank",
        ),
        RetrievedChunk(
            chunk_id="gdpr-5-1",
            parent_doc_id="gdpr-5",
            jurisdiction="EU",
            source="eurlex",
            title="GDPR Art. 5",
            article_or_paragraph="Art. 5",
            chunk_text="Data processing should be lawful and transparent.",
            score=0.89,
            retrieval_source="rerank",
        ),
    ]

    response = service.generate(
        GenerateRequest(query="What are legal bases under GDPR?", context_chunks=confident_chunks)
    )

    assert response.abstained is False
    assert response.grounded is True
    assert len(response.citations) > 0
    assert "fallback" in response.answer.lower()
