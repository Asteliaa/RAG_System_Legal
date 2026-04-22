from pydantic import BaseModel, Field


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=3, description="User legal question")
    jurisdiction: str | None = Field(default=None, description="Optional jurisdiction filter")
    top_k: int = Field(default=10, ge=1, le=100)


class RetrievedChunk(BaseModel):
    chunk_id: str
    parent_doc_id: str
    jurisdiction: str
    source: str
    title: str
    article_or_paragraph: str | None = None
    chunk_text: str
    score: float
    retrieval_source: str = Field(description="bm25 | dense | hybrid | rerank")
    visa_type: list[str] = Field(default_factory=list)


class RetrieveResponse(BaseModel):
    query: str
    strategy: str
    top_k: int
    chunks: list[RetrievedChunk]


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=3)
    candidates: list[RetrievedChunk] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=100)


class RerankResponse(BaseModel):
    query: str
    model: str
    top_k: int
    chunks: list[RetrievedChunk]


class GenerateRequest(BaseModel):
    query: str = Field(..., min_length=3)
    context_chunks: list[RetrievedChunk] = Field(default_factory=list)
    query_type: str | None = Field(default=None)


class GenerationCitation(BaseModel):
    claim: str
    chunk_id: str
    article_or_paragraph: str | None = None


class GenerateResponse(BaseModel):
    query: str
    answer: str
    citations: list[GenerationCitation]
    grounded: bool
    confidence: float | None = None
    abstained: bool = False
    abstention_reason: str | None = None


class AskRequest(BaseModel):
    query: str = Field(..., min_length=3)
    jurisdiction: str | None = None
    top_k: int = Field(default=10, ge=1, le=100)


class DetectedIntent(BaseModel):
    query_type: str
    visa_subtype: str | None = None
    jurisdiction_hint: str | None = None
    language: str = "de"


class Citation(BaseModel):
    chunk_id: str
    article: str
    source: str
    jurisdiction: str
    score: float
    text_preview: str
    url: str | None = None
    visa_type: list[str] = Field(default_factory=list)


class ChecklistItem(BaseModel):
    text: str
    legal_basis: str
    is_mandatory: bool = True


class AskResponse(BaseModel):
    query: str
    answer: str | None
    answer_sections: dict | None = None
    citations: list[Citation] = Field(default_factory=list)
    checklist: list[ChecklistItem] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    detected_intent: DetectedIntent | None = None
    confidence: float = 0.0
    latency_ms: int = 0
    retrieval: RetrieveResponse | None = None


class VersionResponse(BaseModel):
    service: str
    version: str
    environment: str
    dataset_version: str
    index_version: str


class MetricsResponse(BaseModel):
    requests_total: int
    retrieve_calls: int
    rerank_calls: int
    generate_calls: int
    ask_calls: int
    abstentions_total: int