from typing import Any, TypedDict

from pydantic import BaseModel, Field


class RelevanceGrade(BaseModel):
    score: float = Field(
        ..., ge=0, le=10, description="Overall signal-to-noise score 0-10"
    )
    research_depth: float = Field(
        ..., ge=0, le=10, description="Technical/research rigor 0-10"
    )
    reason: str = Field(..., description="Brief justification")


class DistilledSignal(BaseModel):
    summary: str = Field(
        ..., description="Concise bullet points grounded strictly in source"
    )
    why_it_matters: str = Field(
        ..., description="1 sentence on practical AI engineering impact"
    )
    tags: list[str] = Field(..., max_length=4, description="Up to 4 concise topic tags")


class EvalCheck(BaseModel):
    passed: bool = Field(
        ..., description="True if faithful to source and appropriately concise"
    )
    critique: str = Field(..., description="Specific issue to fix if failed")


class PersonaProfile(BaseModel):
    rules: list[str] = Field(
        ..., max_length=5, description="Up to 5 concise preference rules"
    )


class GroundedGate(BaseModel):
    answerable: bool = Field(
        ...,
        description=(
            "True ONLY if answerable strictly from facts explicitly stated "
            "in the retrieved documents without external knowledge or "
            "writing new code."
        ),
    )
    reason: str = Field(
        ..., description="One-line explanation of what is present or missing"
    )


class GroundednessCheck(BaseModel):
    is_grounded: bool = Field(
        ...,
        description=(
            "True ONLY if every claim, number, entity, and code snippet "
            "is explicitly supported by the retrieved context."
        ),
    )
    unsupported_claim: str = Field(
        ..., description="Unsupported detail if any, else 'none'"
    )


class SyntheticSample(BaseModel):
    title: str
    source_name: str
    category: str
    raw_content: str
    expected_high_signal: bool = Field(
        ..., description="True if genuine AI engineering signal, False if hype/noise"
    )
    rationale: str


class SyntheticDataset(BaseModel):
    samples: list[SyntheticSample]


class JudgeScore(BaseModel):
    faithfulness: int = Field(
        ..., ge=1, le=5, description="1=hallucinated, 5=100% grounded in source"
    )
    signal_density: int = Field(
        ..., ge=1, le=5, description="1=fluff, 5=crisp actionable facts"
    )
    verdict: str


class ClaimFaithfulnessJudge(BaseModel):
    total_claims: int = Field(
        ..., ge=1, description="Total distinct factual claims in the summary"
    )
    supported_claims: int = Field(
        ..., ge=0, description="Claims explicitly supported by the source text"
    )
    hallucinated_claims: list[str] = Field(
        default_factory=list,
        description="Unsupported or fabricated claims, empty if none",
    )
    signal_density: int = Field(
        ..., ge=1, le=5, description="1=fluff, 5=crisp actionable engineering facts"
    )
    verdict: str = Field(..., description="Short one-line assessment")


class RAGJudgeScore(BaseModel):
    faithfulness: int = Field(
        ..., ge=1, le=5, description="1=hallucinated, 5=100% grounded in documents"
    )
    answer_relevancy: int = Field(
        ..., ge=1, le=5, description="1=off-topic, 5=directly answers the question"
    )
    citation_accurate: bool = Field(
        ..., description="True if answer cites or references the right source title(s)"
    )
    unsupported_detail: str = Field(
        ..., description="Unsupported detail if any, else 'none'"
    )
    verdict: str = Field(..., description="Short one-line assessment")


class DistillJudgeItem(ClaimFaithfulnessJudge):
    item_id: str = Field(..., description="Exact ID of the evaluated item")


class BatchDistillJudge(BaseModel):
    evaluations: list[DistillJudgeItem] = Field(
        ..., description="One evaluation per input item, preserving item_id"
    )


class RAGJudgeItem(RAGJudgeScore):
    case_id: str = Field(..., description="Exact ID of the evaluated RAG case")


class BatchRAGJudge(BaseModel):
    evaluations: list[RAGJudgeItem] = Field(
        ..., description="One evaluation per input RAG case, preserving case_id"
    )


class ItemState(TypedDict, total=False):
    id: str
    title: str
    url: str
    source_name: str
    platform: str
    category: str
    resource_type: str
    trust_score: float
    published_at: str
    upvotes: int
    stars: int
    likes: int
    downloads: int
    comments: int
    virality_score: float
    community_score: float
    research_depth_score: float
    raw_content: str
    settings: dict[str, Any]
    is_duplicate: bool
    relevance_score: float
    summary: str
    why_it_matters: str
    tags: list[str]
    eval_passed: bool
    eval_critique: str
    retries: int
