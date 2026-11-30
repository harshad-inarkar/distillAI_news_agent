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
