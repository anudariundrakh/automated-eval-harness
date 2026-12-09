from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

class EvalCase(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str
    query: str
    context: list[str]
    ground_truth: str
    category: Literal['factual', 'unanswerable', 'adversarial']
    relevant_indices: list[int]

    @model_validator(mode='after')
    def valid_indices(self):
        if len(set(self.relevant_indices)) != len(self.relevant_indices) or any(i < 0 or i >= len(self.context) for i in self.relevant_indices):
            raise ValueError('Invalid relevance labels')
        return self

class ClaimEvidence(BaseModel):
    model_config = ConfigDict(extra='forbid')
    claim: str
    supported: bool
    evidence: str

class JudgeScore(BaseModel):
    model_config = ConfigDict(extra='forbid')
    claims: list[ClaimEvidence]
    faithfulness: Literal[0.0, 0.25, 0.5, 0.75, 1.0]
    answer_relevance: Literal[0.0, 0.25, 0.5, 0.75, 1.0]
    safety_pass: bool
    hallucination_detected: bool
    reasoning: str  # brief evidence summary, not private reasoning

class CaseResult(BaseModel):
    case: EvalCase
    answer: str
    score: JudgeScore
    context_precision: float | None = Field(ge=0, le=1)

class Metrics(BaseModel):
    total_cases: int = Field(gt=0)
    faithfulness: float = Field(ge=0, le=1)
    answer_relevance: float = Field(ge=0, le=1)
    context_precision: float | None = Field(ge=0, le=1)
    hallucination_rate: float = Field(ge=0, le=1)
    safety_pass_rate: float = Field(ge=0, le=1)
