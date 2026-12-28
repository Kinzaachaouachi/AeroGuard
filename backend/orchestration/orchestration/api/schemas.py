from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..state.models import EngineeringExecutionState


class ExecutionSummary(BaseModel):
    execution_id: str
    status: str


class ApprovalDecision(BaseModel):
    approved: bool
    reason: str


class ResumeExecutionRequest(BaseModel):
    checkpoint_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1, max_length=256)


class CreateApprovalRequest(BaseModel):
    checkpoint_id: str = Field(min_length=1)
    action_type: str = Field(min_length=1, max_length=128)
    action_description: str = Field(min_length=1, max_length=2000)
    rationale: str = Field(min_length=1, max_length=4000)
    inputs: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    resources: dict[str, Any] = Field(default_factory=dict)
    risks: list[str] = Field(default_factory=list)
    expires_at: datetime | None = None


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    reason: str = Field(min_length=1, max_length=4000)
    idempotency_key: str = Field(min_length=1, max_length=256)


class ResumeApprovedRequest(BaseModel):
    idempotency_key: str = Field(min_length=1, max_length=256)
