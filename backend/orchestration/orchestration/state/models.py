from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


WORKFLOW_ID = "baseline-v1"
WORKFLOW_VERSION = "1"
STATE_SCHEMA_VERSION = "1.0"


class ExecutionStatus(str, Enum):
    QUEUEd = "queued"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    WAITING_FOR_TOOL = "waiting_for_tool"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RECONCILIATION_REQUIRED = "reconciliation_required"


class EngineeringAgentId(str, Enum):
    REQUIREMENTS = "requirements"
    GEOMETRY = "geometry"
    AERODYNAMICS = "aerodynamics"
    STRUCTURES = "structures"
    MATERIALS = "materials"
    OPTIMIZATION = "optimization"
    VALIDATION = "validation"


class AgentImplementationStatus(str, Enum):
    IMPLEMENTED = "implemented"
    DEFINED = "defined"


class AgentExecutionStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"
    WAITING_FOR_APPROVAL = "waiting_for_approval"


class RequirementsReadiness(str, Enum):
    READY = "ready"
    NEEDS_CLARIFICATION = "needs_clarification"
    FAILED = "failed"


class FindingOrigin(str, Enum):
    USER_INFORMATION = "user_information"
    KNOWLEDGE_SERVICE = "knowledge_service"
    AGENT_INTERPRETATION = "agent_interpretation"
    EXPLICIT_ASSUMPTION = "explicit_assumption"
    ENGINEERING_TOOL = "engineering_tool"
    DETERMINISTIC_CALCULATION = "deterministic_calculation"
    VALIDATION_CHECK = "validation_check"


class RequirementsExecutionApproval(BaseModel):
    """Explicit user approval bound to one validated requirements version."""

    spec_hash: str = Field(min_length=16, max_length=128)
    mode: Literal["strict", "creative"]
    approved_at: str | None = Field(default=None, max_length=64)
    snapshot: dict[str, Any]


class CreateExecutionRequest(BaseModel):
    user_request: str = Field(min_length=1, max_length=10000)
    design_specification: dict[str, Any] = Field(default_factory=dict)
    approval: RequirementsExecutionApproval | None = None


class CheckpointStatus(str, Enum):
    AVAILABLE = "available"
    NON_RESUMABLE = "non_resumable"
    RESUME_REQUESTED = "resume_requested"
    RESUME_RUNNING = "resume_running"
    RESUME_SUCCEEDED = "resume_succeeded"
    RESUME_FAILED = "resume_failed"


class ResumeStatus(str, Enum):
    REQUESTED = "requested"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CONFLICT = "conflict"
    INTERRUPTED = "interrupted"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


class ResumeLeaseStatus(str, Enum):
    ACTIVE = "active"
    EXPIRED = "expired"
    RELEASED = "released"
    CANCELLED = "cancelled"


class ResumeLease(BaseModel):
    execution_id: str
    resume_id: str
    lease_token: str
    fencing_generation: int
    expires_at: datetime
    claimed_at: datetime
    heartbeat_at: datetime
    attempt_number: int
    status: ResumeLeaseStatus


class ExternalOperationStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    EXECUTING = "executing"
    COMPLETED = "completed"
    FAILED = "failed"
    RECONCILIATION_REQUIRED = "reconciliation_required"


class ApprovalDecisionValue(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"


class ApprovalRequestRecord(BaseModel):
    approval_id: str
    execution_id: str
    checkpoint_id: str
    checkpoint_generation: int
    workflow_id: str
    workflow_version: str
    state_schema_version: str
    requested_action: dict[str, Any]
    action_type: str
    action_description: str
    rationale: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    resources: dict[str, Any] = Field(default_factory=dict)
    risks: list[str] = Field(default_factory=list)
    input_checksum: str
    created_at: datetime
    expires_at: datetime
    status: ApprovalStatus
    requested_by: str | None = None


class ApprovalDecisionRecord(BaseModel):
    decision_id: str
    approval_id: str
    execution_id: str
    decision: ApprovalDecisionValue
    reason: str
    actor_id: str
    actor_role: str
    idempotency_key: str
    decided_at: datetime


class CheckpointRecord(BaseModel):
    checkpoint_id: str
    execution_id: str
    checkpoint_generation: int = 0
    parent_checkpoint_id: str | None = None
    node_name: str
    workflow_id: str
    workflow_version: str
    state_schema_version: str
    status: CheckpointStatus
    resume_eligible: bool
    created_at: datetime


class ResumeRequestRecord(BaseModel):
    resume_id: str
    execution_id: str
    checkpoint_id: str
    idempotency_key: str
    request_checksum: str
    status: ResumeStatus
    outcome: dict[str, Any] = Field(default_factory=dict)
    lease_token: str | None = None
    fencing_generation: int = 0
    attempt_number: int = 1
    created_at: datetime
    updated_at: datetime


class ExternalOperationRecord(BaseModel):
    operation_id: str
    execution_id: str
    operation_key: str
    operation_type: str
    input_checksum: str
    status: str
    result_ref: str | None = None
    attempt_id: str
    fencing_generation: int = 0
    created_at: datetime
    updated_at: datetime


class EvidenceReference(BaseModel):
    document_id: str | int | None = None
    filename: str | None = None
    pages: list[int] = Field(default_factory=list)
    excerpt: str | None = None
    citation_id: str | None = None
    source_path: str | None = None
    origin: FindingOrigin | None = None


class ComponentDesignContext(BaseModel):
    """Optional, shared component information; unknown input fields are preserved."""

    model_config = ConfigDict(extra="allow")

    component_identity: Any | None = None
    purpose: Any | None = None
    geometry: Any | None = None
    dimensions: Any | None = None
    materials: Any | None = None
    operating_conditions: Any | None = None
    requirements: Any = Field(default_factory=list)
    specifications: Any | None = None
    objectives: Any | None = None
    constraints: Any | None = None
    user_images: list[Any] = Field(default_factory=list)
    user_documents: list[Any] = Field(default_factory=list)
    knowledge_evidence: list[EvidenceReference] = Field(default_factory=list)
    prior_results: list[dict[str, Any]] = Field(default_factory=list)


class AgentTaskInput(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid4()))
    execution_id: str
    agent: EngineeringAgentId
    objective: str
    user_request: str
    component_context: ComponentDesignContext = Field(default_factory=ComponentDesignContext)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    prior_results: list[dict[str, Any]] = Field(default_factory=list)
    authorized_tools: list[str] = Field(default_factory=list)
    execution_constraints: dict[str, Any] = Field(default_factory=dict)


class AgentTask(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid4()))
    agent: str
    objective: str
    status: str = "queued"
    dependencies: list[str] = Field(default_factory=list)
    component_context: ComponentDesignContext | None = None


class AgentFinding(BaseModel):
    kind: str
    summary: str
    origin: FindingOrigin
    source_refs: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationFinding(BaseModel):
    check_id: str
    status: Literal["passed", "failed", "warning", "not_assessed"]
    severity: Literal["critical", "high", "medium", "low", "informational"]
    summary: str
    explanation: str
    source_refs: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    overall_status: Literal["passed", "failed", "warning", "not_assessed"]
    summary: str
    counts: dict[str, int]
    findings: list[ValidationFinding]


class AgentNumericalResult(BaseModel):
    name: str
    value: str
    unit: str | None = None
    origin: Literal["user_information", "knowledge_service", "engineering_tool", "deterministic_calculation"]
    source_reference: str = Field(min_length=1)
    tool_execution_ref: str | None = None

    @model_validator(mode="after")
    def require_tool_reference_for_computed_values(self) -> "AgentNumericalResult":
        if self.origin == "engineering_tool" and not self.tool_execution_ref:
            raise ValueError("Engineering-tool numerical results require a tool execution reference.")
        return self


class AgentResult(BaseModel):
    task_id: str
    agent: str
    status: str
    findings: list[dict[str, Any]] = Field(default_factory=list)
    structured_findings: list[AgentFinding] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)
    numerical_results: list[AgentNumericalResult] = Field(default_factory=list)
    readiness_status: RequirementsReadiness | None = None
    component_scope: str | None = None
    analysis_scope: str | None = None
    knowledge_retrieval_status: Literal["succeeded", "no_results", "failed", "not_attempted"] | None = None
    missing_information: list[str] = Field(default_factory=list)
    structural_risks: list[str] = Field(default_factory=list)
    material_candidates: list[str] = Field(default_factory=list)
    material_properties: list[dict[str, Any]] = Field(default_factory=list)
    material_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    manufacturing_considerations: list[str] = Field(default_factory=list)
    material_risks: list[str] = Field(default_factory=list)
    optimization_objectives: list[dict[str, Any]] = Field(default_factory=list)
    design_variables: list[dict[str, Any]] = Field(default_factory=list)
    candidate_comparisons: list[dict[str, Any]] = Field(default_factory=list)
    constraint_assessments: list[dict[str, Any]] = Field(default_factory=list)
    optimization_status: Literal["compared", "incomplete", "insufficient_data"] | None = None
    optimal_candidate: str | None = None
    validation_report: ValidationReport | None = None
    unavailable_analyses: list[str] = Field(default_factory=list)
    tool_execution_refs: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    recommended_next_action: str | None = None
    provider_provenance: dict[str, Any] | None = None


class NumericalParameter(BaseModel):
    name: str
    value: str
    unit: str | None
    source_text: str


class RequirementsExtraction(BaseModel):
    design_objective: str
    explicit_requirements: list[str]
    numerical_parameters: list[NumericalParameter]
    constraints_and_limitations: list[str]
    available_specifications: list[str]
    assumptions: list[str]
    missing_information: list[str]
    ambiguities: list[str]
    potential_contradictions: list[str]


class RequirementsCompletenessReview(BaseModel):
    sufficiently_specified: bool
    critical_missing_information: list[str]
    optional_missing_information: list[str]
    inconsistencies: list[str]
    clarification_questions: list[str]
    summary: str

    @model_validator(mode="after")
    def check_completeness_consistency(self) -> "RequirementsCompletenessReview":
        if self.sufficiently_specified and (self.critical_missing_information or self.inconsistencies):
            raise ValueError(
                "A request with critical missing information or inconsistencies cannot be sufficiently specified."
            )
        if not self.sufficiently_specified and not (
            self.critical_missing_information or self.inconsistencies or self.clarification_questions
        ):
            raise ValueError(
                "A request that is not sufficiently specified must identify an issue or clarification question."
            )
        return self


class EngineeringExecutionState(BaseModel):
    execution_id: str = Field(default_factory=lambda: str(uuid4()))
    workflow_id: str = WORKFLOW_ID
    workflow_version: str = WORKFLOW_VERSION
    state_schema_version: str = STATE_SCHEMA_VERSION
    thread_id: str | None = None
    status: ExecutionStatus = ExecutionStatus.QUEUEd
    user_request: str
    design_specification: dict[str, Any] = Field(default_factory=dict)
    execution_plan: dict[str, Any] = Field(default_factory=dict)
    requirements_extraction: RequirementsExtraction | None = None
    completeness_review: RequirementsCompletenessReview | None = None
    requirements_readiness: RequirementsReadiness | None = None
    aerodynamics_requested: bool = False
    structures_requested: bool = False
    materials_requested: bool = False
    optimization_requested: bool = False
    validation_requested: bool = False
    geometry_requested: bool = False
    geometry_specification: dict[str, Any] | None = None
    geometry_result: dict[str, Any] | None = None
    engineering_validation: ValidationReport | None = None
    agent_tasks: list[AgentTask] = Field(default_factory=list)
    agent_results: list[AgentResult] = Field(default_factory=list)
    knowledge_references: list[dict[str, Any]] = Field(default_factory=list)
    tool_executions: list[dict[str, Any]] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    validation_results: list[dict[str, Any]] = Field(default_factory=list)
    approval_requests: list[dict[str, Any]] = Field(default_factory=list)
    final_result: dict[str, Any] = Field(default_factory=dict)
    errors: list[dict[str, Any]] = Field(default_factory=list)
    timestamps: dict[str, datetime] = Field(default_factory=dict)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    engineering_criteria: dict[str, Any] | None = None
    engineering_evaluation: dict[str, Any] | None = None
    optimization_problem: dict[str, Any] | None = None
    optimization_result: dict[str, Any] | None = None
    coordination_result: dict[str, Any] | None = None
    engineering_report: dict[str, Any] | None = None
