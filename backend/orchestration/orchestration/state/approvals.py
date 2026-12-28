from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from ..core.authorization import AuthorizationContext
from ..state.models import (
    ApprovalDecisionRecord,
    ApprovalDecisionValue,
    ApprovalRequestRecord,
    ApprovalStatus,
)
from ..state.persistence import ExecutionStore
from ..state.resume import ResumeService
from ..state.persistence import (
    ActiveResumeConflictError,
    StaleCheckpointError,
    TerminalExecutionError,
    PersistenceLockedError,
    ApprovalExpiredError as PersistenceApprovalExpired,
    ApprovalConflictError as PersistenceApprovalConflict,
    ApprovalChecksumError as PersistenceApprovalChecksum,
    ApprovalNotFoundError as PersistenceApprovalNotFound,
)


class ApprovalNotFoundError(LookupError):
    pass


class ApprovalConflictError(ValueError):
    pass


class ApprovalExpiredError(ValueError):
    pass


class ApprovalChecksumError(ValueError):
    pass


class ApprovalLifecycleError(ValueError):
    pass


class ApprovalAuthorizationError(PermissionError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def calculate_approval_checksum(
    *,
    execution_id: str,
    checkpoint_id: str,
    workflow_id: str,
    workflow_version: str,
    action_type: str,
    action_description: str,
    inputs: dict[str, Any],
    assumptions: list[str],
    resources: dict[str, Any],
    checkpoint_generation: int = 0,
    state_schema_version: str = "",
    rationale: str = "",
    risks: list[str] | None = None,
) -> str:
    payload = {
        "execution_id": execution_id,
        "checkpoint_id": checkpoint_id,
        "checkpoint_generation": checkpoint_generation,
        "workflow_id": workflow_id,
        "workflow_version": workflow_version,
        "state_schema_version": state_schema_version,
        "action_type": action_type,
        "action_version": "1",
        "action_description": action_description,
        "rationale": rationale,
        "inputs": inputs,
        "assumptions": assumptions,
        "resources": resources,
        "risks": risks or [],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def calculate_decision_payload_checksum(
    *,
    approval_id: str,
    decision: ApprovalDecisionValue,
    reason: str,
    idempotency_key: str,
    actor_id: str,
    actor_role: str,
) -> str:
    payload = {
        "approval_id": approval_id,
        "decision": decision.value,
        "reason": reason,
        "idempotency_key": idempotency_key,
        "actor_id": actor_id,
        "actor_role": actor_role,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class ApprovalService:
    def __init__(
        self,
        store: ExecutionStore,
        resume_service: ResumeService,
    ) -> None:
        self.store = store
        self.resume_service = resume_service

    def create(
        self,
        *,
        execution_id: str,
        checkpoint_id: str,
        action_type: str,
        action_description: str,
        rationale: str,
        inputs: dict[str, Any],
        assumptions: list[str],
        resources: dict[str, Any],
        risks: list[str],
        expires_at: datetime | None,
        actor: AuthorizationContext,
    ) -> ApprovalRequestRecord:
        now = datetime.now(timezone.utc)
        effective_expiry = expires_at or (now + timedelta(hours=1))
        if effective_expiry.tzinfo is None:
            effective_expiry = effective_expiry.replace(tzinfo=timezone.utc)
        effective_expiry = effective_expiry.astimezone(timezone.utc)
        if effective_expiry <= now:
            raise ApprovalExpiredError("Approval expiration must be in the future.")

        execution = self.store.get(execution_id)
        if execution is None:
            raise ApprovalNotFoundError("Execution not found.")
        checkpoint = self.store.get_checkpoint(execution_id, checkpoint_id)
        if checkpoint is None:
            raise ApprovalConflictError("Checkpoint is unknown or belongs to another execution.")

        checksum = calculate_approval_checksum(
            execution_id=execution_id,
            checkpoint_id=checkpoint_id,
            workflow_id=checkpoint.workflow_id,
            workflow_version=checkpoint.workflow_version,
            action_type=action_type,
            action_description=action_description,
            inputs=inputs,
            assumptions=assumptions,
            resources=resources,
            checkpoint_generation=checkpoint.checkpoint_generation,
            state_schema_version=checkpoint.state_schema_version,
            rationale=rationale,
            risks=risks,
        )
        try:
            return self.store.create_approval_request(
                execution_id=execution_id,
                checkpoint_id=checkpoint_id,
                checkpoint_generation=checkpoint.checkpoint_generation,
                workflow_id=checkpoint.workflow_id,
                workflow_version=checkpoint.workflow_version,
                state_schema_version=checkpoint.state_schema_version,
                action_type=action_type,
                action_description=action_description,
                rationale=rationale,
                inputs=inputs,
                assumptions=assumptions,
                resources=resources,
                risks=risks,
                input_checksum=checksum,
                expires_at=effective_expiry,
                requested_by=actor.actor_id,
            )
        except PersistenceApprovalNotFound as exc:
            raise ApprovalNotFoundError(str(exc)) from exc
        except PersistenceApprovalConflict as exc:
            raise ApprovalConflictError(str(exc)) from exc
        except PersistenceLockedError as exc:
            raise ApprovalConflictError("Approval persistence is temporarily locked.") from exc

    def list(self, execution_id: str) -> list[ApprovalRequestRecord]:
        if self.store.get(execution_id) is None:
            raise ApprovalNotFoundError("Execution not found.")
        return self.store.list_approval_requests(execution_id)

    def get(self, approval_id: str) -> ApprovalRequestRecord:
        request = self.store.get_approval_request(approval_id)
        if request is None:
            raise ApprovalNotFoundError("Approval not found.")
        return request

    def reconcile_expired(self) -> int:
        return self.store.reconcile_expired_approvals()

    def submit_decision(
        self,
        *,
        approval_id: str,
        decision: ApprovalDecisionValue,
        reason: str,
        idempotency_key: str,
        actor: AuthorizationContext,
    ) -> ApprovalDecisionRecord:
        request = self.store.get_approval_request(approval_id)
        if request is None:
            raise ApprovalNotFoundError("Approval not found.")

        payload_checksum = calculate_decision_payload_checksum(
            approval_id=approval_id,
            decision=decision,
            reason=reason,
            idempotency_key=idempotency_key,
            actor_id=actor.actor_id,
            actor_role=actor.actor_role,
        )
        try:
            return self.store.submit_approval_decision(
                approval_id=approval_id,
                decision=decision,
                reason=reason,
                idempotency_key=idempotency_key,
                payload_checksum=payload_checksum,
                actor_id=actor.actor_id,
                actor_role=actor.actor_role,
            )
        except PersistenceApprovalNotFound as exc:
            raise ApprovalNotFoundError(str(exc)) from exc
        except PersistenceApprovalExpired as exc:
            raise ApprovalExpiredError(str(exc)) from exc
        except PersistenceApprovalConflict as exc:
            raise ApprovalConflictError(str(exc)) from exc
        except PersistenceLockedError as exc:
            raise ApprovalConflictError("Decision persistence is temporarily locked.") from exc

    def execute_approved_test_action(
        self,
        approval: ApprovalRequestRecord,
    ) -> dict[str, Any]:
        if approval.action_type != "deterministic_test":
            raise ApprovalLifecycleError("Only deterministic_test is supported in this milestone.")

        recomputed = calculate_approval_checksum(
            execution_id=approval.execution_id,
            checkpoint_id=approval.checkpoint_id,
            workflow_id=approval.workflow_id,
            workflow_version=approval.workflow_version,
            action_type=approval.action_type,
            action_description=approval.action_description,
            inputs=approval.inputs,
            assumptions=approval.assumptions,
            resources=approval.resources,
            checkpoint_generation=approval.checkpoint_generation,
            state_schema_version=approval.state_schema_version,
            rationale=approval.rationale,
            risks=approval.risks,
        )
        if recomputed != approval.input_checksum:
            raise ApprovalChecksumError("Approval action inputs no longer match their checksum.")

        return {
            "operation": "deterministic_test",
            "action_type": approval.action_type,
            "input_checksum": approval.input_checksum,
            "approved_at": datetime.now(timezone.utc).isoformat(),
        }

    def resume(
        self,
        *,
        approval_id: str,
        idempotency_key: str,
        actor: AuthorizationContext,
    ) -> dict[str, Any]:
        approval = self.store.get_approval_request(approval_id)
        if approval is None:
            raise ApprovalNotFoundError("Approval not found.")

        existing_resume = self.store.get_resume_request(
            approval.execution_id,
            idempotency_key,
        )
        request_checksum = hashlib.sha256(canonical_json({
            "approval_id": approval.approval_id,
            "execution_id": approval.execution_id,
            "checkpoint_id": approval.checkpoint_id,
            "checkpoint_generation": approval.checkpoint_generation,
            "action_type": approval.action_type,
            "action_checksum": approval.input_checksum,
            "idempotency_key": idempotency_key,
        }).encode("utf-8")).hexdigest()
        if existing_resume is not None:
            if existing_resume.checkpoint_id != approval.checkpoint_id or existing_resume.request_checksum != request_checksum:
                raise ApprovalConflictError(
                    "Resume idempotency key belongs to a different checkpoint."
                )
            if existing_resume.status.value == "succeeded":
                return existing_resume.outcome
            if existing_resume.status.value == "failed":
                raise ApprovalLifecycleError(
                    "The approved action previously failed."
                )
            raise ApprovalConflictError(
                "The approved action is already executing or awaiting reconciliation."
            )

        recomputed = calculate_approval_checksum(
            execution_id=approval.execution_id,
            checkpoint_id=approval.checkpoint_id,
            workflow_id=approval.workflow_id,
            workflow_version=approval.workflow_version,
            action_type=approval.action_type,
            action_description=approval.action_description,
            inputs=approval.inputs,
            assumptions=approval.assumptions,
            resources=approval.resources,
            checkpoint_generation=approval.checkpoint_generation,
            state_schema_version=approval.state_schema_version,
            rationale=approval.rationale,
            risks=approval.risks,
        )
        if recomputed != approval.input_checksum:
            raise ApprovalChecksumError("Approval action inputs no longer match their checksum.")

        try:
            claim, is_new = self.store.resume_approved_atomic(
                approval_id=approval_id,
                idempotency_key=idempotency_key,
                request_checksum=request_checksum,
            )
        except PersistenceApprovalNotFound as exc:
            raise ApprovalNotFoundError(str(exc)) from exc
        except PersistenceApprovalExpired as exc:
            raise ApprovalExpiredError(str(exc)) from exc
        except PersistenceApprovalConflict as exc:
            raise ApprovalConflictError(str(exc)) from exc
        except PersistenceApprovalChecksum as exc:
            raise ApprovalChecksumError(str(exc)) from exc
        except ApprovalExpiredError as exc:
            raise ApprovalExpiredError(str(exc)) from exc
        except ActiveResumeConflictError as exc:
            raise ApprovalConflictError("Another resume operation owns this execution.") from exc
        except StaleCheckpointError as exc:
            raise ApprovalConflictError("Approved checkpoint is stale or superseded.") from exc
        except TerminalExecutionError as exc:
            raise ApprovalLifecycleError("Execution is terminal and cannot resume.") from exc
        except PersistenceLockedError as exc:
            raise ApprovalConflictError("Resume claim is temporarily locked.") from exc
        if claim is None:
            raise ApprovalLifecycleError("Approval cannot currently acquire a resume lease.")
        if not is_new:
            if claim.status.value == "succeeded":
                return claim.outcome
            if claim.status.value == "failed":
                raise ApprovalLifecycleError("The approved action previously failed.")
            raise ApprovalConflictError("The approved action is already executing or awaiting reconciliation.")

        state = self.store.get(approval.execution_id)
        if state is None:
            raise ApprovalNotFoundError("Execution not found.")

        try:
            ownership = self.store.verify_resume_ownership(
                approval.execution_id,
                approval.checkpoint_id,
                claim.lease_token,
                claim.fencing_generation,
            )
            if not ownership:
                raise ApprovalConflictError("Approved resume ownership is no longer valid.")
            action_receipt = self.execute_approved_test_action(approval)
            state.trace.append({
                "node": "approval.action",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "approval_id": approval_id,
                "action_type": approval.action_type,
                "input_checksum": approval.input_checksum,
            })
            state.final_result = {
                "approved_action": action_receipt,
            }
            state.status = state.status.__class__.COMPLETED
            state.timestamps["completed"] = datetime.now(timezone.utc)
            state.timestamps["updated"] = state.timestamps["completed"]
            self.store.complete_approved_resume(
                approval_id=approval_id,
                resume_id=claim.resume_id,
                lease_token=claim.lease_token,
                fencing_generation=claim.fencing_generation,
                outcome=action_receipt,
                completed_state=state,
            )
            return action_receipt
        except Exception as exc:
            self.store.fail_approved_resume(
                approval_id=approval_id,
                resume_id=claim.resume_id,
                lease_token=claim.lease_token,
                fencing_generation=claim.fencing_generation,
                safe_error_code="approved_resume_failed",
                outcome_unknown=False,
            )
            raise ApprovalLifecycleError("Approved action could not be executed safely.") from exc
