from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

logger = logging.getLogger(__name__)

from ..state.models import (
    CheckpointStatus,
    EngineeringExecutionState,
    ExecutionStatus,
    ResumeStatus,
    STATE_SCHEMA_VERSION,
    WORKFLOW_ID,
    WORKFLOW_VERSION,
    ResumeLeaseStatus,
)
from .persistence import (
    ExecutionStore,
    IdempotencyConflictError,
    PersistenceLockedError,
    ActiveResumeConflictError as PersistenceActiveResumeConflict,
    StaleCheckpointError as PersistenceStaleCheckpoint,
    TerminalExecutionError as PersistenceTerminalExecution,
    ForeignCheckpointError as PersistenceForeignCheckpoint,
)


class ResumeNotFoundError(LookupError):
    pass


class ForeignCheckpointError(ValueError):
    pass


class CheckpointIncompatibleError(ValueError):
    pass


class CorruptCheckpointError(ValueError):
    pass


class NonResumableCheckpointError(ValueError):
    pass


class TerminalExecutionError(ValueError):
    pass


class ResumeConflictError(ValueError):
    pass


class StaleCheckpointResumeError(ValueError):
    pass


class ActiveResumeConflictError(ValueError):
    pass


class ResumeResult:
    def __init__(
        self,
        execution_id: str,
        checkpoint_id: str,
        resume_status: ResumeStatus,
        outcome: dict[str, Any],
    ) -> None:
        self.execution_id = execution_id
        self.checkpoint_id = checkpoint_id
        self.resume_status = resume_status
        self.outcome = outcome


def _request_checksum(checkpoint_id: str, params: dict[str, Any]) -> str:
    payload = json.dumps(
        {"checkpoint_id": checkpoint_id, "params": params},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


SUPPORTED_RESUME_BOUNDARIES = {
    "coordinator": "validate",
    "validate": "finalize",
}


class ResumeService:
    def __init__(
        self,
        store: ExecutionStore,
        continuation: Callable[
            [EngineeringExecutionState, str, str | None, int | None],
            EngineeringExecutionState,
        ],
    ) -> None:
        self.store = store
        self.continuation = continuation

    def resume(
        self,
        execution_id: str,
        checkpoint_id: str,
        idempotency_key: str,
        continuation_params: dict[str, Any] | None = None,
    ) -> ResumeResult:
        params = continuation_params or {}
        checksum = _request_checksum(checkpoint_id, params)

        execution = self.store.get(execution_id)
        if execution is None:
            raise ResumeNotFoundError("Execution not found.")

        existing = self.store.get_resume_request(execution_id, idempotency_key)
        if existing is not None:
            if existing.checkpoint_id != checkpoint_id:
                raise ResumeConflictError(
                    "The idempotency key is already associated with a different resume request."
                )
            if existing.request_checksum != checksum:
                raise ResumeConflictError(
                    "The idempotency key is already associated with different resume inputs."
                )

        checkpoint = self.store.get_checkpoint(execution_id, checkpoint_id)
        if checkpoint is None:
            raise ForeignCheckpointError("Checkpoint is unknown or belongs to another execution.")

        if existing is not None:
            return ResumeResult(
                execution_id=execution_id,
                checkpoint_id=checkpoint_id,
                resume_status=existing.status,
                outcome=existing.outcome,
            )

        if execution.status in {
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        }:
            raise TerminalExecutionError("Terminal or cancelled executions cannot resume.")

        if (
            checkpoint.workflow_id != WORKFLOW_ID
            or checkpoint.workflow_version != WORKFLOW_VERSION
        ):
            raise CheckpointIncompatibleError("Checkpoint workflow version is incompatible.")
        if checkpoint.state_schema_version != STATE_SCHEMA_VERSION:
            raise CheckpointIncompatibleError("Checkpoint state schema version is incompatible.")
        if not checkpoint.resume_eligible or checkpoint.status != CheckpointStatus.AVAILABLE:
            raise NonResumableCheckpointError("Checkpoint is not eligible for continuation.")
        if checkpoint.node_name not in SUPPORTED_RESUME_BOUNDARIES:
            raise NonResumableCheckpointError("Checkpoint boundary is not supported.")

        try:
            state = self.store.get_checkpoint_state(execution_id, checkpoint_id)
        except ValidationError as exc:
            raise CorruptCheckpointError(f"Checkpoint state failed validation: {exc}") from exc
        except Exception as exc:
            raise CorruptCheckpointError(f"Checkpoint state could not be loaded: {exc}") from exc
        if state is None:
            raise CorruptCheckpointError("Checkpoint state is missing.")
        if state.execution_id != execution_id:
            raise ForeignCheckpointError("Checkpoint state belongs to another execution.")

        try:
            claim, is_new = self.store.claim_resume(
                execution_id,
                checkpoint_id,
                idempotency_key,
                checksum,
            )
        except IdempotencyConflictError as exc:
            raise ResumeConflictError(str(exc)) from exc
        except PersistenceLockedError as exc:
            raise ResumeConflictError(f"Resume claim is temporarily locked: {exc}") from exc
        except PersistenceActiveResumeConflict as exc:
            raise ActiveResumeConflictError(str(exc)) from exc
        except PersistenceStaleCheckpoint as exc:
            raise StaleCheckpointResumeError(str(exc)) from exc
        except PersistenceTerminalExecution as exc:
            raise TerminalExecutionError(str(exc)) from exc
        except PersistenceForeignCheckpoint as exc:
            raise ForeignCheckpointError(str(exc)) from exc

        if not is_new:
            return ResumeResult(
                execution_id=execution_id,
                checkpoint_id=checkpoint_id,
                resume_status=claim.status,
                outcome=claim.outcome,
            )

        if claim.lease_token is None:
            raise ResumeConflictError("Resume lease token was not issued.")
        if not self.store.verify_resume_ownership(
            execution_id,
            checkpoint_id,
            claim.lease_token,
            claim.fencing_generation,
        ):
            raise ResumeConflictError("Resume ownership, cancellation, or checkpoint ownership changed.")
        self.store.heartbeat_resume(
            execution_id,
            claim.lease_token,
            claim.fencing_generation,
        )

        self.store.mark_checkpoint_status(
            execution_id,
            checkpoint_id,
            CheckpointStatus.RESUME_REQUESTED,
            True,
            claim.lease_token,
            claim.fencing_generation,
        )
        self.store.update_resume_request(claim.resume_id, ResumeStatus.REQUESTED, {
            "message": "Resume claim accepted.",
        }, execution_id, claim.lease_token, claim.fencing_generation)
        self.store.mark_checkpoint_status(
            execution_id,
            checkpoint_id,
            CheckpointStatus.RESUME_RUNNING,
            True,
            claim.lease_token,
            claim.fencing_generation,
        )
        self.store.update_resume_request(claim.resume_id, ResumeStatus.RUNNING, {
            "message": "Resume continuation started.",
            "started_at": datetime.now(timezone.utc).isoformat(),
        }, execution_id, claim.lease_token, claim.fencing_generation)

        try:
            resumed_state = self.continuation(
                state,
                checkpoint.node_name,
                claim.lease_token,
                claim.fencing_generation,
            )
            if not self.store.verify_resume_ownership(
                execution_id,
                checkpoint_id,
                claim.lease_token,
                claim.fencing_generation,
                allow_newer_checkpoint=True,
            ):
                raise ResumeConflictError("Resume ownership changed during continuation.")
            self.store.heartbeat_resume(
                execution_id,
                claim.lease_token,
                claim.fencing_generation,
            )
            outcome = {
                "message": "Resume continuation succeeded.",
                "status": resumed_state.status.value,
                "next_node": SUPPORTED_RESUME_BOUNDARIES[checkpoint.node_name],
                "completed_at": datetime.now(timezone.utc).isoformat(),
            }
            self.store.update_resume_request(
                claim.resume_id,
                ResumeStatus.SUCCEEDED,
                outcome,
                execution_id,
                claim.lease_token,
                claim.fencing_generation,
            )
            self.store.mark_checkpoint_status(
                execution_id,
                checkpoint_id,
                CheckpointStatus.RESUME_SUCCEEDED,
                False,
                claim.lease_token,
                claim.fencing_generation,
            )
            self.store.release_resume_lease(
                execution_id,
                claim.lease_token,
                claim.fencing_generation,
                ResumeLeaseStatus.RELEASED,
            )
            return ResumeResult(
                execution_id=execution_id,
                checkpoint_id=checkpoint_id,
                resume_status=ResumeStatus.SUCCEEDED,
                outcome=outcome,
            )
        except Exception as exc:
            logger.exception("Resume continuation failed for execution %s checkpoint %s", execution_id, checkpoint_id)
            outcome = {
                "safe_error_code": "resume_failed",
                "safe_description": "Resume continuation failed. Inspect audit logs and retry after reconciliation.",
                "failed_at": datetime.now(timezone.utc).isoformat(),
            }
            resumed_state = self.store.get(execution_id)
            if resumed_state is not None:
                resumed_state.errors.append({
                    "category": "resume",
                    "message": str(exc),
                    "checkpoint_id": checkpoint_id,
                    "degraded": True,
                })
                resumed_state.timestamps["updated"] = datetime.now(timezone.utc)
                self.store.save(resumed_state)
            self.store.update_resume_request(
                claim.resume_id,
                ResumeStatus.FAILED,
                outcome,
                execution_id,
                claim.lease_token,
                claim.fencing_generation,
            )
            self.store.mark_checkpoint_status(
                execution_id,
                checkpoint_id,
                CheckpointStatus.AVAILABLE,
                True,
                claim.lease_token,
                claim.fencing_generation,
            )
            self.store.release_resume_lease(
                execution_id,
                claim.lease_token,
                claim.fencing_generation,
                ResumeLeaseStatus.RELEASED,
            )
            return ResumeResult(
                execution_id=execution_id,
                checkpoint_id=checkpoint_id,
                resume_status=ResumeStatus.FAILED,
                outcome=outcome,
            )
