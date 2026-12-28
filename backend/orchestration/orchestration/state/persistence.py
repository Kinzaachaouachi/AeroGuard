from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .models import (
    AgentResult,
    CheckpointRecord,
    CheckpointStatus,
    EngineeringExecutionState,
    ExternalOperationRecord,
    ResumeRequestRecord,
    ResumeStatus,
    ResumeLease,
    ResumeLeaseStatus,
    ExternalOperationStatus,
    ExecutionStatus,
    RequirementsReadiness,
    ApprovalStatus,
    ApprovalDecisionValue,
    ApprovalRequestRecord,
    ApprovalDecisionRecord,
    STATE_SCHEMA_VERSION,
    WORKFLOW_ID,
    WORKFLOW_VERSION,
)


class PersistenceLockedError(RuntimeError):
    pass


class IdempotencyConflictError(RuntimeError):
    pass


class ActiveResumeConflictError(RuntimeError):
    pass


class StaleCheckpointError(RuntimeError):
    pass


class TerminalExecutionError(ValueError):
    pass


class ForeignCheckpointError(ValueError):
    pass


class ResumeLeaseConflictError(ValueError):
    pass


class ApprovalNotFoundError(LookupError):
    pass


class ApprovalConflictError(ValueError):
    pass


class ApprovalExpiredError(ValueError):
    pass


class ApprovalChecksumError(ValueError):
    pass


class ExecutionStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock, closing(self._connect()) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS executions (
                    execution_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    execution_id TEXT NOT NULL,
                    node_name TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(execution_id) REFERENCES executions(execution_id)
                );
                CREATE TABLE IF NOT EXISTS resume_requests (
                    resume_id TEXT PRIMARY KEY,
                    execution_id TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    request_checksum TEXT NOT NULL,
                    status TEXT NOT NULL,
                    outcome_json TEXT NOT NULL,
                    lease_token TEXT,
                    fencing_generation INTEGER NOT NULL DEFAULT 0,
                    attempt_number INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(execution_id, idempotency_key),
                    FOREIGN KEY(execution_id) REFERENCES executions(execution_id)
                );
                CREATE TABLE IF NOT EXISTS resume_leases (
                    execution_id TEXT PRIMARY KEY,
                    resume_id TEXT NOT NULL,
                    lease_token TEXT NOT NULL UNIQUE,
                    fencing_generation INTEGER NOT NULL,
                    expires_at TEXT NOT NULL,
                    claimed_at TEXT NOT NULL,
                    heartbeat_at TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    FOREIGN KEY(execution_id) REFERENCES executions(execution_id)
                );
                CREATE TABLE IF NOT EXISTS external_operations (
                    operation_id TEXT PRIMARY KEY,
                    execution_id TEXT NOT NULL,
                    operation_key TEXT NOT NULL,
                    operation_type TEXT NOT NULL,
                    input_checksum TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result_ref TEXT,
                    attempt_id TEXT,
                    fencing_generation INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(execution_id, operation_key),
                    FOREIGN KEY(execution_id) REFERENCES executions(execution_id)
                );
                CREATE TABLE IF NOT EXISTS approval_requests (
                    approval_id TEXT PRIMARY KEY,
                    execution_id TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    checkpoint_generation INTEGER NOT NULL,
                    workflow_id TEXT NOT NULL,
                    workflow_version TEXT NOT NULL,
                    state_schema_version TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    action_description TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    requested_action_json TEXT NOT NULL,
                    inputs_json TEXT NOT NULL,
                    assumptions_json TEXT NOT NULL,
                    resources_json TEXT NOT NULL,
                    risks_json TEXT NOT NULL,
                    input_checksum TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    requested_by TEXT,
                    resume_id TEXT,
                    approved_at TEXT,
                    FOREIGN KEY(execution_id) REFERENCES executions(execution_id)
                );
                CREATE TABLE IF NOT EXISTS approval_decisions (
                    decision_id TEXT PRIMARY KEY,
                    approval_id TEXT NOT NULL,
                    execution_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    payload_checksum TEXT NOT NULL,
                    decided_at TEXT NOT NULL,
                    UNIQUE(approval_id, idempotency_key),
                    FOREIGN KEY(approval_id) REFERENCES approval_requests(approval_id),
                    FOREIGN KEY(execution_id) REFERENCES executions(execution_id)
                );
                """
            )
            self._add_column_if_missing(connection, "executions", "workflow_id", "TEXT")
            self._add_column_if_missing(connection, "executions", "workflow_version", "TEXT")
            self._add_column_if_missing(connection, "executions", "state_schema_version", "TEXT")
            self._add_column_if_missing(connection, "executions", "thread_id", "TEXT")
            self._add_column_if_missing(connection, "executions", "resume_fencing_generation", "INTEGER")

            checkpoint_columns = {
                "application_checkpoint_id": "TEXT",
                "parent_checkpoint_id": "TEXT",
                "workflow_id": "TEXT",
                "workflow_version": "TEXT",
                "state_schema_version": "TEXT",
                "checkpoint_status": "TEXT",
                "resume_eligible": "INTEGER",
                "checkpoint_generation": "INTEGER",
            }
            for name, column_type in checkpoint_columns.items():
                self._add_column_if_missing(connection, "checkpoints", name, column_type)

            self._add_column_if_missing(connection, "resume_requests", "lease_token", "TEXT")
            self._add_column_if_missing(connection, "resume_requests", "fencing_generation", "INTEGER")
            self._add_column_if_missing(connection, "resume_requests", "attempt_number", "INTEGER")
            self._add_column_if_missing(connection, "resume_requests", "approval_id", "TEXT")
            self._add_column_if_missing(connection, "resume_requests", "action_checksum", "TEXT")
            self._add_column_if_missing(connection, "external_operations", "attempt_id", "TEXT")
            self._add_column_if_missing(connection, "external_operations", "fencing_generation", "INTEGER")
            self._add_column_if_missing(connection, "approval_requests", "resume_id", "TEXT")
            self._add_column_if_missing(connection, "approval_requests", "approved_at", "TEXT")
            self._add_column_if_missing(connection, "approval_requests", "integrity_version", "INTEGER NOT NULL DEFAULT 0")
            self._add_column_if_missing(connection, "approval_decisions", "payload_checksum", "TEXT")

            connection.executescript(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS ux_checkpoints_application_id
                ON checkpoints(application_checkpoint_id)
                WHERE application_checkpoint_id IS NOT NULL;
                CREATE INDEX IF NOT EXISTS ix_checkpoints_execution
                ON checkpoints(execution_id, checkpoint_id);
                CREATE INDEX IF NOT EXISTS ix_checkpoints_execution_created
                ON checkpoints(execution_id, created_at);
                CREATE INDEX IF NOT EXISTS ix_resume_execution
                ON resume_requests(execution_id, idempotency_key);
                CREATE INDEX IF NOT EXISTS ix_external_execution
                ON external_operations(execution_id, operation_key);
                CREATE INDEX IF NOT EXISTS ix_resume_leases_expiry
                ON resume_leases(expires_at, status);
                CREATE INDEX IF NOT EXISTS ix_checkpoints_generation
                ON checkpoints(execution_id, checkpoint_generation);
                CREATE INDEX IF NOT EXISTS ix_approval_execution
                ON approval_requests(execution_id, created_at);
                CREATE INDEX IF NOT EXISTS ix_approval_status
                ON approval_requests(status, expires_at);
                CREATE INDEX IF NOT EXISTS ix_approval_decision
                ON approval_decisions(approval_id, decided_at);
                """
            )
            # Old approvals were checksummed with a narrower payload. Preserve their rows,
            # but fail closed instead of interpreting them under the expanded checksum.
            connection.execute(
                "UPDATE approval_requests SET status = ? WHERE integrity_version = 0 AND status IN ('pending', 'approved', 'executing')",
                (ApprovalStatus.RECONCILIATION_REQUIRED.value,),
            )
            legacy_executions = connection.execute(
                "SELECT execution_id, status, state_json FROM executions WHERE status IN (?, ?) AND execution_id IN (SELECT execution_id FROM approval_requests WHERE integrity_version = 0 AND status = ?)",
                (ExecutionStatus.WAITING_FOR_APPROVAL.value, ExecutionStatus.RUNNING.value, ApprovalStatus.RECONCILIATION_REQUIRED.value),
            ).fetchall()
            for execution in legacy_executions:
                legacy_state = EngineeringExecutionState.model_validate_json(execution["state_json"])
                legacy_state.status = ExecutionStatus.RECONCILIATION_REQUIRED
                legacy_state.timestamps["updated"] = datetime.now(timezone.utc)
                connection.execute(
                    "UPDATE executions SET status = ?, state_json = ?, updated_at = ?, resume_fencing_generation = COALESCE(resume_fencing_generation, 0) + 1 WHERE execution_id = ? AND status = ?",
                    (ExecutionStatus.RECONCILIATION_REQUIRED.value, legacy_state.model_dump_json(), datetime.now(timezone.utc).isoformat(), execution["execution_id"], execution["status"]),
                )
            connection.execute(
                "UPDATE resume_requests SET approval_id = (SELECT approval_id FROM approval_requests a WHERE a.resume_id = resume_requests.resume_id), status = ?, outcome_json = ?, updated_at = ? WHERE resume_id IN (SELECT resume_id FROM approval_requests WHERE integrity_version = 0 AND status = ? AND resume_id IS NOT NULL) AND status IN ('requested', 'running')",
                (ResumeStatus.UNKNOWN.value, json.dumps({"safe_error_code": "legacy_approval_requires_review", "automatic_retry": False}), datetime.now(timezone.utc).isoformat(), ApprovalStatus.RECONCILIATION_REQUIRED.value),
            )
            connection.execute(
                "UPDATE resume_leases SET status = ?, heartbeat_at = ? WHERE resume_id IN (SELECT resume_id FROM approval_requests WHERE integrity_version = 0 AND status = ? AND resume_id IS NOT NULL) AND status = ?",
                (ResumeLeaseStatus.EXPIRED.value, datetime.now(timezone.utc).isoformat(), ApprovalStatus.RECONCILIATION_REQUIRED.value, ResumeLeaseStatus.ACTIVE.value),
            )
            connection.execute(
                "UPDATE checkpoints SET checkpoint_status = ?, resume_eligible = 0 WHERE EXISTS (SELECT 1 FROM approval_requests a WHERE a.integrity_version = 0 AND a.status = ? AND a.execution_id = checkpoints.execution_id AND a.checkpoint_id = checkpoints.application_checkpoint_id)",
                (CheckpointStatus.NON_RESUMABLE.value, ApprovalStatus.RECONCILIATION_REQUIRED.value),
            )
            connection.commit()

    @staticmethod
    def _add_column_if_missing(
        connection: sqlite3.Connection,
        table: str,
        column: str,
        column_type: str,
    ) -> None:
        columns = {
            row["name"]
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {column_type}"
            )

    @staticmethod
    def _utc_now_text() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _normalize_state(state: EngineeringExecutionState) -> EngineeringExecutionState:
        state.thread_id = state.thread_id or state.execution_id
        state.workflow_id = state.workflow_id or WORKFLOW_ID
        state.workflow_version = state.workflow_version or WORKFLOW_VERSION
        state.state_schema_version = state.state_schema_version or STATE_SCHEMA_VERSION
        state.timestamps["updated"] = datetime.now(timezone.utc)
        state.timestamps.setdefault("created", datetime.now(timezone.utc))
        return state

    def save(
        self,
        state: EngineeringExecutionState,
        lease_token: str | None = None,
        fencing_generation: int | None = None,
    ) -> None:
        state = self._normalize_state(state)
        payload = state.model_dump_json()
        updated_at = state.timestamps["updated"].isoformat()
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                if lease_token is not None and fencing_generation is not None:
                    execution_row = connection.execute(
                        "SELECT status, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                        (state.execution_id,),
                    ).fetchone()
                    lease_row = connection.execute(
                        """
                        SELECT status FROM resume_leases
                        WHERE execution_id = ? AND lease_token = ?
                          AND fencing_generation = ?
                        """,
                        (state.execution_id, lease_token, fencing_generation),
                    ).fetchone()
                    if (
                        execution_row is None
                        or execution_row["status"] in {"cancelled", "failed"}
                        or int(execution_row["fencing"] or 0) != fencing_generation
                        or lease_row is None
                        or lease_row["status"] != "active"
                    ):
                        raise ResumeLeaseConflictError("Stale resume ownership rejected execution update.")
                connection.execute(
                    """
                    INSERT INTO executions (
                        execution_id, status, state_json, updated_at,
                        workflow_id, workflow_version, state_schema_version, thread_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(execution_id) DO UPDATE SET
                        status = excluded.status,
                        state_json = excluded.state_json,
                        updated_at = excluded.updated_at,
                        workflow_id = excluded.workflow_id,
                        workflow_version = excluded.workflow_version,
                        state_schema_version = excluded.state_schema_version,
                        thread_id = excluded.thread_id
                    """,
                    (
                        state.execution_id,
                        state.status.value,
                        payload,
                        updated_at,
                        state.workflow_id,
                        state.workflow_version,
                        state.state_schema_version,
                        state.thread_id,
                    ),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    def fail_workflow(
        self,
        state: EngineeringExecutionState,
        *,
        category: str,
        safe_description: str,
        lease_token: str | None = None,
        fencing_generation: int | None = None,
        requirements_readiness: RequirementsReadiness | None = None,
        agent_results: list[AgentResult] | None = None,
        agent_tasks: list[Any] | None = None,
    ) -> EngineeringExecutionState:
        """Persist a workflow failure without overwriting a concurrent terminal state."""
        now = datetime.now(timezone.utc)
        terminal_statuses = {
            ExecutionStatus.COMPLETED.value,
            ExecutionStatus.FAILED.value,
            ExecutionStatus.CANCELLED.value,
            ExecutionStatus.RECONCILIATION_REQUIRED.value,
        }
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT status, state_json, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                    (state.execution_id,),
                ).fetchone()
                current = (
                    EngineeringExecutionState.model_validate_json(row["state_json"])
                    if row is not None
                    else state.model_copy(deep=True)
                )
                if row is not None and row["status"] in terminal_statuses:
                    connection.commit()
                    return current

                for error in state.errors:
                    if error not in current.errors:
                        current.errors.append(error)

                # Persist only the structured requirements outcome supplied by the failing node;
                # retain the transactional terminal-state and lease fencing checks above.
                if requirements_readiness is not None:
                    current.requirements_readiness = requirements_readiness
                if agent_results is not None:
                    current.agent_results = agent_results
                if agent_tasks is not None:
                    current.agent_tasks = agent_tasks

                if lease_token is not None and fencing_generation is not None:
                    lease = connection.execute(
                        "SELECT status, expires_at FROM resume_leases WHERE execution_id = ? AND lease_token = ? AND fencing_generation = ?",
                        (state.execution_id, lease_token, fencing_generation),
                    ).fetchone()
                    try:
                        lease_is_live = (
                            lease is not None
                            and lease["status"] == ResumeLeaseStatus.ACTIVE.value
                            and datetime.fromisoformat(lease["expires_at"]) > now
                        )
                    except (TypeError, ValueError):
                        lease_is_live = False
                    if row is None or int(row["fencing"] or 0) != fencing_generation or not lease_is_live:
                        raise ResumeLeaseConflictError("Stale resume ownership rejected workflow failure update.")
                elif row is not None and int(row["fencing"] or 0) > 0:
                    raise ResumeLeaseConflictError("Fenced execution cannot be failed by an unfenced workflow worker.")

                current.status = ExecutionStatus.FAILED
                current.timestamps["updated"] = now
                current.timestamps["completed"] = now
                current.errors.append({
                    "category": category,
                    "error_code": "requirements_workflow_failed",
                    "message": safe_description,
                })
                current.trace.append({
                    "node": "requirements_workflow.failed",
                    "timestamp": now.isoformat(),
                    "category": category,
                })
                current.final_result = {
                    "status": ExecutionStatus.FAILED.value,
                    "original_user_request": current.user_request,
                    "requirements_extraction": (
                        current.requirements_extraction.model_dump(mode="json")
                        if current.requirements_extraction is not None else None
                    ),
                    "completeness_review": (
                        current.completeness_review.model_dump(mode="json")
                        if current.completeness_review is not None else None
                    ),
                    "completeness_status": "not_assessed",
                    "requirements_readiness": (
                        current.requirements_readiness.value if current.requirements_readiness else None
                    ),
                    "agent_results": [item.model_dump(mode="json") for item in current.agent_results],
                    "agent_tasks": [item.model_dump(mode="json") for item in current.agent_tasks],
                    "summary": safe_description,
                    "error": {"category": category, "error_code": "requirements_workflow_failed"},
                }
                current = self._normalize_state(current)
                if row is None:
                    connection.execute(
                        """
                        INSERT INTO executions (
                            execution_id, status, state_json, updated_at,
                            workflow_id, workflow_version, state_schema_version, thread_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            current.execution_id, current.status.value, current.model_dump_json(),
                            current.timestamps["updated"].isoformat(), current.workflow_id,
                            current.workflow_version, current.state_schema_version, current.thread_id,
                        ),
                    )
                else:
                    updated = connection.execute(
                        """
                        UPDATE executions
                        SET status = ?, state_json = ?, updated_at = ?
                        WHERE execution_id = ? AND status = ?
                          AND COALESCE(resume_fencing_generation, 0) = ?
                        """,
                        (
                            current.status.value, current.model_dump_json(),
                            current.timestamps["updated"].isoformat(), state.execution_id,
                            row["status"], int(row["fencing"] or 0),
                        ),
                    ).rowcount
                    if updated != 1:
                        raise ResumeLeaseConflictError("Execution changed before workflow failure could be persisted.")
                connection.commit()
                return current
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    def checkpoint(
        self,
        state: EngineeringExecutionState,
        node_name: str,
        lease_token: str | None = None,
        fencing_generation: int | None = None,
    ) -> None:
        record = self.create_checkpoint(
            state,
            node_name,
            lease_token,
            fencing_generation,
        )
        return None

    def create_checkpoint(
        self,
        state: EngineeringExecutionState,
        node_name: str,
        lease_token: str | None = None,
        fencing_generation: int | None = None,
    ) -> CheckpointRecord:
        state = self._normalize_state(state)
        application_checkpoint_id = str(uuid4())
        created_at = datetime.now(timezone.utc)
        terminal_statuses = {"completed", "failed", "cancelled"}
        supported_boundaries = {"coordinator", "validate"}
        resume_eligible = (
            node_name in supported_boundaries
            and state.status.value not in terminal_statuses
        )
        checkpoint_status = (
            CheckpointStatus.AVAILABLE
            if resume_eligible
            else CheckpointStatus.NON_RESUMABLE
        )

        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                if lease_token is not None and fencing_generation is not None:
                    execution_row = connection.execute(
                        "SELECT status, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                        (state.execution_id,),
                    ).fetchone()
                    lease_row = connection.execute(
                        """
                        SELECT status, expires_at
                        FROM resume_leases
                        WHERE execution_id = ? AND lease_token = ?
                          AND fencing_generation = ?
                        """,
                        (state.execution_id, lease_token, fencing_generation),
                    ).fetchone()
                    if (
                        execution_row is None
                        or execution_row["status"] in {"cancelled", "failed"}
                        or int(execution_row["fencing"] or 0) != fencing_generation
                        or lease_row is None
                        or lease_row["status"] != "active"
                    ):
                        raise ResumeLeaseConflictError("Stale resume ownership rejected checkpoint commit.")
                    try:
                        lease_expired = datetime.fromisoformat(lease_row["expires_at"]) <= datetime.now(timezone.utc)
                    except (TypeError, ValueError):
                        lease_expired = True
                    if lease_expired:
                        raise ResumeLeaseConflictError("Resume lease expired; checkpoint commit rejected.")
                connection.execute(
                    """
                    INSERT INTO executions (
                        execution_id, status, state_json, updated_at,
                        workflow_id, workflow_version, state_schema_version, thread_id
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(execution_id) DO UPDATE SET
                        status = excluded.status,
                        state_json = excluded.state_json,
                        updated_at = excluded.updated_at,
                        workflow_id = excluded.workflow_id,
                        workflow_version = excluded.workflow_version,
                        state_schema_version = excluded.state_schema_version,
                        thread_id = excluded.thread_id
                    """,
                    (
                        state.execution_id,
                        state.status.value,
                        state.model_dump_json(),
                        state.timestamps["updated"].isoformat(),
                        state.workflow_id,
                        state.workflow_version,
                        state.state_schema_version,
                        state.thread_id,
                    ),
                )
                parent_row = connection.execute(
                    """
                    SELECT application_checkpoint_id
                    FROM checkpoints
                    WHERE execution_id = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (state.execution_id,),
                ).fetchone()
                parent_checkpoint_id = (
                    parent_row["application_checkpoint_id"]
                    if parent_row and parent_row["application_checkpoint_id"]
                    else None
                )
                generation_row = connection.execute(
                    """
                    SELECT COALESCE(MAX(checkpoint_generation), 0) AS generation
                    FROM checkpoints
                    WHERE execution_id = ?
                    """,
                    (state.execution_id,),
                ).fetchone()
                checkpoint_generation = int(generation_row["generation"] or 0) + 1
                cursor = connection.execute(
                    """
                    INSERT INTO checkpoints (
                        execution_id, node_name, state_json, created_at,
                        application_checkpoint_id, parent_checkpoint_id,
                        workflow_id, workflow_version, state_schema_version,
                        checkpoint_status, resume_eligible, checkpoint_generation
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        state.execution_id,
                        node_name,
                        state.model_dump_json(),
                        created_at.isoformat(),
                        application_checkpoint_id,
                        parent_checkpoint_id,
                        state.workflow_id,
                        state.workflow_version,
                        state.state_schema_version,
                        checkpoint_status.value,
                        1 if resume_eligible else 0,
                        checkpoint_generation,
                    ),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

        return CheckpointRecord(
            checkpoint_id=application_checkpoint_id,
            execution_id=state.execution_id,
            checkpoint_generation=checkpoint_generation,
            parent_checkpoint_id=parent_checkpoint_id,
            node_name=node_name,
            workflow_id=state.workflow_id,
            workflow_version=state.workflow_version,
            state_schema_version=state.state_schema_version,
            status=checkpoint_status,
            resume_eligible=resume_eligible,
            created_at=created_at,
        )

    def get(self, execution_id: str) -> EngineeringExecutionState | None:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT state_json FROM executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
        if row is None:
            return None
        return EngineeringExecutionState.model_validate_json(row["state_json"])

    def get_checkpoint(self, execution_id: str, checkpoint_id: str) -> CheckpointRecord | None:
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT checkpoint_id, application_checkpoint_id, execution_id,
                       parent_checkpoint_id, node_name, state_json, created_at,
                       workflow_id, workflow_version, state_schema_version,
                       checkpoint_status, resume_eligible, checkpoint_generation
                FROM checkpoints
                WHERE execution_id = ?
                ORDER BY checkpoint_id
                """,
                (execution_id,),
            ).fetchall()
        for row in rows:
            record = self._checkpoint_record_from_row(row)
            if record.checkpoint_id == checkpoint_id:
                return record
        return None

    def list_checkpoints(self, execution_id: str) -> list[CheckpointRecord]:
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT checkpoint_id, application_checkpoint_id, execution_id,
                       parent_checkpoint_id, node_name, state_json, created_at,
                       workflow_id, workflow_version, state_schema_version,
                       checkpoint_status, resume_eligible, checkpoint_generation
                FROM checkpoints
                WHERE execution_id = ?
                ORDER BY checkpoint_id
                """,
                (execution_id,),
            ).fetchall()
        return [self._checkpoint_record_from_row(row) for row in rows]

    @staticmethod
    def _checkpoint_record_from_row(row: sqlite3.Row) -> CheckpointRecord:
        application_id = row["application_checkpoint_id"]
        checkpoint_id = application_id or f"legacy-{row['checkpoint_id']}"
        is_legacy = application_id is None
        status_value = row["checkpoint_status"]
        if is_legacy:
            status = CheckpointStatus.NON_RESUMABLE
            resume_eligible = False
            workflow_id = WORKFLOW_ID
            workflow_version = None
            state_schema_version = None
        else:
            try:
                status = CheckpointStatus(status_value)
            except (TypeError, ValueError):
                status = CheckpointStatus.NON_RESUMABLE
            resume_eligible = bool(row["resume_eligible"])
            workflow_id = row["workflow_id"] or WORKFLOW_ID
            workflow_version = row["workflow_version"]
            state_schema_version = row["state_schema_version"]

        if workflow_version is None:
            workflow_version = "unknown"
        if state_schema_version is None:
            state_schema_version = "unknown"

        try:
            created_at = datetime.fromisoformat(row["created_at"])
        except (TypeError, ValueError):
            created_at = datetime.now(timezone.utc)

        return CheckpointRecord(
            checkpoint_id=checkpoint_id,
            execution_id=row["execution_id"],
            checkpoint_generation=int(row["checkpoint_generation"] or 0) if "checkpoint_generation" in row.keys() else 0,
            parent_checkpoint_id=row["parent_checkpoint_id"],
            node_name=row["node_name"],
            workflow_id=workflow_id,
            workflow_version=workflow_version,
            state_schema_version=state_schema_version,
            status=status,
            resume_eligible=resume_eligible,
            created_at=created_at,
        )

    def get_checkpoint_state(self, execution_id: str, checkpoint_id: str) -> EngineeringExecutionState | None:
        record = self.get_checkpoint(execution_id, checkpoint_id)
        if record is None:
            return None
        with self._lock, closing(self._connect()) as connection:
            if checkpoint_id.startswith("legacy-"):
                numeric_id = checkpoint_id.removeprefix("legacy-")
                row = connection.execute(
                    "SELECT state_json FROM checkpoints WHERE checkpoint_id = ? AND execution_id = ?",
                    (numeric_id, execution_id),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT state_json
                    FROM checkpoints
                    WHERE application_checkpoint_id = ? AND execution_id = ?
                    """,
                    (checkpoint_id, execution_id),
                ).fetchone()
        if row is None:
            return None
        return EngineeringExecutionState.model_validate_json(row["state_json"])

    def mark_checkpoint_status(
        self,
        execution_id: str,
        checkpoint_id: str,
        status: CheckpointStatus,
        resume_eligible: bool,
        lease_token: str | None = None,
        fencing_generation: int | None = None,
    ) -> None:
        if checkpoint_id.startswith("legacy-"):
            return
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                if lease_token is not None and fencing_generation is not None:
                    execution_row = connection.execute(
                        "SELECT status, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                        (execution_id,),
                    ).fetchone()
                    lease_row = connection.execute(
                        """
                        SELECT status FROM resume_leases
                        WHERE execution_id = ? AND lease_token = ?
                          AND fencing_generation = ?
                        """,
                        (execution_id, lease_token, fencing_generation),
                    ).fetchone()
                    if (
                        execution_row is None
                        or execution_row["status"] in {"cancelled", "failed"}
                        or int(execution_row["fencing"] or 0) != fencing_generation
                        or lease_row is None
                        or lease_row["status"] != "active"
                    ):
                        raise ResumeLeaseConflictError("Stale resume ownership rejected checkpoint status update.")
                connection.execute(
                    """
                    UPDATE checkpoints
                    SET checkpoint_status = ?, resume_eligible = ?
                    WHERE execution_id = ? AND application_checkpoint_id = ?
                    """,
                    (status.value, 1 if resume_eligible else 0, execution_id, checkpoint_id),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    def invalidate_resume_eligibility(self, execution_id: str) -> None:
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute(
                    """
                    UPDATE checkpoints
                    SET checkpoint_status = CASE
                            WHEN resume_eligible = 1 THEN ?
                            ELSE checkpoint_status
                        END,
                        resume_eligible = 0
                    WHERE execution_id = ?
                    """,
                    (CheckpointStatus.NON_RESUMABLE.value, execution_id),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    def get_resume_request(
        self,
        execution_id: str,
        idempotency_key: str,
    ) -> ResumeRequestRecord | None:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT resume_id, execution_id, checkpoint_id, idempotency_key,
                           request_checksum, status, outcome_json, lease_token,
                           COALESCE(fencing_generation, 0) AS fencing_generation,
                           COALESCE(attempt_number, 1) AS attempt_number,
                           created_at, updated_at
                FROM resume_requests
                WHERE execution_id = ? AND idempotency_key = ?
                """,
                (execution_id, idempotency_key),
            ).fetchone()
        if row is None:
            return None
        return self._resume_record_from_row(row)

    def claim_resume_legacy(
        self,
        execution_id: str,
        checkpoint_id: str,
        idempotency_key: str,
        request_checksum: str,
    ) -> tuple[ResumeRequestRecord, bool]:
        now = datetime.now(timezone.utc)
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = connection.execute(
                    """
                    SELECT resume_id, execution_id, checkpoint_id, idempotency_key,
                           request_checksum, status, outcome_json, created_at, updated_at
                    FROM resume_requests
                    WHERE execution_id = ? AND idempotency_key = ?
                    """,
                    (execution_id, idempotency_key),
                ).fetchone()
                if existing:
                    record = self._resume_record_from_row(existing)
                    if record.checkpoint_id != checkpoint_id or record.request_checksum != request_checksum:
                        raise IdempotencyConflictError(
                            "The idempotency key is already associated with a different resume request."
                        )
                    connection.commit()
                    return record, False

                resume_id = str(uuid4())
                connection.execute(
                    """
                    INSERT INTO resume_requests (
                        resume_id, execution_id, checkpoint_id, idempotency_key,
                        request_checksum, status, outcome_json, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resume_id,
                        execution_id,
                        checkpoint_id,
                        idempotency_key,
                        request_checksum,
                        ResumeStatus.REQUESTED.value,
                        "{}",
                        now.isoformat(),
                        now.isoformat(),
                    ),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

        return ResumeRequestRecord(
            resume_id=resume_id,
            execution_id=execution_id,
            checkpoint_id=checkpoint_id,
            idempotency_key=idempotency_key,
            request_checksum=request_checksum,
            status=ResumeStatus.REQUESTED,
            outcome={},
            created_at=now,
            updated_at=now,
        ), True

    def claim_resume(
        self,
        execution_id: str,
        checkpoint_id: str,
        idempotency_key: str,
        request_checksum: str,
        lease_seconds: int = 300,
    ) -> tuple[ResumeRequestRecord, bool]:
        now = datetime.now(timezone.utc)
        now_text = now.isoformat()
        expires_text = (now + timedelta(seconds=lease_seconds)).isoformat()
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")

                execution_row = connection.execute(
                    """
                    SELECT status, COALESCE(resume_fencing_generation, 0) AS fencing
                    FROM executions
                    WHERE execution_id = ?
                    """,
                    (execution_id,),
                ).fetchone()
                if execution_row is None:
                    raise LookupError("Execution not found.")
                if execution_row["status"] in {"completed", "failed", "cancelled"}:
                    raise TerminalExecutionError("Terminal or cancelled executions cannot resume.")

                checkpoint_row = connection.execute(
                    """
                    SELECT application_checkpoint_id, checkpoint_status, resume_eligible,
                           workflow_id, workflow_version, state_schema_version
                    FROM checkpoints
                    WHERE execution_id = ? AND application_checkpoint_id = ?
                    """,
                    (execution_id, checkpoint_id),
                ).fetchone()
                if checkpoint_row is None:
                    raise ForeignCheckpointError("Checkpoint is unknown or belongs to another execution.")
                if not bool(checkpoint_row["resume_eligible"]) or checkpoint_row["checkpoint_status"] != "available":
                    raise IdempotencyConflictError("Checkpoint is not resumable.")

                latest_row = connection.execute(
                    """
                    SELECT application_checkpoint_id
                    FROM checkpoints
                    WHERE execution_id = ? AND application_checkpoint_id IS NOT NULL
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (execution_id,),
                ).fetchone()
                if latest_row is None or latest_row["application_checkpoint_id"] != checkpoint_id:
                    raise StaleCheckpointError("The requested checkpoint is no longer the latest permitted checkpoint.")

                existing = connection.execute(
                    """
                    SELECT resume_id, execution_id, checkpoint_id, idempotency_key,
                           request_checksum, status, outcome_json, lease_token,
                           COALESCE(fencing_generation, 0) AS fencing_generation,
                           COALESCE(attempt_number, 1) AS attempt_number,
                           created_at, updated_at
                    FROM resume_requests
                    WHERE execution_id = ? AND idempotency_key = ?
                    """,
                    (execution_id, idempotency_key),
                ).fetchone()
                if existing:
                    record = self._resume_record_from_row(existing)
                    if record.checkpoint_id != checkpoint_id or record.request_checksum != request_checksum:
                        raise IdempotencyConflictError(
                            "The idempotency key is already associated with a different resume request."
                        )
                    connection.commit()
                    return record, False

                active_lease = connection.execute(
                    """
                    SELECT resume_id, lease_token, fencing_generation, expires_at, status
                    FROM resume_leases
                    WHERE execution_id = ?
                    """,
                    (execution_id,),
                ).fetchone()
                if active_lease:
                    try:
                        expires_at = datetime.fromisoformat(active_lease["expires_at"])
                    except (TypeError, ValueError):
                        expires_at = now
                    if active_lease["status"] == "active" and expires_at > now:
                        raise ActiveResumeConflictError("Another resume operation owns this execution.")

                    connection.execute(
                        """
                        UPDATE resume_requests
                        SET status = ?, updated_at = ?, outcome_json = ?
                        WHERE resume_id = ?
                        """,
                        (
                            ResumeStatus.EXPIRED.value,
                            now_text,
                            json.dumps({"safe_error_code": "lease_expired", "safe_description": "Resume ownership expired."}),
                            active_lease["resume_id"],
                        ),
                    )
                    connection.execute(
                        """
                        UPDATE resume_leases
                        SET status = ?, heartbeat_at = ?
                        WHERE execution_id = ?
                        """,
                        (ResumeLeaseStatus.EXPIRED.value, now_text, execution_id),
                    )

                fencing = int(execution_row["fencing"]) + 1
                resume_id = str(uuid4())
                lease_token = str(uuid4())
                attempt_number = 1
                previous_attempt = connection.execute(
                    """
                    SELECT COALESCE(MAX(attempt_number), 0) AS attempt
                    FROM resume_requests
                    WHERE execution_id = ?
                    """,
                    (execution_id,),
                ).fetchone()
                attempt_number = int(previous_attempt["attempt"] or 0) + 1

                connection.execute(
                    """
                    UPDATE executions
                    SET resume_fencing_generation = ?
                    WHERE execution_id = ?
                    """,
                    (fencing, execution_id),
                )
                connection.execute(
                    """
                    INSERT INTO resume_requests (
                        resume_id, execution_id, checkpoint_id, idempotency_key,
                        request_checksum, status, outcome_json, lease_token,
                        fencing_generation, attempt_number, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resume_id,
                        execution_id,
                        checkpoint_id,
                        idempotency_key,
                        request_checksum,
                        ResumeStatus.REQUESTED.value,
                        "{}",
                        lease_token,
                        fencing,
                        attempt_number,
                        now_text,
                        now_text,
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO resume_leases (
                        execution_id, resume_id, lease_token, fencing_generation,
                        expires_at, claimed_at, heartbeat_at, attempt_number, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(execution_id) DO UPDATE SET
                        resume_id = excluded.resume_id,
                        lease_token = excluded.lease_token,
                        fencing_generation = excluded.fencing_generation,
                        expires_at = excluded.expires_at,
                        claimed_at = excluded.claimed_at,
                        heartbeat_at = excluded.heartbeat_at,
                        attempt_number = excluded.attempt_number,
                        status = excluded.status
                    """,
                    (
                        execution_id,
                        resume_id,
                        lease_token,
                        fencing,
                        expires_text,
                        now_text,
                        now_text,
                        attempt_number,
                        ResumeLeaseStatus.ACTIVE.value,
                    ),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

        record = ResumeRequestRecord(
            resume_id=resume_id,
            execution_id=execution_id,
            checkpoint_id=checkpoint_id,
            idempotency_key=idempotency_key,
            request_checksum=request_checksum,
            status=ResumeStatus.REQUESTED,
            outcome={},
            lease_token=lease_token,
            fencing_generation=fencing,
            attempt_number=attempt_number,
            created_at=now,
            updated_at=now,
        )
        return record, True

    def get_resume_history(self, execution_id: str) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT resume_id, checkpoint_id, idempotency_key, status, outcome_json,
                       fencing_generation, attempt_number, created_at, updated_at
                FROM resume_requests
                WHERE execution_id = ?
                ORDER BY created_at, attempt_number
                """,
                (execution_id,),
            ).fetchall()
        return [
            {
                "resume_id": row["resume_id"],
                "checkpoint_id": row["checkpoint_id"],
                "status": row["status"],
                "fencing_generation": row["fencing_generation"],
                "attempt_number": row["attempt_number"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "safe_outcome": row["outcome_json"],
            }
            for row in rows
        ]

    def get_active_lease(self, execution_id: str) -> ResumeLease | None:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT execution_id, resume_id, lease_token, fencing_generation,
                       expires_at, claimed_at, heartbeat_at, attempt_number, status
                FROM resume_leases
                WHERE execution_id = ?
                """,
                (execution_id,),
            ).fetchone()
        if row is None:
            return None
        return ResumeLease(
            execution_id=row["execution_id"],
            resume_id=row["resume_id"],
            lease_token=row["lease_token"],
            fencing_generation=int(row["fencing_generation"]),
            expires_at=datetime.fromisoformat(row["expires_at"]),
            claimed_at=datetime.fromisoformat(row["claimed_at"]),
            heartbeat_at=datetime.fromisoformat(row["heartbeat_at"]),
            attempt_number=int(row["attempt_number"]),
            status=ResumeLeaseStatus(row["status"]),
        )

    def heartbeat_resume(
        self,
        execution_id: str,
        lease_token: str,
        fencing_generation: int,
        lease_seconds: int = 300,
    ) -> bool:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=lease_seconds)
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    SELECT status, expires_at
                    FROM resume_leases
                    WHERE execution_id = ? AND lease_token = ?
                      AND fencing_generation = ?
                    """,
                    (execution_id, lease_token, fencing_generation),
                ).fetchone()
                if row is None:
                    return False
                try:
                    expires_at = datetime.fromisoformat(row["expires_at"])
                except (TypeError, ValueError):
                    expires_at = now
                if row["status"] != "active" or expires_at <= now:
                    return False
                connection.execute(
                    """
                    UPDATE resume_leases
                    SET heartbeat_at = ?, expires_at = ?
                    WHERE execution_id = ? AND lease_token = ?
                      AND fencing_generation = ?
                    """,
                    (now.isoformat(), expires.isoformat(), execution_id, lease_token, fencing_generation),
                )
                connection.commit()
                return True
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    def verify_resume_ownership(
        self,
        execution_id: str,
        checkpoint_id: str,
        lease_token: str,
        fencing_generation: int,
        allow_newer_checkpoint: bool = False,
    ) -> bool:
        now = datetime.now(timezone.utc)
        with self._lock, closing(self._connect()) as connection:
            execution_row = connection.execute(
                "SELECT status, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
            lease_row = connection.execute(
                """
                SELECT status, expires_at
                FROM resume_leases
                WHERE execution_id = ? AND lease_token = ?
                  AND fencing_generation = ?
                """,
                (execution_id, lease_token, fencing_generation),
            ).fetchone()
            checkpoint_row = connection.execute(
                """
                SELECT application_checkpoint_id
                FROM checkpoints
                WHERE execution_id = ? AND application_checkpoint_id = ?
                ORDER BY checkpoint_id DESC
                LIMIT 1
                """,
                (execution_id, checkpoint_id),
            ).fetchone()
            latest_row = connection.execute(
                """
                SELECT application_checkpoint_id
                FROM checkpoints
                WHERE execution_id = ? AND application_checkpoint_id IS NOT NULL
                ORDER BY checkpoint_id DESC
                LIMIT 1
                """,
                (execution_id,),
            ).fetchone()
        if execution_row is None or execution_row["status"] in {"failed", "cancelled"}:
            return False
        if int(execution_row["fencing"] or 0) != fencing_generation:
            return False
        if lease_row is None or lease_row["status"] != "active":
            return False
        try:
            if datetime.fromisoformat(lease_row["expires_at"]) <= now:
                return False
        except (TypeError, ValueError):
            return False
        if checkpoint_row is None:
            return False
        if not allow_newer_checkpoint and (
            latest_row is None or latest_row["application_checkpoint_id"] != checkpoint_id
        ):
            return False
        return True

    def reconcile_expired_resume_leases(self) -> int:
        now = datetime.now(timezone.utc)
        reconciled = 0
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                rows = connection.execute(
                    "SELECT execution_id, resume_id, lease_token, fencing_generation FROM resume_leases WHERE status = 'active'"
                ).fetchall()
                for row in rows:
                    lease_row = connection.execute(
                            "SELECT expires_at FROM resume_leases WHERE execution_id = ? AND resume_id = ? AND lease_token = ? AND fencing_generation = ? AND status = 'active'",
                        (row["execution_id"], row["resume_id"], row["lease_token"], row["fencing_generation"]),
                    ).fetchone()
                    try:
                        expired = datetime.fromisoformat(lease_row["expires_at"]) <= now
                    except (TypeError, ValueError):
                        expired = True
                    if expired:
                        connection.execute(
                            "UPDATE resume_leases SET status = 'expired', heartbeat_at = ? WHERE execution_id = ? AND resume_id = ? AND lease_token = ? AND fencing_generation = ? AND status = 'active'",
                            (now.isoformat(), row["execution_id"], row["resume_id"], row["lease_token"], row["fencing_generation"]),
                        )
                        request_row = connection.execute("SELECT approval_id FROM resume_requests WHERE resume_id = ?", (row["resume_id"],)).fetchone()
                        approved_resume = request_row is not None and request_row["approval_id"] is not None
                        connection.execute(
                            """
                            UPDATE resume_requests
                            SET status = ?, outcome_json = ?, updated_at = ?
                            WHERE resume_id = ? AND status IN ('requested', 'running')
                            """,
                            (
                                ResumeStatus.UNKNOWN.value if approved_resume else ResumeStatus.INTERRUPTED.value,
                                json.dumps({
                                    "safe_error_code": "approved_action_outcome_unknown" if approved_resume else "resume_interrupted",
                                    "automatic_retry": False if approved_resume else None,
                                }),
                                now.isoformat(),
                                row["resume_id"],
                            ),
                        )
                        if approved_resume:
                            connection.execute("UPDATE approval_requests SET status = ? WHERE approval_id = ? AND status = ? AND resume_id = ?", (ApprovalStatus.RECONCILIATION_REQUIRED.value, request_row["approval_id"], ApprovalStatus.EXECUTING.value, row["resume_id"]))
                            state_row = connection.execute("SELECT state_json, status FROM executions WHERE execution_id = ?", (row["execution_id"],)).fetchone()
                            if state_row and state_row["status"] == ExecutionStatus.RUNNING.value and int(row["fencing_generation"]) == int(connection.execute("SELECT COALESCE(resume_fencing_generation, 0) FROM executions WHERE execution_id = ?", (row["execution_id"],)).fetchone()[0]):
                                state = EngineeringExecutionState.model_validate_json(state_row["state_json"])
                                state.status = ExecutionStatus.RECONCILIATION_REQUIRED
                                state.timestamps["updated"] = now
                                connection.execute("UPDATE executions SET status = ?, state_json = ?, updated_at = ? WHERE execution_id = ? AND status = ? AND resume_fencing_generation = ?", (ExecutionStatus.RECONCILIATION_REQUIRED.value, state.model_dump_json(), now.isoformat(), row["execution_id"], ExecutionStatus.RUNNING.value, row["fencing_generation"]))
                                connection.execute("UPDATE checkpoints SET checkpoint_status = ?, resume_eligible = 0 WHERE execution_id = ? AND application_checkpoint_id = (SELECT checkpoint_id FROM approval_requests WHERE approval_id = ?)", (CheckpointStatus.NON_RESUMABLE.value, row["execution_id"], request_row["approval_id"]))
                        reconciled += 1
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise
        return reconciled

    def release_resume_lease(
        self,
        execution_id: str,
        lease_token: str,
        fencing_generation: int,
        status: ResumeLeaseStatus,
    ) -> bool:
        now = datetime.now(timezone.utc)
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    """
                    UPDATE resume_leases
                    SET status = ?, heartbeat_at = ?
                    WHERE execution_id = ? AND lease_token = ?
                      AND fencing_generation = ?
                    """,
                    (
                        status.value,
                        now.isoformat(),
                        execution_id,
                        lease_token,
                        fencing_generation,
                    ),
                )
                connection.commit()
                return row.rowcount == 1
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    def cancel_execution_atomic(self, execution_id: str) -> EngineeringExecutionState:
        now = datetime.now(timezone.utc)
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute(
                    "SELECT state_json, status FROM executions WHERE execution_id = ?",
                    (execution_id,),
                ).fetchone()
                if row is None:
                    raise LookupError("Execution not found.")
                if row["status"] in {"completed", "failed", "cancelled"}:
                    raise TerminalExecutionError("Execution cannot be cancelled.")

                state = EngineeringExecutionState.model_validate_json(row["state_json"])
                state.status = ExecutionStatus.CANCELLED
                state.timestamps["updated"] = now
                state.trace.append({
                    "node": "api.cancel",
                    "timestamp": now.isoformat(),
                    "cancelled": True,
                })
                connection.execute(
                    """
                    UPDATE executions
                    SET status = ?, state_json = ?, updated_at = ?
                    WHERE execution_id = ?
                    """,
                    (
                        ExecutionStatus.CANCELLED.value,
                        state.model_dump_json(),
                        now.isoformat(),
                        execution_id,
                    ),
                )
                connection.execute(
                    """
                    UPDATE checkpoints
                    SET checkpoint_status = ?, resume_eligible = 0
                    WHERE execution_id = ? AND resume_eligible = 1
                    """,
                    (CheckpointStatus.NON_RESUMABLE.value, execution_id),
                )
                connection.execute(
                    """
                    UPDATE approval_requests
                    SET status = ?
                    WHERE execution_id = ? AND status IN ('pending', 'approved', 'executing')
                    """,
                    (ApprovalStatus.CANCELLED.value, execution_id),
                )
                lease_row = connection.execute(
                    "SELECT resume_id FROM resume_leases WHERE execution_id = ?",
                    (execution_id,),
                ).fetchone()
                if lease_row:
                    connection.execute(
                        """
                        UPDATE resume_requests
                        SET status = ?, outcome_json = ?, updated_at = ?
                        WHERE resume_id = ?
                        """,
                        (
                            ResumeStatus.INTERRUPTED.value,
                            json.dumps({
                                "safe_error_code": "execution_cancelled",
                                "safe_description": "Resume ownership was cancelled.",
                            }),
                            now.isoformat(),
                            lease_row["resume_id"],
                        ),
                    )
                connection.execute(
                    """
                    UPDATE resume_leases
                    SET status = ?, heartbeat_at = ?
                    WHERE execution_id = ?
                    """,
                    (ResumeLeaseStatus.CANCELLED.value, now.isoformat(), execution_id),
                )
                connection.commit()
                return state
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    def update_resume_request(
        self,
        resume_id: str,
        status: ResumeStatus,
        outcome: dict[str, Any],
        execution_id: str | None = None,
        lease_token: str | None = None,
        fencing_generation: int | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                if execution_id and lease_token and fencing_generation is not None:
                    execution_row = connection.execute(
                        "SELECT status, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                        (execution_id,),
                    ).fetchone()
                    lease_row = connection.execute(
                        """
                        SELECT status FROM resume_leases
                        WHERE execution_id = ? AND lease_token = ?
                          AND fencing_generation = ?
                        """,
                        (execution_id, lease_token, fencing_generation),
                    ).fetchone()
                    if (
                        execution_row is None
                        or execution_row["status"] in {"cancelled", "failed"}
                        or int(execution_row["fencing"] or 0) != fencing_generation
                        or lease_row is None
                        or lease_row["status"] != "active"
                    ):
                        raise ResumeLeaseConflictError("Stale resume ownership rejected status update.")
                connection.execute(
                    """
                    UPDATE resume_requests
                    SET status = ?, outcome_json = ?, updated_at = ?
                    WHERE resume_id = ?
                    """,
                    (status.value, json.dumps(outcome), now.isoformat(), resume_id),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    def create_approval_request(
        self,
        *,
        execution_id: str,
        checkpoint_id: str,
        checkpoint_generation: int,
        workflow_id: str,
        workflow_version: str,
        state_schema_version: str,
        action_type: str,
        action_description: str,
        rationale: str,
        inputs: dict[str, Any],
        assumptions: list[str],
        resources: dict[str, Any],
        risks: list[str],
        input_checksum: str,
        expires_at: datetime,
        requested_by: str,
    ) -> ApprovalRequestRecord:
        now = datetime.now(timezone.utc)
        approval_id = str(uuid4())
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                execution_row = connection.execute(
                    "SELECT status, state_json, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                    (execution_id,),
                ).fetchone()
                if execution_row is None:
                    raise ApprovalNotFoundError("Execution not found.")
                if execution_row["status"] in {"completed", "failed", "cancelled"}:
                    raise ApprovalConflictError("Terminal or cancelled executions cannot request approval.")

                checkpoint_row = connection.execute(
                    """
                    SELECT application_checkpoint_id, checkpoint_generation,
                           workflow_id, workflow_version, state_schema_version,
                           checkpoint_status, resume_eligible
                    FROM checkpoints
                    WHERE execution_id = ? AND application_checkpoint_id = ?
                    """,
                    (execution_id, checkpoint_id),
                ).fetchone()
                if checkpoint_row is None:
                    raise ApprovalConflictError("Checkpoint is unknown or belongs to another execution.")
                if int(checkpoint_row["checkpoint_generation"] or 0) != checkpoint_generation:
                    raise ApprovalConflictError("Checkpoint generation is stale.")
                if (
                    checkpoint_row["workflow_id"] != workflow_id
                    or checkpoint_row["workflow_version"] != workflow_version
                    or checkpoint_row["state_schema_version"] != state_schema_version
                ):
                    raise ApprovalConflictError("Checkpoint workflow or state schema is incompatible.")
                if not bool(checkpoint_row["resume_eligible"]) or checkpoint_row["checkpoint_status"] != "available":
                    raise ApprovalConflictError("Checkpoint is not eligible for approval.")

                latest_row = connection.execute(
                    """
                    SELECT application_checkpoint_id
                    FROM checkpoints
                    WHERE execution_id = ? AND application_checkpoint_id IS NOT NULL
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (execution_id,),
                ).fetchone()
                if latest_row is None or latest_row["application_checkpoint_id"] != checkpoint_id:
                    raise ApprovalConflictError("The checkpoint is superseded.")

                active = connection.execute(
                    """
                    SELECT approval_id
                    FROM approval_requests
                    WHERE execution_id = ? AND status IN ('pending', 'approved', 'executing')
                    LIMIT 1
                    """,
                    (execution_id,),
                ).fetchone()
                if active:
                    raise ApprovalConflictError("The execution already has an active approval request.")

                connection.execute(
                    """
                    INSERT INTO approval_requests (
                        approval_id, execution_id, checkpoint_id, checkpoint_generation,
                        workflow_id, workflow_version, state_schema_version,
                        action_type, action_description, rationale,
                        requested_action_json, inputs_json, assumptions_json,
                        resources_json, risks_json, input_checksum,
                        created_at, expires_at, status, requested_by, integrity_version
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        approval_id,
                        execution_id,
                        checkpoint_id,
                        checkpoint_generation,
                        workflow_id,
                        workflow_version,
                        state_schema_version,
                        action_type,
                        action_description,
                        rationale,
                        json.dumps({
                            "execution_id": execution_id,
                            "checkpoint_id": checkpoint_id,
                            "action_type": action_type,
                            "action_description": action_description,
                            "inputs": inputs,
                        }),
                        json.dumps(inputs),
                        json.dumps(assumptions),
                        json.dumps(resources),
                        json.dumps(risks),
                        input_checksum,
                        now.isoformat(),
                        expires_at.astimezone(timezone.utc).isoformat(),
                        ApprovalStatus.PENDING.value,
                        requested_by,
                    ),
                )
                state = EngineeringExecutionState.model_validate_json(execution_row["state_json"])
                state.status = ExecutionStatus.WAITING_FOR_APPROVAL
                state.timestamps["updated"] = now
                state.trace.append({
                    "node": "approval.requested",
                    "timestamp": now.isoformat(),
                    "approval_id": approval_id,
                    "checkpoint_id": checkpoint_id,
                })
                connection.execute(
                    """
                    UPDATE executions
                    SET status = ?, state_json = ?, updated_at = ?
                    WHERE execution_id = ?
                    """,
                    (
                        ExecutionStatus.WAITING_FOR_APPROVAL.value,
                        state.model_dump_json(),
                        now.isoformat(),
                        execution_id,
                    ),
                )
                connection.execute(
                    """
                    UPDATE checkpoints
                    SET checkpoint_status = ?, resume_eligible = 0
                    WHERE execution_id = ? AND application_checkpoint_id = ?
                    """,
                    (CheckpointStatus.NON_RESUMABLE.value, execution_id, checkpoint_id),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

        return ApprovalRequestRecord(
            approval_id=approval_id,
            execution_id=execution_id,
            checkpoint_id=checkpoint_id,
            checkpoint_generation=checkpoint_generation,
            workflow_id=workflow_id,
            workflow_version=workflow_version,
            state_schema_version=state_schema_version,
            requested_action={
                "action_type": action_type,
                "action_description": action_description,
            },
            action_type=action_type,
            action_description=action_description,
            rationale=rationale,
            inputs=inputs,
            assumptions=assumptions,
            resources=resources,
            risks=risks,
            input_checksum=input_checksum,
            created_at=now,
            expires_at=expires_at.astimezone(timezone.utc),
            status=ApprovalStatus.PENDING,
            requested_by=requested_by,
        )

    @staticmethod
    def _approval_request_from_row(row: sqlite3.Row) -> ApprovalRequestRecord:
        return ApprovalRequestRecord(
            approval_id=row["approval_id"],
            execution_id=row["execution_id"],
            checkpoint_id=row["checkpoint_id"],
            checkpoint_generation=int(row["checkpoint_generation"]),
            workflow_id=row["workflow_id"],
            workflow_version=row["workflow_version"],
            state_schema_version=row["state_schema_version"],
            requested_action=json.loads(row["requested_action_json"]),
            action_type=row["action_type"],
            action_description=row["action_description"],
            rationale=row["rationale"],
            inputs=json.loads(row["inputs_json"]),
            assumptions=json.loads(row["assumptions_json"]),
            resources=json.loads(row["resources_json"]),
            risks=json.loads(row["risks_json"]),
            input_checksum=row["input_checksum"],
            created_at=datetime.fromisoformat(row["created_at"]),
            expires_at=datetime.fromisoformat(row["expires_at"]),
            status=ApprovalStatus(row["status"]),
            requested_by=row["requested_by"],
        )

    def get_approval_request(self, approval_id: str) -> ApprovalRequestRecord | None:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT * FROM approval_requests WHERE approval_id = ?
                """,
                (approval_id,),
            ).fetchone()
        if row is None:
            return None
        return self._approval_request_from_row(row)

    def list_approval_requests(self, execution_id: str) -> list[ApprovalRequestRecord]:
        with self._lock, closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM approval_requests
                WHERE execution_id = ?
                ORDER BY created_at
                """,
                (execution_id,),
            ).fetchall()
        return [self._approval_request_from_row(row) for row in rows]

    @staticmethod
    def _approval_decision_from_row(row: sqlite3.Row) -> ApprovalDecisionRecord:
        return ApprovalDecisionRecord(
            decision_id=row["decision_id"],
            approval_id=row["approval_id"],
            execution_id=row["execution_id"],
            decision=ApprovalDecisionValue(row["decision"]),
            reason=row["reason"],
            actor_id=row["actor_id"],
            actor_role=row["actor_role"],
            idempotency_key=row["idempotency_key"],
            decided_at=datetime.fromisoformat(row["decided_at"]),
        )

    @staticmethod
    def _resume_record_from_row(row: sqlite3.Row) -> ResumeRequestRecord:
        try:
            outcome = json.loads(row["outcome_json"])
        except (json.JSONDecodeError, TypeError):
            outcome = {"parse_error": "Stored outcome JSON is invalid"}
        return ResumeRequestRecord(
            resume_id=row["resume_id"],
            execution_id=row["execution_id"],
            checkpoint_id=row["checkpoint_id"],
            idempotency_key=row["idempotency_key"],
            request_checksum=row["request_checksum"],
            status=ResumeStatus(row["status"]),
            outcome=outcome,
            lease_token=row["lease_token"] if "lease_token" in row.keys() else None,
            fencing_generation=int(row["fencing_generation"] or 0) if "fencing_generation" in row.keys() else 0,
            attempt_number=int(row["attempt_number"] or 1) if "attempt_number" in row.keys() else 1,
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def _expire_approval_in_transaction(
        self,
        connection: sqlite3.Connection,
        approval_row: sqlite3.Row,
        now: datetime,
    ) -> bool:
        """Expire a pending/approved request without changing terminal execution state."""
        current_status = approval_row["status"]
        if current_status not in {ApprovalStatus.PENDING.value, ApprovalStatus.APPROVED.value}:
            return False
        changed = connection.execute(
            "UPDATE approval_requests SET status = ? WHERE approval_id = ? AND status = ?",
            (ApprovalStatus.EXPIRED.value, approval_row["approval_id"], current_status),
        ).rowcount
        if changed != 1:
            return False

        now_text = now.isoformat()
        connection.execute(
            "UPDATE checkpoints SET checkpoint_status = ?, resume_eligible = 0 "
            "WHERE execution_id = ? AND application_checkpoint_id = ? AND checkpoint_generation = ?",
            (CheckpointStatus.NON_RESUMABLE.value, approval_row["execution_id"], approval_row["checkpoint_id"], approval_row["checkpoint_generation"]),
        )
        execution_row = connection.execute(
            "SELECT state_json, status FROM executions WHERE execution_id = ?",
            (approval_row["execution_id"],),
        ).fetchone()
        active_statuses = {
            ExecutionStatus.QUEUEd.value,
            ExecutionStatus.RUNNING.value,
            ExecutionStatus.WAITING_FOR_APPROVAL.value,
            ExecutionStatus.WAITING_FOR_TOOL.value,
        }
        if execution_row is not None and execution_row["status"] in active_statuses:
            state = EngineeringExecutionState.model_validate_json(execution_row["state_json"])
            state.status = ExecutionStatus.FAILED
            state.timestamps["updated"] = now
            state.trace.append({
                "node": "approval.expired",
                "timestamp": now_text,
                "approval_id": approval_row["approval_id"],
            })
            connection.execute(
                "UPDATE executions SET status = ?, state_json = ?, updated_at = ? "
                "WHERE execution_id = ? AND status = ?",
                (ExecutionStatus.FAILED.value, state.model_dump_json(), now_text,
                 approval_row["execution_id"], execution_row["status"]),
            )
        return True

    def submit_approval_decision(
        self,
        *,
        approval_id: str,
        decision: ApprovalDecisionValue,
        reason: str,
        idempotency_key: str,
        payload_checksum: str,
        actor_id: str,
        actor_role: str,
    ) -> ApprovalDecisionRecord:
        now = datetime.now(timezone.utc)
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                approval_row = connection.execute(
                    "SELECT * FROM approval_requests WHERE approval_id = ?",
                    (approval_id,),
                ).fetchone()
                if approval_row is None:
                    raise ApprovalNotFoundError("Approval not found.")
                existing = connection.execute(
                    """
                    SELECT decision_id, approval_id, execution_id, decision, reason,
                           actor_id, actor_role, idempotency_key, payload_checksum, decided_at
                    FROM approval_decisions
                    WHERE approval_id = ? AND idempotency_key = ?
                    """,
                    (approval_id, idempotency_key),
                ).fetchone()
                if existing:
                    if existing["payload_checksum"] != payload_checksum:
                        raise ApprovalConflictError("The idempotency key has different decision payload data.")
                    connection.commit()
                    return self._approval_decision_from_row(existing)

                if approval_row["status"] == ApprovalStatus.EXPIRED.value:
                    raise ApprovalExpiredError("Approval has expired.")
                if approval_row["status"] not in {
                    ApprovalStatus.PENDING.value,
                    ApprovalStatus.APPROVED.value,
                }:
                    raise ApprovalConflictError("Approval is terminal and cannot receive a decision.")

                execution_row = connection.execute(
                    "SELECT state_json, status FROM executions WHERE execution_id = ?",
                    (approval_row["execution_id"],),
                ).fetchone()
                if execution_row is None:
                    raise ApprovalNotFoundError("Execution not found.")
                if execution_row["status"] != ExecutionStatus.WAITING_FOR_APPROVAL.value:
                    raise ApprovalConflictError("Execution is not waiting for this approval.")

                expires_at = datetime.fromisoformat(approval_row["expires_at"])
                if expires_at <= now:
                    if self._expire_approval_in_transaction(connection, approval_row, now):
                        connection.commit()
                    raise ApprovalExpiredError("Approval has expired.")

                another_decision = connection.execute(
                    "SELECT decision_id FROM approval_decisions WHERE approval_id = ? LIMIT 1",
                    (approval_id,),
                ).fetchone()
                if another_decision:
                    raise ApprovalConflictError("The approval has already received a committed decision.")

                if approval_row["status"] != ApprovalStatus.PENDING.value:
                    raise ApprovalConflictError("Approval is not pending.")

                decision_id = str(uuid4())
                connection.execute(
                    """
                    INSERT INTO approval_decisions (
                        decision_id, approval_id, execution_id, decision, reason,
                        actor_id, actor_role, idempotency_key, payload_checksum, decided_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision_id,
                        approval_id,
                        approval_row["execution_id"],
                        decision.value,
                        reason,
                        actor_id,
                        actor_role,
                        idempotency_key,
                        payload_checksum,
                        now.isoformat(),
                    ),
                )

                if decision == ApprovalDecisionValue.APPROVE:
                    new_status = ApprovalStatus.APPROVED
                    execution_status = ExecutionStatus.WAITING_FOR_APPROVAL
                    checkpoint_status = CheckpointStatus.AVAILABLE
                    resume_eligible = 1
                else:
                    new_status = ApprovalStatus.REJECTED
                    execution_status = ExecutionStatus.FAILED
                    checkpoint_status = CheckpointStatus.NON_RESUMABLE
                    resume_eligible = 0

                connection.execute(
                    "UPDATE approval_requests SET status = ?, approved_at = ? WHERE approval_id = ?",
                    (new_status.value, now.isoformat() if decision == ApprovalDecisionValue.APPROVE else None, approval_id),
                )
                execution_row = connection.execute(
                    "SELECT state_json FROM executions WHERE execution_id = ?",
                    (approval_row["execution_id"],),
                ).fetchone()
                state = EngineeringExecutionState.model_validate_json(execution_row["state_json"])
                state.status = execution_status
                state.timestamps["updated"] = now
                state.trace.append({
                    "node": "approval.decision",
                    "timestamp": now.isoformat(),
                    "approval_id": approval_id,
                    "decision": decision.value,
                })
                connection.execute(
                    "UPDATE executions SET status = ?, state_json = ?, updated_at = ? WHERE execution_id = ?",
                    (
                        execution_status.value,
                        state.model_dump_json(),
                        now.isoformat(),
                        approval_row["execution_id"],
                    ),
                )
                connection.execute(
                    """
                    UPDATE checkpoints
                    SET checkpoint_status = ?, resume_eligible = ?
                    WHERE execution_id = ? AND application_checkpoint_id = ?
                    """,
                    (
                        checkpoint_status.value,
                        resume_eligible,
                        approval_row["execution_id"],
                        approval_row["checkpoint_id"],
                    ),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

        return ApprovalDecisionRecord(
            decision_id=decision_id,
            approval_id=approval_id,
            execution_id=approval_row["execution_id"],
            decision=decision,
            reason=reason,
            actor_id=actor_id,
            actor_role=actor_role,
            idempotency_key=idempotency_key,
            decided_at=now,
        )

    def resume_approved_atomic(
        self,
        *,
        approval_id: str,
        idempotency_key: str,
        request_checksum: str,
    ) -> tuple[ResumeRequestRecord, bool] | None:
        now = datetime.now(timezone.utc)
        now_text = now.isoformat()
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                approval_row = connection.execute(
                    "SELECT * FROM approval_requests WHERE approval_id = ?",
                    (approval_id,),
                ).fetchone()
                if approval_row is None:
                    raise ApprovalNotFoundError("Approval not found.")
                if approval_row["status"] == ApprovalStatus.EXPIRED.value:
                    raise ApprovalExpiredError("Approval has expired.")
                if approval_row["status"] != ApprovalStatus.APPROVED.value:
                    raise ApprovalConflictError("Approval is not approved.")

                execution_row = connection.execute(
                    "SELECT status, state_json, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                    (approval_row["execution_id"],),
                ).fetchone()
                if execution_row is None:
                    raise ApprovalNotFoundError("Execution not found.")

                expires_at = datetime.fromisoformat(approval_row["expires_at"])
                if expires_at <= now:
                    self._expire_approval_in_transaction(connection, approval_row, now)
                    connection.commit()
                    raise ApprovalExpiredError("Approval has expired.")

                if execution_row["status"] != ExecutionStatus.WAITING_FOR_APPROVAL.value:
                    raise TerminalExecutionError("Execution is not waiting for this approval.")

                checkpoint_row = connection.execute(
                    """
                    SELECT application_checkpoint_id, checkpoint_generation,
                           checkpoint_status, resume_eligible,
                           workflow_id, workflow_version, state_schema_version
                    FROM checkpoints
                    WHERE execution_id = ? AND application_checkpoint_id = ?
                    """,
                    (approval_row["execution_id"], approval_row["checkpoint_id"]),
                ).fetchone()
                if checkpoint_row is None:
                    raise ApprovalConflictError("Approved checkpoint is unknown or foreign.")
                if int(checkpoint_row["checkpoint_generation"] or 0) != int(approval_row["checkpoint_generation"]):
                    raise StaleCheckpointError("Approved checkpoint generation is stale.")
                if (
                    checkpoint_row["workflow_id"] != approval_row["workflow_id"]
                    or checkpoint_row["workflow_version"] != approval_row["workflow_version"]
                    or checkpoint_row["state_schema_version"] != approval_row["state_schema_version"]
                ):
                    raise ApprovalConflictError("Approved checkpoint versions are incompatible.")
                if not bool(checkpoint_row["resume_eligible"]) or checkpoint_row["checkpoint_status"] != "available":
                    raise ApprovalConflictError("Approved checkpoint is not resumable.")

                latest_row = connection.execute(
                    """
                    SELECT application_checkpoint_id
                    FROM checkpoints
                    WHERE execution_id = ? AND application_checkpoint_id IS NOT NULL
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (approval_row["execution_id"],),
                ).fetchone()
                if latest_row is None or latest_row["application_checkpoint_id"] != approval_row["checkpoint_id"]:
                    raise StaleCheckpointError("Approved checkpoint is superseded.")

                active_lease = connection.execute(
                    "SELECT resume_id, lease_token, fencing_generation, expires_at, status FROM resume_leases WHERE execution_id = ?",
                    (approval_row["execution_id"],),
                ).fetchone()
                if active_lease:
                    try:
                        lease_expires = datetime.fromisoformat(active_lease["expires_at"])
                    except (TypeError, ValueError):
                        lease_expires = now
                    if active_lease["status"] == "active" and lease_expires > now:
                        raise ActiveResumeConflictError("Another resume operation owns this execution.")

                existing = connection.execute(
                    """
                    SELECT resume_id, execution_id, checkpoint_id, idempotency_key,
                           request_checksum, status, outcome_json, lease_token,
                           COALESCE(fencing_generation, 0) AS fencing_generation,
                           COALESCE(attempt_number, 1) AS attempt_number,
                           created_at, updated_at
                    FROM resume_requests
                    WHERE execution_id = ? AND idempotency_key = ?
                    """,
                    (approval_row["execution_id"], idempotency_key),
                ).fetchone()
                if existing:
                    record = self._resume_record_from_row(existing)
                    if record.checkpoint_id != approval_row["checkpoint_id"] or record.request_checksum != request_checksum:
                        raise ApprovalConflictError("Resume idempotency key belongs to different approval content.")
                    connection.commit()
                    return record, False

                fencing = int(execution_row["fencing"] or 0) + 1
                resume_id = str(uuid4())
                lease_token = str(uuid4())
                expires_text = (now + timedelta(seconds=300)).isoformat()
                previous_attempt = connection.execute(
                    "SELECT COALESCE(MAX(attempt_number), 0) AS attempt FROM resume_requests WHERE execution_id = ?",
                    (approval_row["execution_id"],),
                ).fetchone()
                attempt_number = int(previous_attempt["attempt"] or 0) + 1

                state = EngineeringExecutionState.model_validate_json(execution_row["state_json"])
                state.status = ExecutionStatus.RUNNING
                state.timestamps["updated"] = now
                state.trace.append({
                    "node": "approval.execute",
                    "timestamp": now_text,
                    "approval_id": approval_id,
                })
                connection.execute(
                    "UPDATE executions SET resume_fencing_generation = ?, status = ?, state_json = ?, updated_at = ? WHERE execution_id = ?",
                    (
                        fencing,
                        ExecutionStatus.RUNNING.value,
                        state.model_dump_json(),
                        now_text,
                        approval_row["execution_id"],
                    ),
                )
                connection.execute(
                    """
                    UPDATE approval_requests
                    SET status = ?, resume_id = ?
                    WHERE approval_id = ?
                    """,
                    (ApprovalStatus.EXECUTING.value, resume_id, approval_id),
                )
                connection.execute(
                    """
                    INSERT INTO resume_requests (
                        resume_id, execution_id, checkpoint_id, idempotency_key,
                        request_checksum, status, outcome_json, lease_token,
                        fencing_generation, attempt_number, created_at, updated_at,
                        approval_id, action_checksum
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resume_id,
                        approval_row["execution_id"],
                        approval_row["checkpoint_id"],
                        idempotency_key,
                        request_checksum,
                        ResumeStatus.REQUESTED.value,
                        "{}",
                        lease_token,
                        fencing,
                        attempt_number,
                        now_text,
                        now_text,
                        approval_id,
                        approval_row["input_checksum"],
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO resume_leases (
                        execution_id, resume_id, lease_token, fencing_generation,
                        expires_at, claimed_at, heartbeat_at, attempt_number, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(execution_id) DO UPDATE SET
                        resume_id = excluded.resume_id,
                        lease_token = excluded.lease_token,
                        fencing_generation = excluded.fencing_generation,
                        expires_at = excluded.expires_at,
                        claimed_at = excluded.claimed_at,
                        heartbeat_at = excluded.heartbeat_at,
                        attempt_number = excluded.attempt_number,
                        status = excluded.status
                    """,
                    (
                        approval_row["execution_id"],
                        resume_id,
                        lease_token,
                        fencing,
                        expires_text,
                        now_text,
                        now_text,
                        attempt_number,
                        ResumeLeaseStatus.ACTIVE.value,
                    ),
                )
                connection.execute(
                    """
                    UPDATE checkpoints
                    SET checkpoint_status = ?, resume_eligible = 1
                    WHERE execution_id = ? AND application_checkpoint_id = ?
                    """,
                    (CheckpointStatus.RESUME_RUNNING.value, approval_row["execution_id"], approval_row["checkpoint_id"]),
                )
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

        return (ResumeRequestRecord(
            resume_id=resume_id,
            execution_id=approval_row["execution_id"],
            checkpoint_id=approval_row["checkpoint_id"],
            idempotency_key=idempotency_key,
            request_checksum=request_checksum,
            status=ResumeStatus.REQUESTED,
            outcome={},
            lease_token=lease_token,
            fencing_generation=fencing,
            attempt_number=attempt_number,
            created_at=now,
            updated_at=now,
        ), True)

    def complete_approved_resume(
        self,
        *,
        approval_id: str,
        resume_id: str,
        lease_token: str,
        fencing_generation: int,
        outcome: dict[str, Any],
        completed_state: EngineeringExecutionState,
    ) -> None:
        now = datetime.now(timezone.utc)
        with self._lock, closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            approval_row = connection.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if approval_row is None:
                raise ApprovalNotFoundError("Approval not found.")
            execution_id, checkpoint_id = approval_row["execution_id"], approval_row["checkpoint_id"]
            execution = connection.execute(
                "SELECT status, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
            request = connection.execute(
                "SELECT * FROM resume_requests WHERE resume_id = ? AND execution_id = ?",
                (resume_id, execution_id),
            ).fetchone()
            lease = connection.execute(
                "SELECT * FROM resume_leases WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
            checkpoint = connection.execute(
                "SELECT checkpoint_generation, checkpoint_status FROM checkpoints WHERE execution_id = ? AND application_checkpoint_id = ?",
                (execution_id, checkpoint_id),
            ).fetchone()
            latest = connection.execute(
                "SELECT application_checkpoint_id FROM checkpoints WHERE execution_id = ? AND application_checkpoint_id IS NOT NULL ORDER BY checkpoint_id DESC LIMIT 1",
                (execution_id,),
            ).fetchone()
            if (execution is None or execution["status"] != ExecutionStatus.RUNNING.value
                    or int(execution["fencing"] or 0) != fencing_generation
                    or approval_row["status"] != ApprovalStatus.EXECUTING.value
                    or approval_row["resume_id"] != resume_id
                    or request is None or request["approval_id"] != approval_id
                    or request["action_checksum"] != approval_row["input_checksum"]
                    or request["status"] not in {ResumeStatus.REQUESTED.value, ResumeStatus.RUNNING.value}
                    or request["lease_token"] != lease_token
                    or int(request["fencing_generation"] or 0) != fencing_generation
                    or lease is None or lease["status"] != ResumeLeaseStatus.ACTIVE.value
                    or lease["resume_id"] != resume_id or lease["lease_token"] != lease_token
                    or int(lease["fencing_generation"] or 0) != fencing_generation
                    or datetime.fromisoformat(lease["expires_at"]) <= now
                    or checkpoint is None
                    or int(checkpoint["checkpoint_generation"] or 0) != int(approval_row["checkpoint_generation"])
                    or checkpoint["checkpoint_status"] != CheckpointStatus.RESUME_RUNNING.value
                    or latest is None or latest["application_checkpoint_id"] != checkpoint_id
                    or completed_state.execution_id != execution_id
                    or completed_state.status != ExecutionStatus.COMPLETED):
                raise ApprovalConflictError("Approved worker lost ownership; its result was discarded.")
            approval_updated = connection.execute(
                "UPDATE approval_requests SET status = ? WHERE approval_id = ? AND status = ? AND resume_id = ?",
                (ApprovalStatus.COMPLETED.value, approval_id, ApprovalStatus.EXECUTING.value, resume_id),
            ).rowcount
            request_updated = connection.execute(
                "UPDATE resume_requests SET status = ?, outcome_json = ?, updated_at = ? WHERE resume_id = ? AND approval_id = ? AND lease_token = ? AND fencing_generation = ?",
                (ResumeStatus.SUCCEEDED.value, json.dumps(outcome), now.isoformat(), resume_id, approval_id, lease_token, fencing_generation),
            ).rowcount
            lease_updated = connection.execute(
                "UPDATE resume_leases SET status = ?, heartbeat_at = ? WHERE execution_id = ? AND resume_id = ? AND lease_token = ? AND fencing_generation = ? AND status = ?",
                (ResumeLeaseStatus.RELEASED.value, now.isoformat(), execution_id, resume_id, lease_token, fencing_generation, ResumeLeaseStatus.ACTIVE.value),
            ).rowcount
            checkpoint_updated = connection.execute(
                """
                UPDATE checkpoints
                SET checkpoint_status = ?, resume_eligible = 0
                WHERE execution_id = ? AND application_checkpoint_id = ?
                  AND checkpoint_generation = ? AND checkpoint_status = ?
                """,
                (CheckpointStatus.RESUME_SUCCEEDED.value, execution_id, checkpoint_id, approval_row["checkpoint_generation"], CheckpointStatus.RESUME_RUNNING.value),
            ).rowcount
            completed_state.timestamps["updated"] = now
            execution_updated = connection.execute(
                "UPDATE executions SET status = ?, state_json = ?, updated_at = ? WHERE execution_id = ? AND status = ? AND resume_fencing_generation = ?",
                (ExecutionStatus.COMPLETED.value, completed_state.model_dump_json(), now.isoformat(), execution_id, ExecutionStatus.RUNNING.value, fencing_generation),
            ).rowcount
            if not all((approval_updated, request_updated, lease_updated, checkpoint_updated, execution_updated)):
                raise ApprovalConflictError("Approved completion transition lost ownership before commit.")
            connection.commit()

    def fail_approved_resume(
        self,
        *,
        approval_id: str,
        resume_id: str,
        lease_token: str,
        fencing_generation: int,
        safe_error_code: str,
        outcome_unknown: bool = True,
    ) -> None:
        now = datetime.now(timezone.utc)
        with self._lock, closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            approval_row = connection.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if approval_row is None:
                raise ApprovalNotFoundError("Approval not found.")
            execution_id, checkpoint_id = approval_row["execution_id"], approval_row["checkpoint_id"]
            execution = connection.execute("SELECT status, COALESCE(resume_fencing_generation, 0) AS fencing FROM executions WHERE execution_id = ?", (execution_id,)).fetchone()
            request = connection.execute("SELECT * FROM resume_requests WHERE resume_id = ? AND execution_id = ?", (resume_id, execution_id)).fetchone()
            lease = connection.execute("SELECT * FROM resume_leases WHERE execution_id = ?", (execution_id,)).fetchone()
            checkpoint = connection.execute("SELECT checkpoint_generation, checkpoint_status FROM checkpoints WHERE execution_id = ? AND application_checkpoint_id = ?", (execution_id, checkpoint_id)).fetchone()
            latest = connection.execute("SELECT application_checkpoint_id FROM checkpoints WHERE execution_id = ? AND application_checkpoint_id IS NOT NULL ORDER BY checkpoint_id DESC LIMIT 1", (execution_id,)).fetchone()
            if (execution is None or execution["status"] != ExecutionStatus.RUNNING.value
                    or int(execution["fencing"] or 0) != fencing_generation
                    or approval_row["status"] != ApprovalStatus.EXECUTING.value
                    or approval_row["resume_id"] != resume_id
                    or request is None or request["approval_id"] != approval_id
                    or request["lease_token"] != lease_token
                    or int(request["fencing_generation"] or 0) != fencing_generation
                    or request["action_checksum"] != approval_row["input_checksum"]
                    or request["status"] not in {ResumeStatus.REQUESTED.value, ResumeStatus.RUNNING.value}
                    or lease is None or lease["status"] != ResumeLeaseStatus.ACTIVE.value
                    or lease["resume_id"] != resume_id or lease["lease_token"] != lease_token
                    or int(lease["fencing_generation"] or 0) != fencing_generation
                    or datetime.fromisoformat(lease["expires_at"]) <= now
                    or checkpoint is None
                    or int(checkpoint["checkpoint_generation"] or 0) != int(approval_row["checkpoint_generation"])
                    or checkpoint["checkpoint_status"] != CheckpointStatus.RESUME_RUNNING.value
                    or latest is None or latest["application_checkpoint_id"] != checkpoint_id):
                raise ApprovalConflictError("Approved worker lost ownership; failure result was discarded.")
            approval_status = ApprovalStatus.RECONCILIATION_REQUIRED if outcome_unknown else ApprovalStatus.FAILED
            resume_status = ResumeStatus.UNKNOWN if outcome_unknown else ResumeStatus.FAILED
            execution_status = ExecutionStatus.RECONCILIATION_REQUIRED if outcome_unknown else ExecutionStatus.FAILED
            approval_updated = connection.execute("UPDATE approval_requests SET status = ? WHERE approval_id = ? AND status = ? AND resume_id = ?", (approval_status.value, approval_id, ApprovalStatus.EXECUTING.value, resume_id)).rowcount
            request_updated = connection.execute(
                "UPDATE resume_requests SET status = ?, outcome_json = ?, updated_at = ? WHERE resume_id = ? AND approval_id = ? AND lease_token = ? AND fencing_generation = ?",
                (resume_status.value, json.dumps({"safe_error_code": safe_error_code, "outcome": "unknown" if outcome_unknown else "known_failure", "automatic_retry": False}), now.isoformat(), resume_id, approval_id, lease_token, fencing_generation),
            ).rowcount
            lease_updated = connection.execute(
                "UPDATE resume_leases SET status = ?, heartbeat_at = ? WHERE execution_id = ? AND resume_id = ? AND lease_token = ? AND fencing_generation = ? AND status = ?",
                (ResumeLeaseStatus.RELEASED.value, now.isoformat(), execution_id, resume_id, lease_token, fencing_generation, ResumeLeaseStatus.ACTIVE.value),
            ).rowcount
            checkpoint_updated = connection.execute(
                """
                UPDATE checkpoints
                SET checkpoint_status = ?, resume_eligible = 0
                WHERE execution_id = ? AND application_checkpoint_id = ?
                  AND checkpoint_generation = ? AND checkpoint_status = ?
                """,
                (CheckpointStatus.NON_RESUMABLE.value, execution_id, checkpoint_id, approval_row["checkpoint_generation"], CheckpointStatus.RESUME_RUNNING.value),
            ).rowcount
            execution_row = connection.execute(
                "SELECT state_json FROM executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
            if execution_row:
                state = EngineeringExecutionState.model_validate_json(execution_row["state_json"])
                state.status = execution_status
                state.timestamps["updated"] = now
                state.trace.append({
                    "node": "approval.resume_failed" if not outcome_unknown else "approval.outcome_unknown",
                    "timestamp": now.isoformat(),
                    "approval_id": approval_id,
                    "safe_error_code": safe_error_code,
                })
                execution_updated = connection.execute(
                    "UPDATE executions SET status = ?, state_json = ?, updated_at = ? WHERE execution_id = ? AND status = ? AND resume_fencing_generation = ?",
                    (
                        execution_status.value,
                        state.model_dump_json(),
                        now.isoformat(),
                        execution_id,
                        ExecutionStatus.RUNNING.value,
                        fencing_generation,
                    ),
                ).rowcount
                if not all((approval_updated, request_updated, lease_updated, checkpoint_updated, execution_updated)):
                    raise ApprovalConflictError("Approved failure transition lost ownership before commit.")
            connection.commit()

    def reconcile_expired_approvals(self) -> int:
        now = datetime.now(timezone.utc)
        reconciled = 0
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                rows = connection.execute(
                    "SELECT * FROM approval_requests WHERE status IN ('pending', 'approved', 'executing')"
                ).fetchall()
                for row in rows:
                    if row["status"] == ApprovalStatus.EXECUTING.value:
                        lease = connection.execute(
                            "SELECT * FROM resume_leases WHERE execution_id = ? AND resume_id = ?",
                            (row["execution_id"], row["resume_id"]),
                        ).fetchone()
                        try:
                            lease_expired = lease is None or lease["status"] != ResumeLeaseStatus.ACTIVE.value or datetime.fromisoformat(lease["expires_at"]) <= now
                        except (TypeError, ValueError):
                            lease_expired = True
                        if not lease_expired:
                            continue  # Deadline alone never stops an actively leased action.
                        approval_status = ApprovalStatus.RECONCILIATION_REQUIRED
                        resume_status = ResumeStatus.UNKNOWN
                        execution_status = ExecutionStatus.RECONCILIATION_REQUIRED
                        outcome = {"safe_error_code": "approved_action_outcome_unknown", "automatic_retry": False}
                        if lease is not None and lease["status"] == ResumeLeaseStatus.ACTIVE.value:
                            connection.execute("UPDATE resume_leases SET status = ?, heartbeat_at = ? WHERE execution_id = ? AND resume_id = ? AND lease_token = ? AND fencing_generation = ? AND status = ?", (ResumeLeaseStatus.EXPIRED.value, now.isoformat(), row["execution_id"], row["resume_id"], lease["lease_token"], lease["fencing_generation"], ResumeLeaseStatus.ACTIVE.value))
                        connection.execute("UPDATE resume_requests SET status = ?, outcome_json = ?, updated_at = ? WHERE resume_id = ? AND approval_id = ? AND status IN ('requested', 'running')", (resume_status.value, json.dumps(outcome), now.isoformat(), row["resume_id"], row["approval_id"]))
                    else:
                        try:
                            expired = datetime.fromisoformat(row["expires_at"]) <= now
                        except (TypeError, ValueError):
                            expired = True
                        if not expired:
                            continue
                        approval_status = ApprovalStatus.EXPIRED
                        execution_status = ExecutionStatus.FAILED
                        connection.execute("UPDATE resume_leases SET status = ?, heartbeat_at = ? WHERE execution_id = ? AND resume_id = (SELECT resume_id FROM approval_requests WHERE approval_id = ?) AND status = ?", (ResumeLeaseStatus.CANCELLED.value, now.isoformat(), row["execution_id"], row["approval_id"], ResumeLeaseStatus.ACTIVE.value))
                    changed = connection.execute(
                        "UPDATE approval_requests SET status = ? WHERE approval_id = ? AND status = ?",
                        (approval_status.value, row["approval_id"], row["status"]),
                    ).rowcount
                    if not changed:
                        continue
                    execution_row = connection.execute("SELECT state_json, status FROM executions WHERE execution_id = ?", (row["execution_id"],)).fetchone()
                    if execution_row and execution_row["status"] not in {"completed", "failed", "cancelled"}:
                        state = EngineeringExecutionState.model_validate_json(execution_row["state_json"])
                        state.status = execution_status
                        state.timestamps["updated"] = now
                        state.trace.append({"node": "approval.expired" if approval_status == ApprovalStatus.EXPIRED else "approval.outcome_unknown", "timestamp": now.isoformat(), "approval_id": row["approval_id"]})
                        connection.execute("UPDATE executions SET status = ?, state_json = ?, updated_at = ? WHERE execution_id = ? AND status = ?", (execution_status.value, state.model_dump_json(), now.isoformat(), row["execution_id"], execution_row["status"]))
                    connection.execute("UPDATE checkpoints SET checkpoint_status = ?, resume_eligible = 0 WHERE execution_id = ? AND application_checkpoint_id = ? AND checkpoint_generation = ?", (CheckpointStatus.NON_RESUMABLE.value, row["execution_id"], row["checkpoint_id"], row["checkpoint_generation"]))
                    reconciled += 1
                connection.commit()
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise
        return reconciled

    def record_external_operation(
        self,
        execution_id: str,
        operation_key: str,
        operation_type: str,
        input_checksum: str,
        status: str = "requested",
        result_ref: str | None = None,
        fencing_generation: int = 0,
        attempt_id: str | None = None,
        allow_new_attempt: bool = False,
    ) -> ExternalOperationRecord:
        now = datetime.now(timezone.utc)
        attempt_id = attempt_id or str(uuid4())
        with self._lock, closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT operation_id, execution_id, operation_key, operation_type,
                       input_checksum, status, result_ref, attempt_id,
                       COALESCE(fencing_generation, 0) AS fencing_generation,
                       created_at, updated_at
                FROM external_operations
                WHERE execution_id = ? AND operation_key = ?
                """,
                (execution_id, operation_key),
            ).fetchone()
            if existing:
                record = self._external_record_from_row(existing)
                if record.operation_type != operation_type or record.input_checksum != input_checksum:
                    raise IdempotencyConflictError(
                        "The operation key is already associated with different operation data."
                    )
                if fencing_generation < record.fencing_generation:
                    connection.commit()
                    return record
                if fencing_generation > record.fencing_generation:
                    if record.status == ExternalOperationStatus.SUCCEEDED.value:
                        connection.commit()
                        return record
                    if not allow_new_attempt:
                        raise IdempotencyConflictError(
                            "A new fenced attempt requires the operation to be explicitly marked retry-safe."
                        )
                    changed = connection.execute(
                        """
                        UPDATE external_operations
                        SET status = ?, result_ref = NULL, attempt_id = ?,
                            fencing_generation = ?, updated_at = ?
                        WHERE execution_id = ? AND operation_key = ?
                          AND COALESCE(fencing_generation, 0) = ?
                        """,
                        (
                            ExternalOperationStatus.PENDING.value,
                            attempt_id,
                            fencing_generation,
                            now.isoformat(),
                            execution_id,
                            operation_key,
                            record.fencing_generation,
                        ),
                    )
                    if changed.rowcount != 1:
                        raise IdempotencyConflictError("The operation fencing generation changed during claim.")
                    connection.commit()
                    return ExternalOperationRecord(
                        operation_id=record.operation_id,
                        execution_id=execution_id,
                        operation_key=operation_key,
                        operation_type=operation_type,
                        input_checksum=input_checksum,
                        status=ExternalOperationStatus.PENDING.value,
                        result_ref=None,
                        attempt_id=attempt_id,
                        fencing_generation=fencing_generation,
                        created_at=record.created_at,
                        updated_at=now,
                    )
                connection.commit()
                return record
            operation_id = str(uuid4())
            connection.execute(
                """
                INSERT INTO external_operations (
                    operation_id, execution_id, operation_key, operation_type,
                    input_checksum, status, result_ref, attempt_id,
                    fencing_generation, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    operation_id,
                    execution_id,
                    operation_key,
                    operation_type,
                    input_checksum,
                    status,
                    result_ref,
                    attempt_id,
                    fencing_generation,
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
            connection.commit()
        return ExternalOperationRecord(
            operation_id=operation_id,
            execution_id=execution_id,
            operation_key=operation_key,
            operation_type=operation_type,
            input_checksum=input_checksum,
            status=status,
            result_ref=result_ref,
            attempt_id=attempt_id,
            fencing_generation=fencing_generation,
            created_at=now,
            updated_at=now,
        )

    def get_external_operation(self, execution_id: str, operation_key: str) -> ExternalOperationRecord:
        with self._lock, closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT operation_id, execution_id, operation_key, operation_type,
                       input_checksum, status, result_ref, attempt_id,
                       COALESCE(fencing_generation, 0) AS fencing_generation,
                       created_at, updated_at
                FROM external_operations
                WHERE execution_id = ? AND operation_key = ?
                """,
                (execution_id, operation_key),
            ).fetchone()
        if row is None:
            raise LookupError("External operation was not found.")
        return self._external_record_from_row(row)

    def update_external_operation(
        self,
        execution_id: str,
        operation_key: str,
        fencing_generation: int,
        status: ExternalOperationStatus,
        result_ref: str | None = None,
        expected_status: str | None = None,
    ) -> bool:
        now = datetime.now(timezone.utc)
        try:
            with self._lock, closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                query = """
                    UPDATE external_operations
                    SET status = ?, result_ref = ?, updated_at = ?
                    WHERE execution_id = ? AND operation_key = ?
                      AND COALESCE(fencing_generation, 0) = ?
                """
                parameters: tuple[Any, ...] = (
                    status.value, result_ref, now.isoformat(), execution_id, operation_key, fencing_generation
                )
                if expected_status is not None:
                    query += " AND status = ?"
                    parameters += (expected_status,)
                row = connection.execute(query, parameters)
                connection.commit()
                return row.rowcount == 1
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                raise PersistenceLockedError(str(exc)) from exc
            raise

    @staticmethod
    def _external_record_from_row(row: sqlite3.Row) -> ExternalOperationRecord:
        return ExternalOperationRecord(
            operation_id=row["operation_id"],
            execution_id=row["execution_id"],
            operation_key=row["operation_key"],
            operation_type=row["operation_type"],
            input_checksum=row["input_checksum"],
            status=row["status"],
            result_ref=row["result_ref"],
            attempt_id=row["attempt_id"] if "attempt_id" in row.keys() and row["attempt_id"] else str(uuid4()),
            fencing_generation=int(row["fencing_generation"] or 0) if "fencing_generation" in row.keys() else 0,
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
