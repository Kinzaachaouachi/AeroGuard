from __future__ import annotations

import hashlib
import hmac
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from pydantic import ValidationError

from ..agents.requirements_conversation import (
    ApprovalVersionMismatchError,
    InvalidAssistantResponseError,
    RequirementsChatRequest,
    RequirementsConversationAgent,
    RequirementsNotReadyError,
    RequirementsSnapshot,
    RequirementsStateResponse,
    RequirementsValidateRequest,
    build_approved_design_specification,
    validate_approval_snapshot,
    validate_requirements_state,
)
from ..config import Settings
from ..graph.builder import build_workflow
from ..graph.continuation import continue_from_checkpoint
from ..llm.factory import create_llm_provider_with_fallback
from ..llm.providers import LLMConfigurationError, LLMProviderError
from ..state.checkpoints import CheckpointService
from ..state.models import (
    CreateExecutionRequest,
    EngineeringExecutionState,
    ExecutionStatus,
    STATE_SCHEMA_VERSION,
    WORKFLOW_ID,
    WORKFLOW_VERSION,
    ApprovalDecisionValue,
)
from ..state.persistence import ExecutionStore
from ..state.persistence import PersistenceLockedError
from ..core.authorization import AuthorizationContext, AuthorizationDeniedError
from ..state.approvals import (
    ApprovalService,
    ApprovalNotFoundError,
    ApprovalConflictError,
    ApprovalExpiredError,
    ApprovalChecksumError,
    ApprovalLifecycleError,
)
from ..state.resume import (
    CheckpointIncompatibleError,
    CorruptCheckpointError,
    ForeignCheckpointError,
    NonResumableCheckpointError,
    ResumeConflictError,
    ResumeNotFoundError,
    ResumeService,
    TerminalExecutionError,
    ActiveResumeConflictError,
    StaleCheckpointResumeError,
)
from .schemas import (
    ApprovalDecision,
    ApprovalDecisionRequest,
    CreateApprovalRequest,
    ResumeApprovedRequest,
    ResumeExecutionRequest,
)

logger = logging.getLogger(__name__)

settings = Settings()
store = ExecutionStore(settings.db_path)
workflow = build_workflow(settings, store)
checkpoint_service = CheckpointService(store)
resume_service = ResumeService(
    store,
    continue_from_checkpoint(settings, store),
)
approval_service = ApprovalService(store, resume_service)

app = FastAPI(
    title="AeroGuard AI Orchestration",
    version="0.1.0",
)

# The frontend is served from a different origin during development. Origins
# are explicit (never "*") and configurable through AEROGUARD_FRONTEND_ORIGINS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.frontend_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Authorization", "Content-Type"],
    allow_credentials=False,
    max_age=600,
)


def get_authorization_context(request: Request) -> AuthorizationContext:
    """Authenticate an approval request with the configured bearer token.

    The service stays fail-closed: when ``AEROGUARD_APPROVAL_TOKEN`` is not
    configured, every approval endpoint returns 403. When it is configured,
    callers must present ``Authorization: Bearer <token>``.
    """
    configured = (settings.approval_token or "").strip()
    if not configured:
        raise HTTPException(
            status_code=403,
            detail={
                "error_code": "authorization_not_configured",
                "safe_description": "Approval authorization is not configured.",
            },
        )

    header = request.headers.get("authorization", "")
    scheme, _, provided = header.partition(" ")
    if scheme.lower() != "bearer" or not provided.strip():
        raise HTTPException(
            status_code=401,
            detail={
                "error_code": "authorization_required",
                "safe_description": "A bearer token is required for approval actions.",
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not hmac.compare_digest(provided.strip(), configured):
        raise HTTPException(
            status_code=403,
            detail={
                "error_code": "authorization_denied",
                "safe_description": "The supplied approval token is not valid.",
            },
        )

    return AuthorizationContext(actor_id="approval-token", actor_role="approver")


def _run_workflow(state: EngineeringExecutionState) -> None:
    try:
        workflow.invoke(state)
    except Exception as exc:
        logger.exception(
            "Workflow failed for execution %s (%s)",
            state.execution_id,
            type(exc).__name__,
        )
        store.fail_workflow(
            state,
            category="workflow",
            safe_description="The requirements workflow failed before it could produce a complete report.",
        )


@app.get("/health")
def health() -> dict[str, Any]:
    """Report non-secret runtime configuration for the frontend status panel.

    Tool availability is determined by actually validating that the configured
    executable exists and is resolvable, not merely by checking whether an
    environment variable is populated.
    """
    freecad_ok, freecad_err = _freecad_configured()
    gmsh_ok, gmsh_err = _gmsh_configured()
    ccx_ok, ccx_err = _calculix_configured()
    openfoam_ok, openfoam_err = _openfoam_configured()

    tools = {
        "sculta": _sculta_configured(),
        "freecad": freecad_ok,
        "gmsh": gmsh_ok,
        "openfoam": openfoam_ok,
        "calculix": ccx_ok,
    }

    result = {
        "status": "ok",
        "service": "orchestration",
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "knowledge_api_configured": bool(settings.knowledge_url),
        "approvals_configured": bool((settings.approval_token or "").strip()),
        "tools": tools,
    }

    # Add actionable diagnostics for unavailable tools (no secrets exposed).
    diagnostics = {}
    if not freecad_ok:
        diagnostics["freecad"] = freecad_err
    if not gmsh_ok:
        diagnostics["gmsh"] = gmsh_err
    if not openfoam_ok:
        diagnostics["openfoam"] = openfoam_err
    if not ccx_ok:
        diagnostics["calculix"] = ccx_err
    if diagnostics:
        result["tool_diagnostics"] = diagnostics

    return result


def _sculta_configured() -> bool:
    try:
        from ..tools.sculta import discover_sculta_executable

        return bool(discover_sculta_executable(settings.sculta_cmd))
    except (FileNotFoundError, OSError, ValueError):
        return False


def _freecad_configured() -> tuple[bool, str | None]:
    """Return (available, error_reason) for FreeCAD.

    Validates that the configured executable actually exists on disk.
    """
    try:
        from ..tools.freecad import discover_freecad_executable

        discover_freecad_executable(settings.freecad_cmd)
        return True, None
    except (FileNotFoundError, OSError, ValueError) as exc:
        return False, str(exc)


def _gmsh_configured() -> tuple[bool, str | None]:
    """Return (available, error_reason) for Gmsh.

    Validates that the configured executable actually exists on disk.
    """
    try:
        from ..tools.gmsh import discover_gmsh_executable

        discover_gmsh_executable(settings.gmsh_cmd)
        return True, None
    except (FileNotFoundError, OSError, ValueError) as exc:
        return False, str(exc)


def _calculix_configured() -> tuple[bool, str | None]:
    """Return (available, error_reason) for CalculiX CCX.

    Validates that the configured executable actually exists on disk.
    """
    try:
        from ..tools.calculix import discover_calculix_executable

        discover_calculix_executable(settings.ccx_cmd)
        return True, None
    except (FileNotFoundError, OSError, ValueError) as exc:
        return False, str(exc)


def _openfoam_configured() -> tuple[bool, str | None]:
    """Return (available, error_reason) for OpenFOAM via WSL.

    Validates wsl.exe, the distribution name, and the bashrc path.
    """
    try:
        from ..tools.openfoam import (
            _discover_wsl_executable,
            _configured_distribution,
            _configured_bashrc,
        )

        _discover_wsl_executable(settings.openfoam_wsl_exe)
        _configured_distribution(settings.openfoam_wsl_distro)
        _configured_bashrc(settings.openfoam_bashrc)
        return True, None
    except (FileNotFoundError, OSError, ValueError) as exc:
        return False, str(exc)


@app.post("/api/v1/requirements/chat")
def chat_requirements(request: RequirementsChatRequest) -> RequirementsStateResponse:
    """Interpret one conversational turn with the configured LLM.

    The LLM output is schema-constrained; canonical state changes, provenance,
    validation, conflicts, and approval summary are deterministic.
    """
    try:
        llm = create_llm_provider_with_fallback(settings)
        agent = RequirementsConversationAgent(llm)
        return agent.chat(request)
    except LLMConfigurationError:
        logger.exception("Requirements assistant LLM is not configured")
        raise HTTPException(
            status_code=503,
            detail={
                "error_code": "llm_not_configured",
                "safe_description": (
                    "No language model provider is configured for the requirements assistant. "
                    "No requirements were changed."
                ),
            },
        )
    except LLMProviderError:
        logger.exception("Requirements assistant LLM provider failed")
        raise HTTPException(
            status_code=502,
            detail={
                "error_code": "llm_provider_unavailable",
                "safe_description": (
                    "The configured language model could not process the request. "
                    + (
                        "Check that the configured model supports image input, then retry with a vision-capable model. "
                        "No requirements were changed."
                        if request.images else
                        "Your message was saved and no requirements were changed; retry when the model is available."
                    )
                ),
            },
        )
    except InvalidAssistantResponseError:
        logger.exception("Requirements assistant returned schema-invalid output")
        raise HTTPException(
            status_code=502,
            detail={
                "error_code": "llm_invalid_response",
                "safe_description": (
                    "The language model response did not match the requirements schema after "
                    "a repair attempt. No requirements were changed."
                ),
            },
        )
    except Exception:
        logger.exception("Requirements assistant chat failed")
        raise HTTPException(
            status_code=500,
            detail={
                "error_code": "requirements_chat_failed",
                "safe_description": (
                    "The requirements assistant could not complete the request. No requirements "
                    "were changed."
                ),
            },
        )


@app.post("/api/v1/requirements/validate")
def validate_requirements(request: RequirementsValidateRequest) -> RequirementsStateResponse:
    """Deterministically validate canonical requirements without calling an LLM."""
    try:
        return validate_requirements_state(request)
    except Exception:
        logger.exception("Requirements validation failed")
        raise HTTPException(
            status_code=500,
            detail={
                "error_code": "requirements_validation_failed",
                "safe_description": (
                    "Requirements validation could not be completed. No approval state was changed."
                ),
            },
        )


@app.post("/api/v1/executions", status_code=202)
def submit_execution(
    request: CreateExecutionRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, str]:
    design_specification = dict(request.design_specification)
    if request.approval is not None:
        # Gate conversational submissions on the exact approved requirements
        # version. The hash is recomputed from the submitted snapshot, so a spec
        # edited after approval is rejected instead of silently executed.
        try:
            snapshot = RequirementsSnapshot.model_validate(request.approval.snapshot)
        except ValidationError:
            raise HTTPException(
                status_code=409,
                detail={
                    "error_code": "approval_snapshot_invalid",
                    "safe_description": (
                        "The approved requirements snapshot is invalid. Approve a validated "
                        "requirements version before launching the workflow."
                    ),
                },
            )
        try:
            validated = validate_approval_snapshot(
                snapshot,
                approved_spec_hash=request.approval.spec_hash,
                approved_mode=request.approval.mode,
            )
        except ApprovalVersionMismatchError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "error_code": "approval_version_mismatch",
                    "safe_description": str(exc),
                },
            )
        except RequirementsNotReadyError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "error_code": "requirements_not_ready",
                    "safe_description": str(exc),
                    "unresolved_issues": exc.issues,
                },
            )
        design_specification = build_approved_design_specification(
            validated,
            request.design_specification,
            approved_at=request.approval.approved_at,
        )
    else:
        # The approval marker is server-issued proof that the canonical
        # requirements snapshot was hash-verified. Never trust a client-supplied
        # copy on unapproved submissions.
        design_specification.pop("requirements_approval", None)

    now = datetime.now(timezone.utc)
    state = EngineeringExecutionState(
        user_request=request.user_request,
        design_specification=design_specification,
        status=ExecutionStatus.QUEUEd,
        workflow_id=WORKFLOW_ID,
        workflow_version=WORKFLOW_VERSION,
        state_schema_version=STATE_SCHEMA_VERSION,
        thread_id=None,
        timestamps={"created": now, "updated": now},
    )
    state.thread_id = state.execution_id
    store.save(state)
    background_tasks.add_task(_run_workflow, state)
    return {
        "execution_id": state.execution_id,
        "status": state.status.value,
    }


@app.get("/api/v1/executions/{execution_id}")
def get_execution(execution_id: str) -> EngineeringExecutionState:
    state = store.get(execution_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Execution not found")
    return state


@app.get("/api/v1/executions/{execution_id}/results")
def get_results(execution_id: str) -> dict[str, Any]:
    state = store.get(execution_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Execution not found")
    return state.final_result


@app.get("/api/v1/executions/{execution_id}/trace")
def get_trace(execution_id: str) -> dict[str, Any]:
    state = store.get(execution_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Execution not found")
    return {
        "execution_id": state.execution_id,
        "workflow_id": state.workflow_id,
        "trace": state.trace,
    }


@app.get("/api/v1/executions/{execution_id}/checkpoints")
def list_checkpoints(execution_id: str) -> dict[str, Any]:
    state = store.get(execution_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Execution not found")
    records = checkpoint_service.list(execution_id)
    return {
        "execution_id": execution_id,
        "checkpoints": [
            record.model_dump(mode="json")
            for record in records
        ],
    }


@app.get("/api/v1/executions/{execution_id}/recovery")
def get_recovery_status(execution_id: str) -> dict[str, Any]:
    reconciled = store.reconcile_expired_resume_leases()
    state = store.get(execution_id)
    if state is None:
        raise HTTPException(status_code=404, detail={"error_code": "execution_not_found", "safe_description": "Execution not found."})
    checkpoints = checkpoint_service.list(execution_id)
    latest = checkpoints[-1].model_dump(mode="json") if checkpoints else None
    lease = store.get_active_lease(execution_id)
    history = store.get_resume_history(execution_id)
    lease_status = None
    if lease:
        lease_status = {
            "execution_id": lease.execution_id,
            "resume_id": lease.resume_id,
            "fencing_generation": lease.fencing_generation,
            "expires_at": lease.expires_at.isoformat(),
            "claimed_at": lease.claimed_at.isoformat(),
            "heartbeat_at": lease.heartbeat_at.isoformat(),
            "attempt_number": lease.attempt_number,
            "status": lease.status.value,
        }
    return {
        "execution_id": execution_id,
        "execution_status": state.status.value,
        "latest_checkpoint": latest,
        "active_lease": lease_status,
        "resume_attempt_history": history,
        "reconciled_expired_leases": reconciled,
        "retry_policy": "A failed or interrupted attempt may be retried only after ownership and operation outcome reconciliation.",
    }


@app.post("/api/v1/executions/{execution_id}/resume")
def resume_execution(
    execution_id: str,
    request: ResumeExecutionRequest,
    response: Response,
) -> dict[str, Any]:
    try:
        result = resume_service.resume(
            execution_id=execution_id,
            checkpoint_id=request.checkpoint_id,
            idempotency_key=request.idempotency_key,
        )
    except ResumeNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ForeignCheckpointError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CheckpointIncompatibleError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CorruptCheckpointError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except NonResumableCheckpointError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TerminalExecutionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ResumeConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "resume_conflict", "safe_description": "The resume request conflicts with existing ownership or input data."},
        ) from exc
    except ActiveResumeConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "active_resume_conflict", "safe_description": "Another resume operation owns this execution."},
        ) from exc
    except StaleCheckpointResumeError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "stale_checkpoint", "safe_description": "The checkpoint is no longer the latest permitted checkpoint."},
        ) from exc

    status_code = 200
    if result.resume_status.value in {"requested", "running"}:
        status_code = 202
    elif result.resume_status.value == "failed":
        status_code = 422
    response.status_code = status_code

    return {
        "execution_id": result.execution_id,
        "checkpoint_id": result.checkpoint_id,
        "resume_status": result.resume_status.value,
        "outcome": result.outcome,
        "http_status": status_code,
    }


@app.post("/api/v1/executions/{execution_id}/cancel")
def cancel_execution(execution_id: str) -> dict[str, str]:
    try:
        state = store.cancel_execution_atomic(execution_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail={"error_code": "execution_not_found", "safe_description": "Execution not found."}) from exc
    except TerminalExecutionError as exc:
        raise HTTPException(status_code=409, detail={"error_code": "execution_terminal", "safe_description": "Execution cannot be cancelled."}) from exc
    except PersistenceLockedError as exc:
        raise HTTPException(status_code=409, detail={"error_code": "cancel_locked", "safe_description": "Cancellation is temporarily locked."}) from exc
    return {"execution_id": execution_id, "status": state.status.value}


def _artifact_root() -> Path:
    return (Path(settings.db_path).parent / "cfd_artifacts").resolve()


def _resolve_artifact_file(artifact: dict[str, Any] | None) -> tuple[Path | None, str | None]:
    """Resolve and integrity-check one recorded artifact relative to the artifact root."""

    if not isinstance(artifact, dict):
        return None, None
    relative_path = artifact.get("relative_path")
    if not isinstance(relative_path, str) or not relative_path.strip():
        return None, None
    root = _artifact_root()
    try:
        path = (root / Path(relative_path)).resolve()
    except (OSError, ValueError):
        return None, None
    if not path.is_file() or not path.is_relative_to(root):
        return None, None
    expected_sha = artifact.get("sha256")
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if isinstance(expected_sha, str) and expected_sha and expected_sha != actual_sha:
        return None, actual_sha
    return path, actual_sha


def _canonical_geometry_provenance(geometry_result: dict[str, Any]) -> dict[str, Any]:
    return {
        "geometry_engine": geometry_result.get("engine", "sculta"),
        "geometry_engine_version": geometry_result.get("engine_version"),
        "geometry_spec_version": geometry_result.get("schema_version"),
        "geometry_id": geometry_result.get("geometry_id"),
        "geometry_specification_sha256": geometry_result.get("specification_sha256"),
        "source_step_sha256": geometry_result.get("step_sha256"),
        "source_glb_sha256": geometry_result.get("glb_sha256"),
    }


@app.get("/api/v1/executions/{execution_id}/geometry")
def get_geometry(execution_id: str) -> dict[str, Any]:
    """Return the canonical geometry metadata, validation, inventory and provenance."""

    state = store.get(execution_id)
    if state is None:
        raise HTTPException(status_code=404, detail={"error_code": "execution_not_found", "safe_description": "Execution not found."})
    geometry_result = state.geometry_result if isinstance(state.geometry_result, dict) else None
    provenance = None
    if geometry_result is not None and geometry_result.get("status") == "succeeded":
        provenance = _canonical_geometry_provenance(geometry_result)
    return {
        "execution_id": execution_id,
        "geometry_status": geometry_result.get("status") if geometry_result else "not_generated",
        "geometry_id": geometry_result.get("geometry_id") if geometry_result else None,
        "geometry_kind": geometry_result.get("geometry_kind") if geometry_result else None,
        "specification": state.geometry_specification,
        "geometry_result": geometry_result,
        "geometry_provenance": provenance,
        "metadata": geometry_result.get("metadata") if geometry_result else None,
        "features": geometry_result.get("features") if geometry_result else None,
        "validation_report": geometry_result.get("validation_report") if geometry_result else None,
        "assumptions": geometry_result.get("assumptions") if geometry_result else None,
        "approval_required": geometry_result.get("approval_required") if geometry_result else None,
        "artifacts": {
            "step": f"/api/v1/executions/{execution_id}/artifacts/step",
            "glb": f"/api/v1/executions/{execution_id}/artifacts/glb",
        },
    }


def _resolve_geometry_artifact(
    state: EngineeringExecutionState,
    *,
    key: Literal["step", "glb"],
) -> FileResponse:
    geometry_result = state.geometry_result if isinstance(state.geometry_result, dict) else None
    artifact_root = _artifact_root()

    if geometry_result is not None:
        artifact_key = "step_artifact" if key == "step" else "glb_artifact"
        hash_key = "step_sha256" if key == "step" else "glb_sha256"
        artifact = geometry_result.get(artifact_key)
        if geometry_result.get("status") == "succeeded" and isinstance(artifact, dict):
            file_path, actual_sha = _resolve_artifact_file(artifact)
            if file_path is None:
                if actual_sha is not None and actual_sha != artifact.get("sha256"):
                    raise HTTPException(
                        status_code=409,
                        detail={"error_code": "geometry_artifact_integrity_error", "safe_description": "Recorded geometry artifact hash does not match the file on disk."},
                    )
                raise HTTPException(
                    status_code=404,
                    detail={"error_code": f"{key}_artifact_not_found", "safe_description": f"Canonical geometry {key.upper()} artifact was not found."},
                )
            expected_sha = geometry_result.get(hash_key) or artifact.get("sha256")
            if expected_sha and actual_sha != expected_sha:
                raise HTTPException(
                    status_code=409,
                    detail={"error_code": "geometry_artifact_integrity_error", "safe_description": "Recorded geometry artifact hash does not match its provenance."},
                )
            return FileResponse(
                path=str(file_path),
                media_type="application/step" if key == "step" else "model/gltf-binary",
                filename=f"{state.execution_id}-{geometry_result.get('geometry_id') or 'geometry'}.{key}",
            )
        if geometry_result.get("status") in {"failed", "needs_clarification", "degraded"}:
            raise HTTPException(
                status_code=404,
                detail={"error_code": f"{key}_artifact_not_found", "safe_description": f"No validated canonical geometry {key.upper()} artifact exists for this execution."},
            )

    # Legacy executions (before canonical geometry) only: select a geometry
    # artifact from geometry-producing tool executions, never an arbitrary file.
    suffix = ".step" if key == "step" else ".glb"
    preferred_tools = ("sculta",) if key == "glb" else ("sculta", "freecad")
    candidates: list[dict[str, Any]] = []
    for tool_name in preferred_tools:
        for tool_exec in state.tool_executions:
            if tool_exec.get("tool") != tool_name:
                continue
            operation = str(tool_exec.get("operation", ""))
            if tool_name == "freecad" and "geometry" not in operation and not operation.startswith("create_"):
                continue
            for artifact in tool_exec.get("artifacts", []):
                if isinstance(artifact, dict) and str(artifact.get("relative_path", "")).lower().endswith(suffix):
                    candidates.append(artifact)
    for artifact in candidates:
        file_path, _ = _resolve_artifact_file(artifact)
        if file_path is not None:
            return FileResponse(
                path=str(file_path),
                media_type="application/step" if key == "step" else "model/gltf-binary",
                filename=f"{state.execution_id}.{key}",
            )

    raise HTTPException(
        status_code=404,
        detail={"error_code": f"{key}_artifact_not_found", "safe_description": f"No {key.upper()} artifact found for this execution."},
    )


@app.get("/api/v1/executions/{execution_id}/artifacts/step")
def download_step_artifact(execution_id: str) -> FileResponse:
    """Download the STEP artifact tied to the current canonical geometry."""

    state = store.get(execution_id)
    if state is None:
        raise HTTPException(status_code=404, detail={"error_code": "execution_not_found", "safe_description": "Execution not found."})
    return _resolve_geometry_artifact(state, key="step")


@app.get("/api/v1/executions/{execution_id}/artifacts/glb")
def download_glb_artifact(execution_id: str) -> FileResponse:
    """Download the GLB artifact tied to the current canonical geometry."""

    state = store.get(execution_id)
    if state is None:
        raise HTTPException(status_code=404, detail={"error_code": "execution_not_found", "safe_description": "Execution not found."})
    return _resolve_geometry_artifact(state, key="glb")


def _approval_public(request: Any) -> dict[str, Any]:
    return {
        "approval_id": request.approval_id,
        "execution_id": request.execution_id,
        "checkpoint_id": request.checkpoint_id,
        "checkpoint_generation": request.checkpoint_generation,
        "workflow_id": request.workflow_id,
        "workflow_version": request.workflow_version,
        "action_type": request.action_type,
        "action_description": request.action_description,
        "rationale": request.rationale,
        "created_at": request.created_at.isoformat(),
        "expires_at": request.expires_at.isoformat(),
        "status": request.status.value,
        "requested_by": request.requested_by,
    }


@app.post("/api/v1/executions/{execution_id}/approvals", status_code=201)
def create_approval(
    execution_id: str,
    request: CreateApprovalRequest,
    actor: AuthorizationContext = Depends(get_authorization_context),
) -> dict[str, Any]:
    try:
        approval = approval_service.create(
            execution_id=execution_id,
            checkpoint_id=request.checkpoint_id,
            action_type=request.action_type,
            action_description=request.action_description,
            rationale=request.rationale,
            inputs=request.inputs,
            assumptions=request.assumptions,
            resources=request.resources,
            risks=request.risks,
            expires_at=request.expires_at,
            actor=actor,
        )
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "execution_or_checkpoint_not_found", "safe_description": "Execution or checkpoint not found."},
        ) from exc
    except ApprovalConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "approval_conflict", "safe_description": str(exc)},
        ) from exc
    except ApprovalExpiredError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error_code": "invalid_expiration", "safe_description": "Approval expiration must be in the future."},
        ) from exc
    except ApprovalChecksumError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error_code": "checksum_validation_failed", "safe_description": "Approval input checksum validation failed."},
        ) from exc
    return _approval_public(approval)


@app.get("/api/v1/executions/{execution_id}/approvals")
def list_approvals(
    execution_id: str,
    actor: AuthorizationContext = Depends(get_authorization_context),
) -> dict[str, Any]:
    try:
        approvals = approval_service.list(execution_id)
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "execution_not_found", "safe_description": "Execution not found."},
        ) from exc
    return {
        "execution_id": execution_id,
        "approvals": [_approval_public(item) for item in approvals],
    }


@app.get("/api/v1/approvals/{approval_id}")
def get_approval(
    approval_id: str,
    actor: AuthorizationContext = Depends(get_authorization_context),
) -> dict[str, Any]:
    try:
        approval = approval_service.get(approval_id)
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "approval_not_found", "safe_description": "Approval not found."},
        ) from exc
    return _approval_public(approval)


@app.post("/api/v1/approvals/{approval_id}/decision")
def submit_approval_decision(
    approval_id: str,
    request: ApprovalDecisionRequest,
    actor: AuthorizationContext = Depends(get_authorization_context),
) -> dict[str, Any]:
    try:
        decision = ApprovalDecisionValue(request.decision)
        record = approval_service.submit_decision(
            approval_id=approval_id,
            decision=decision,
            reason=request.reason,
            idempotency_key=request.idempotency_key,
            actor=actor,
        )
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "approval_not_found", "safe_description": "Approval not found."},
        ) from exc
    except ApprovalExpiredError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "approval_expired", "safe_description": "Approval has expired."},
        ) from exc
    except ApprovalConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "approval_decision_conflict", "safe_description": "Approval lifecycle or idempotency conflict."},
        ) from exc
    except ApprovalLifecycleError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "invalid_approval_transition", "safe_description": "Approval is not in a valid state for this decision."},
        ) from exc
    approval = approval_service.get(approval_id)
    return {
        "approval_id": approval_id,
        "execution_id": record.execution_id,
        "checkpoint_id": approval.checkpoint_id,
        "approval_status": approval.status.value,
        "decision": record.decision.value,
        "reason": record.reason,
        "actor_id": record.actor_id,
        "actor_role": record.actor_role,
        "idempotency_key": record.idempotency_key,
        "decided_at": record.decided_at.isoformat(),
    }


@app.post("/api/v1/approvals/{approval_id}/resume")
def resume_approved_action(
    approval_id: str,
    request: ResumeApprovedRequest,
    actor: AuthorizationContext = Depends(get_authorization_context),
) -> dict[str, Any]:
    try:
        receipt = approval_service.resume(
            approval_id=approval_id,
            idempotency_key=request.idempotency_key,
            actor=actor,
        )
    except ApprovalNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "approval_not_found", "safe_description": "Approval not found."},
        ) from exc
    except ApprovalExpiredError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "approval_expired", "safe_description": "Approval has expired."},
        ) from exc
    except ApprovalChecksumError as exc:
        raise HTTPException(
            status_code=422,
            detail={"error_code": "checksum_validation_failed", "safe_description": "Approval inputs no longer match their checksum."},
        ) from exc
    except ApprovalConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "approval_resume_conflict", "safe_description": "Approval resume conflict or stale checkpoint."},
        ) from exc
    except ApprovalLifecycleError as exc:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "invalid_approval_transition", "safe_description": "Approval is not eligible for resume."},
        ) from exc
    approval = approval_service.get(approval_id)
    return {
        "approval_id": approval_id,
        "execution_id": approval.execution_id,
        "checkpoint_id": approval.checkpoint_id,
        "approval_status": approval.status.value,
        "result": receipt,
    }


def run() -> None:
    uvicorn.run("orchestration.api.main:app", host="127.0.0.1", port=8000)
