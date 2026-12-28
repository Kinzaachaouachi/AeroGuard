"""Geometry Generation Agent (seventh domain agent, GEG-01).

The Geometry Agent owns the single canonical geometry specification shared by
CAD, visualization, CFD, FEA and optimization.  It derives that specification
from explicit design inputs, validates engineering/manufacturing constraints,
records assumptions that require approval, and invokes the Sculta geometry
engine through its fixed ToolRunner operation.  It never invents unspecified
critical dimensions, never accepts raw scripts, and does not perform the
responsibilities of the Structures, Materials, Optimization or Validation
agents.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..geometry.spec import (
    GEOMETRY_SPEC_VERSION,
    GeometrySpecValidationReport,
    GeometrySpecificationV1,
    derive_geometry_specification,
    validate_geometry_spec,
)
from ..state.models import AgentResult
from ..tools.sculta import (
    ScultaGeometryMetadata,
    ScultaGeometryResult,
    ScultaGeometryService,
)


@dataclass
class GeometryAgentPlan:
    specification: GeometrySpecificationV1 | None
    validation_report: GeometrySpecValidationReport | None
    issues: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    status: Literal["ready", "needs_clarification", "failed"] = "failed"
    clarification_questions: list[str] = field(default_factory=list)


@dataclass
class GeometryAgentOutcome:
    status: Literal["completed", "degraded", "needs_clarification", "failed"]
    plan: GeometryAgentPlan
    sculta_result: ScultaGeometryResult | None = None
    geometry_result: dict[str, Any] | None = None
    error: str | None = None


class GeometryAgent:
    """Deterministic canonical geometry planning and Sculta orchestration."""

    name = "geometry"
    responsibility = (
        "Derive, validate, and generate one canonical requirement-driven geometry "
        "shared by CAD, visualization, CFD, FEA and optimization."
    )

    def plan(
        self,
        design_specification: dict[str, Any],
        user_request: str = "",
    ) -> GeometryAgentPlan:
        spec, issues, assumptions = derive_geometry_specification(
            design_specification,
            user_request=user_request,
        )
        if spec is None:
            questions: list[str] = []
            if issues:
                questions.append(
                    "Provide explicit geometry dimensions/features or correct the invalid canonical "
                    "geometry specification: " + "; ".join(issues)
                )
            return GeometryAgentPlan(
                specification=None,
                validation_report=None,
                issues=list(issues),
                assumptions=list(assumptions),
                status="needs_clarification",
                clarification_questions=questions,
            )

        report = validate_geometry_spec(spec)
        if report.status == "needs_clarification":
            return GeometryAgentPlan(
                specification=spec,
                validation_report=report,
                issues=list(spec.design_basis.clarification_questions),
                assumptions=list(spec.design_basis.assumptions),
                status="needs_clarification",
                clarification_questions=list(spec.design_basis.clarification_questions),
            )
        if report.status == "failed":
            failed_issues = [
                f"{check.check_id}: {check.summary}"
                for check in report.checks
                if check.status == "failed"
            ]
            return GeometryAgentPlan(
                specification=spec,
                validation_report=report,
                issues=failed_issues,
                assumptions=list(spec.design_basis.assumptions),
                status="failed",
            )
        return GeometryAgentPlan(
            specification=spec,
            validation_report=report,
            issues=[],
            assumptions=list(spec.design_basis.assumptions),
            status="ready",
        )

    async def generate(
        self,
        design_specification: dict[str, Any],
        user_request: str,
        service: ScultaGeometryService,
        *,
        execution_id: str,
        operation_key: str = "geometry-generation",
        requesting_agent: str = "geometry",
        fencing_generation: int = 0,
    ) -> GeometryAgentOutcome:
        plan = self.plan(design_specification, user_request)
        if plan.status != "ready" or plan.specification is None:
            return GeometryAgentOutcome(status=plan.status, plan=plan)

        try:
            sculta_result = await service.generate_geometry(
                execution_id=execution_id,
                operation_key=operation_key,
                requesting_agent=requesting_agent,
                specification=plan.specification,
                fencing_generation=fencing_generation,
            )
        except ValueError as exc:
            # Service-side canonical validation refusal (kept separate from tool failures).
            return GeometryAgentOutcome(
                status="failed",
                plan=plan,
                error=str(exc),
            )

        if (
            sculta_result.execution.status != "succeeded"
            or sculta_result.metadata is None
            or sculta_result.step_artifact is None
            or sculta_result.glb_artifact is None
        ):
            return GeometryAgentOutcome(
                status="failed",
                plan=plan,
                sculta_result=sculta_result,
                error=sculta_result.execution.error
                or "Sculta did not produce validated STEP and GLB artifacts.",
            )

        outcome = GeometryAgentOutcome(
            status="completed",
            plan=plan,
            sculta_result=sculta_result,
        )
        outcome.geometry_result = build_geometry_result_record(
            plan=plan,
            sculta_result=sculta_result,
            operation_key=operation_key,
        )
        return outcome

    def build_agent_result(self, outcome: GeometryAgentOutcome) -> dict[str, Any]:
        """Build the persisted ``AgentResult`` evidence record for the Geometry Agent."""

        spec = outcome.plan.specification
        report = outcome.plan.validation_report
        status_map = {
            "completed": "completed",
            "degraded": "degraded",
            "needs_clarification": "degraded",
            "failed": "failed",
        }
        findings: list[dict[str, Any]] = []
        if spec is not None:
            findings.append({
                "kind": "canonical_geometry_specification",
                "schema_version": GEOMETRY_SPEC_VERSION,
                "geometry_id": spec.geometry_id,
                "geometry_kind": spec.geometry_kind,
                "builder_id": spec.builder_id,
                "dimensions": spec.dimensions.as_dict(),
                "material": spec.material_reference.material_name,
                "feature_count": len(spec.features),
                "features": [
                    {
                        "feature_id": feature.feature_id,
                        "feature_type": feature.feature_type,
                        "quantity": feature.quantity,
                    }
                    for feature in spec.features
                ],
                "assumptions": list(outcome.plan.assumptions),
                "approval_required": spec.design_basis.approval_required,
            })
        if report is not None:
            findings.append({
                "kind": "geometry_validation",
                "status": report.status,
                "summary": report.summary,
                "checks": [check.model_dump(mode="json") for check in report.checks],
            })
        if outcome.geometry_result is not None:
            geometry_result = outcome.geometry_result
            findings.append({
                "kind": "generated_geometry",
                "engine": geometry_result.get("engine"),
                "engine_version": geometry_result.get("engine_version"),
                "schema_version": geometry_result.get("schema_version"),
                "specification_sha256": geometry_result.get("specification_sha256"),
                "step_sha256": geometry_result.get("step_sha256"),
                "glb_sha256": geometry_result.get("glb_sha256"),
                "volume_mm3": geometry_result.get("metadata", {}).get("volume_mm3")
                if isinstance(geometry_result.get("metadata"), dict) else None,
                "topology": geometry_result.get("metadata", {}).get("topology")
                if isinstance(geometry_result.get("metadata"), dict) else None,
                "step_artifact": geometry_result.get("step_artifact"),
                "glb_artifact": geometry_result.get("glb_artifact"),
            })
        if outcome.error:
            findings.append({
                "kind": "geometry_generation_error",
                "error": outcome.error,
            })
        tool_refs = []
        if outcome.sculta_result is not None and outcome.sculta_result.execution.status == "succeeded":
            tool_refs.append(outcome.sculta_result.execution.operation_id)
        limitations = []
        if spec is not None:
            limitations.append(
                "Generated B-rep represents the declared canonical envelope and features; "
                "engineering suitability is not assessed by geometry export alone."
            )
        result = AgentResult(
            task_id="",
            agent=self.name,
            status=status_map.get(outcome.status, "failed"),
            findings=findings,
            assumptions=list(outcome.plan.assumptions),
            limitations=limitations + ([outcome.error] if outcome.error else []),
            unresolved_questions=list(outcome.plan.clarification_questions),
            recommended_next_action=(
                "Review and approve recorded geometry assumptions before downstream release."
                if spec is not None and spec.design_basis.approval_required
                else (
                    "Provide the missing or corrected geometry inputs."
                    if outcome.status in {"needs_clarification", "failed"}
                    else "Consume the canonical STEP/GLB artifacts in CFD, FEA, optimization and visualization."
                )
            ),
            tool_execution_refs=tool_refs,
        )
        return result.model_dump(mode="json")


def build_geometry_result_record(
    *,
    plan: GeometryAgentPlan,
    sculta_result: ScultaGeometryResult,
    operation_key: str,
) -> dict[str, Any]:
    spec = plan.specification
    metadata = sculta_result.metadata
    assert spec is not None and metadata is not None
    execution = sculta_result.execution
    record: dict[str, Any] = {
        "engine": metadata.engine,
        "engine_version": metadata.engine_version,
        "adapter_version": metadata.adapter_version,
        "schema_version": metadata.schema_version,
        "geometry_id": metadata.geometry_id,
        "geometry_kind": metadata.geometry_kind,
        "builder_id": metadata.builder_id,
        "status": "succeeded",
        "operation_key": operation_key,
        "operation_id": execution.operation_id,
        "attempt_id": execution.attempt_id,
        "tool_execution_ref": execution.operation_id,
        "specification_sha256": metadata.specification_sha256,
        "script_sha256": metadata.script_sha256,
        "step_sha256": metadata.step_sha256,
        "glb_sha256": metadata.glb_sha256,
        "step_artifact": sculta_result.step_artifact.model_dump(mode="json")
        if sculta_result.step_artifact else None,
        "glb_artifact": sculta_result.glb_artifact.model_dump(mode="json")
        if sculta_result.glb_artifact else None,
        "script_artifact": sculta_result.script_artifact.model_dump(mode="json")
        if sculta_result.script_artifact else None,
        "features": [feature.model_dump(mode="json") for feature in metadata.features],
        "assumptions": list(plan.assumptions),
        "approval_required": spec.design_basis.approval_required,
        "validation_report": plan.validation_report.model_dump(mode="json")
        if plan.validation_report else None,
        "metadata": metadata.model_dump(mode="json"),
        "specification": spec.model_dump(mode="json"),
    }
    return record


__all__ = [
    "GeometryAgent",
    "GeometryAgentOutcome",
    "GeometryAgentPlan",
    "build_geometry_result_record",
]
