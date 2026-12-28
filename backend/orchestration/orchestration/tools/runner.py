from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import os
import signal
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..state.models import ExternalOperationStatus
from ..state.persistence import ExecutionStore
from .registry import ToolRegistry


class ToolOperationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_id: str = Field(min_length=1)
    operation_key: str = Field(min_length=1)
    tool_id: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    requesting_agent: str = Field(min_length=1)
    inputs: dict[str, Any] = Field(default_factory=dict)
    input_artifacts: dict[str, ArtifactReference] = Field(default_factory=dict)
    fencing_generation: int = Field(default=0, ge=0)


class ArtifactReference(BaseModel):
    relative_path: str = Field(min_length=1)
    media_type: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    operation_id: str
    attempt_id: str

    @field_validator("relative_path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        posix_path = PurePosixPath(value)
        windows_path = PureWindowsPath(value)
        if (
            "\\" in value
            or posix_path.is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or ".." in posix_path.parts
            or "." in posix_path.parts
        ):
            raise ValueError("Artifact references must be normalized relative paths.")
        return value


class ToolExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: str
    execution_id: str
    operation_key: str
    attempt_id: str
    tool_id: str
    tool_version: str
    operation: str
    status: Literal[
        "succeeded", "failed", "timed_out", "cancelled", "unknown", "requested", "pending", "running"
    ]
    fencing_generation: int
    input_checksum: str
    started_at: datetime
    finished_at: datetime
    elapsed_seconds: float = Field(ge=0)
    outputs: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[ArtifactReference] = Field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    error: str | None = None
    manifest_ref: str | None = None


@dataclass(frozen=True)
class LocalOperationConfig:
    """Fixed arguments and limits for one explicitly allow-listed operation."""

    argv: tuple[str, ...]
    timeout_seconds: float = 300.0
    max_input_bytes: int = 5_000_000
    max_output_bytes: int = 1_000_000
    max_artifact_bytes: int = 100_000_000
    environment: dict[str, str] = field(default_factory=dict)
    retry_safe: bool = False
    result_prefix: str | None = None
    output_model: type[BaseModel] | None = None
    input_artifacts: dict[str, str] = field(default_factory=dict)
    required_artifacts: tuple[str, ...] = ()
    append_operation_workspace_arg: bool = False

    def __post_init__(self) -> None:
        if not self.argv or any(not isinstance(arg, str) for arg in self.argv):
            raise ValueError("An operation must have a non-empty fixed argument list.")
        if self.timeout_seconds <= 0 or self.max_input_bytes <= 0 or self.max_output_bytes <= 0 or self.max_artifact_bytes <= 0:
            raise ValueError("Operation limits must be positive.")
        for artifact_key, filename in self.input_artifacts.items():
            if (
                not artifact_key
                or not filename
                or filename in {".", ".."}
                or "/" in filename
                or "\\" in filename
            ):
                raise ValueError("Staged input artifacts require a key and a plain safe filename.")
        if any(not name or name in {".", ".."} or "/" in name or "\\" in name for name in self.required_artifacts):
            raise ValueError("Required operation artifacts must be plain safe filenames.")


@dataclass(frozen=True)
class LocalExecutableAdapter:
    tool_id: str
    executable: str
    allowed_agents: set[str]
    operations: dict[str, LocalOperationConfig]
    version: str = "1"

    def __post_init__(self) -> None:
        if not self.tool_id or not self.executable or not self.allowed_agents or not self.operations:
            raise ValueError("Adapters require an id, executable, authorized agents, and operations.")


class ToolRunner:
    def __init__(
        self,
        registry: ToolRegistry,
        store: ExecutionStore,
        artifact_root: str | Path,
    ) -> None:
        self.registry = registry
        self.store = store
        self.artifact_root = Path(artifact_root).resolve()
        self.artifact_root.mkdir(parents=True, exist_ok=True)

    async def execute(self, request: ToolOperationRequest) -> ToolExecutionResult:
        adapter = self.registry.get_adapter(request.tool_id)
        if request.requesting_agent not in adapter.allowed_agents:
            raise PermissionError(
                f"Agent '{request.requesting_agent}' is not authorized for tool '{request.tool_id}'."
            )
        operation_config = adapter.operations.get(request.operation)
        if operation_config is None:
            raise ValueError(f"Operation '{request.operation}' is not allow-listed for '{request.tool_id}'.")
        self._validate_input_artifacts(request, operation_config)
        executable = Path(adapter.executable)
        if not executable.is_absolute() or not executable.is_file():
            raise ValueError("Configured tool executable must be an existing absolute file path.")

        canonical_request = {
            "request": request.model_dump(mode="json"),
            "tool_version": adapter.version,
            "executable": str(executable.resolve()),
            "argv": operation_config.argv,
            "timeout_seconds": operation_config.timeout_seconds,
            "max_input_bytes": operation_config.max_input_bytes,
            "max_output_bytes": operation_config.max_output_bytes,
            "max_artifact_bytes": operation_config.max_artifact_bytes,
            "environment": operation_config.environment,
            "retry_safe": operation_config.retry_safe,
            "result_prefix": operation_config.result_prefix,
            "output_model": (
                f"{operation_config.output_model.__module__}.{operation_config.output_model.__qualname__}"
                if operation_config.output_model is not None else None
            ),
            "input_artifacts": operation_config.input_artifacts,
            "required_artifacts": operation_config.required_artifacts,
            "append_operation_workspace_arg": operation_config.append_operation_workspace_arg,
        }
        canonical_request["request"].pop("fencing_generation")
        input_bytes = json.dumps(
            request.inputs, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        if len(input_bytes) > operation_config.max_input_bytes:
            raise ValueError("Tool input exceeds the configured size limit.")
        checksum = hashlib.sha256(
            json.dumps(canonical_request, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        attempt_id = str(uuid4())
        record = self.store.record_external_operation(
            execution_id=request.execution_id,
            operation_key=request.operation_key,
            operation_type=f"{request.tool_id}:{request.operation}",
            input_checksum=checksum,
            status=ExternalOperationStatus.PENDING.value,
            fencing_generation=request.fencing_generation,
            attempt_id=attempt_id,
            allow_new_attempt=operation_config.retry_safe,
        )
        if record.status == ExternalOperationStatus.SUCCEEDED.value:
            return self._load_manifest(record.result_ref)
        if record.status != ExternalOperationStatus.PENDING.value:
            if record.result_ref:
                return self._load_manifest(record.result_ref)
            return self._result_from_record(record, request, checksum)
        operation_root = (self.artifact_root / record.operation_id / record.attempt_id).resolve()
        if not operation_root.is_relative_to(self.artifact_root):
            raise ValueError("Resolved tool workspace escapes the artifact root.")
        if not self.store.update_external_operation(
            request.execution_id,
            request.operation_key,
            request.fencing_generation,
            ExternalOperationStatus.RUNNING,
            expected_status=ExternalOperationStatus.PENDING.value,
        ):
            latest = self.store.get_external_operation(request.execution_id, request.operation_key)
            if latest.status == ExternalOperationStatus.SUCCEEDED.value:
                return self._load_manifest(latest.result_ref)
            return self._result_from_record(latest, request, checksum)

        try:
            operation_root.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            self.store.update_external_operation(
                request.execution_id,
                request.operation_key,
                request.fencing_generation,
                ExternalOperationStatus.UNKNOWN,
                expected_status=ExternalOperationStatus.RUNNING.value,
            )
            latest = self.store.get_external_operation(request.execution_id, request.operation_key)
            result = self._result_from_record(latest, request, checksum)
            result.error = f"Could not create the private tool workspace: {exc}"
            return result
        started = datetime.now(timezone.utc)
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        process: asyncio.subprocess.Process | None = None
        try:
            self._stage_input_artifacts(request, operation_config, operation_root)
            process = await asyncio.create_subprocess_exec(
                adapter.executable,
                *operation_config.argv,
                *((str(operation_root),) if operation_config.append_operation_workspace_arg else ()),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=operation_root,
                env=self._controlled_environment(operation_config.environment),
                **self._process_group_options(),
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                self._communicate_bounded(
                    process,
                    input_bytes,
                    operation_config.max_output_bytes,
                ),
                timeout=operation_config.timeout_seconds,
            )
            stdout = stdout_bytes.decode("utf-8", errors="replace")
            stderr = stderr_bytes.decode("utf-8", errors="replace")
            if process.returncode != 0:
                return self._finish(
                    request, record, checksum, started, start_time, "failed", stdout, stderr,
                    f"Tool exited with code {process.returncode}.", operation_root, operation_config, tool_version=adapter.version,
                )
            output_text = stdout
            if operation_config.result_prefix:
                output_lines = [
                    line[len(operation_config.result_prefix):].strip()
                    for line in stdout.splitlines()
                    if line.startswith(operation_config.result_prefix)
                ]
                if not output_lines:
                    return self._finish(
                        request, record, checksum, started, start_time, "failed", stdout, stderr,
                        "Tool output did not contain its configured result marker.",
                        operation_root, operation_config, tool_version=adapter.version,
                    )
                output_text = output_lines[-1]
            try:
                outputs = json.loads(output_text)
            except json.JSONDecodeError as exc:
                return self._finish(
                    request, record, checksum, started, start_time, "failed", stdout, stderr,
                    f"Tool stdout was not valid JSON: {exc.msg}.", operation_root, operation_config, tool_version=adapter.version,
                )
            if not isinstance(outputs, dict):
                return self._finish(
                    request, record, checksum, started, start_time, "failed", stdout, stderr,
                    "Tool JSON output must be an object.", operation_root, operation_config, tool_version=adapter.version,
                )
            if operation_config.output_model is not None:
                try:
                    outputs = operation_config.output_model.model_validate(outputs).model_dump(mode="json")
                except ValidationError as exc:
                    return self._finish(
                        request, record, checksum, started, start_time, "failed", stdout, stderr,
                        f"Tool JSON output did not match its result schema: {exc.errors(include_url=False)}",
                        operation_root, operation_config, tool_version=adapter.version,
                    )
            return self._finish(
                request, record, checksum, started, start_time, "succeeded", stdout, stderr,
                None, operation_root, operation_config, outputs, tool_version=adapter.version,
            )
        except asyncio.TimeoutError:
            if process is not None:
                await self._terminate_process_tree(process)
            return self._finish(
                request, record, checksum, started, start_time, "timed_out", "", "",
                f"Tool exceeded its {operation_config.timeout_seconds:g}s timeout.",
                operation_root, operation_config, persisted_status=ExternalOperationStatus.UNKNOWN,
                tool_version=adapter.version,
            )
        except asyncio.CancelledError:
            if process is not None:
                await self._terminate_process_tree(process)
            self._finish(
                request, record, checksum, started, start_time, "cancelled", "", "",
                "Tool execution was cancelled; its external outcome is recorded as unknown.",
                operation_root, operation_config,
                persisted_status=ExternalOperationStatus.UNKNOWN,
                tool_version=adapter.version,
            )
            raise
        except (OSError, ValueError) as exc:
            return self._finish(
                request, record, checksum, started, start_time, "failed", "", "",
                f"Tool launch or output handling failed: {exc}", operation_root, operation_config,
            )

    def _validate_input_artifacts(
        self,
        request: ToolOperationRequest,
        operation_config: LocalOperationConfig,
    ) -> None:
        if set(request.input_artifacts) != set(operation_config.input_artifacts):
            raise ValueError("Input artifact references do not match the operation's allow-listed artifact inputs.")
        for key, reference in request.input_artifacts.items():
            if reference.size_bytes > operation_config.max_artifact_bytes:
                raise ValueError("Input artifact exceeds the operation's configured artifact size limit.")
            parts = PurePosixPath(reference.relative_path).parts
            if len(parts) < 3 or parts[0] != reference.operation_id or parts[1] != reference.attempt_id:
                raise ValueError("Input artifact reference identity does not match its stored operation path.")
            source = self.artifact_root / Path(*parts)
            cursor = self.artifact_root
            for part in parts:
                cursor = cursor / part
                if cursor.is_symlink():
                    raise ValueError("Input artifact references cannot traverse symlinks.")
            resolved = source.resolve(strict=True)
            if not resolved.is_relative_to(self.artifact_root) or not resolved.is_file():
                raise ValueError("Input artifact is missing or outside the artifact root.")
            if resolved.stat().st_size != reference.size_bytes:
                raise ValueError("Input artifact size does not match its reference.")
            digest = self._sha256_file(resolved)
            if digest != reference.sha256:
                raise ValueError("Input artifact checksum does not match its reference.")

    def _stage_input_artifacts(
        self,
        request: ToolOperationRequest,
        operation_config: LocalOperationConfig,
        operation_root: Path,
    ) -> None:
        for key, filename in operation_config.input_artifacts.items():
            reference = request.input_artifacts[key]
            source = self.artifact_root / Path(*PurePosixPath(reference.relative_path).parts)
            target = operation_root / filename
            if not target.resolve().is_relative_to(operation_root.resolve()):
                raise ValueError("Staged input artifact path escapes the private tool workspace.")
            digest_builder = hashlib.sha256()
            size = 0
            with source.open("rb") as source_file, target.open("xb") as target_file:
                while chunk := source_file.read(1024 * 1024):
                    size += len(chunk)
                    if size > operation_config.max_artifact_bytes:
                        raise ValueError("Input artifact exceeds the configured artifact size limit.")
                    digest_builder.update(chunk)
                    target_file.write(chunk)
            if size != reference.size_bytes or digest_builder.hexdigest() != reference.sha256:
                target.unlink(missing_ok=True)
                raise ValueError("Input artifact changed while it was being staged.")

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest_builder = hashlib.sha256()
        with path.open("rb") as source_file:
            while chunk := source_file.read(1024 * 1024):
                digest_builder.update(chunk)
        return digest_builder.hexdigest()

    def _finish(
        self,
        request: ToolOperationRequest,
        record: Any,
        checksum: str,
        started: datetime,
        start_time: float,
        status: str,
        stdout: str,
        stderr: str,
        error: str | None,
        operation_root: Path,
        operation_config: LocalOperationConfig,
        outputs: dict[str, Any] | None = None,
        persisted_status: ExternalOperationStatus | None = None,
        tool_version: str = "1",
    ) -> ToolExecutionResult:
        finished = datetime.now(timezone.utc)
        result = ToolExecutionResult(
            operation_id=record.operation_id,
            execution_id=request.execution_id,
            operation_key=request.operation_key,
            attempt_id=record.attempt_id,
            tool_id=request.tool_id,
            tool_version=tool_version,
            operation=request.operation,
            status=status,
            fencing_generation=request.fencing_generation,
            input_checksum=checksum,
            started_at=started,
            finished_at=finished,
            elapsed_seconds=max(0.0, asyncio.get_running_loop().time() - start_time),
            outputs=outputs or {},
            artifacts=[],
            stdout=stdout,
            stderr=stderr,
            error=error,
        )
        try:
            result.artifacts = self._collect_artifacts(operation_root, record, operation_config.max_artifact_bytes)
            if status == "succeeded":
                found_names = {Path(item.relative_path).name for item in result.artifacts}
                missing = set(operation_config.required_artifacts) - found_names
                if missing:
                    result.status = "failed"
                    result.error = f"Tool completed without required output artifact(s): {', '.join(sorted(missing))}."
                    result.outputs = {}
        except (OSError, ValueError) as exc:
            result.status = "failed"
            result.error = f"Artifact validation failed: {exc}"
            result.outputs = {}
        manifest_path = operation_root / "manifest.json"
        manifest_ref = self._relative_ref(manifest_path)
        result.manifest_ref = manifest_ref
        try:
            manifest_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        except OSError as exc:
            result.status = "unknown"
            result.error = f"Could not persist the operation manifest: {exc}"
            result.manifest_ref = None
            self.store.update_external_operation(
                request.execution_id,
                request.operation_key,
                request.fencing_generation,
                ExternalOperationStatus.UNKNOWN,
                expected_status=ExternalOperationStatus.RUNNING.value,
            )
            return result
        target_status = persisted_status or ExternalOperationStatus(result.status)
        changed = self.store.update_external_operation(
            request.execution_id,
            request.operation_key,
            request.fencing_generation,
            target_status,
            result_ref=manifest_ref,
            expected_status=ExternalOperationStatus.RUNNING.value,
        )
        if not changed:
            result.status = "unknown"
            result.error = "The operation result was not committed because its fencing generation or status changed."
            result.manifest_ref = None
            manifest_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return result

    def _collect_artifacts(self, root: Path, record: Any, max_bytes: int) -> list[ArtifactReference]:
        references: list[ArtifactReference] = []
        total_bytes = 0
        for path in sorted(root.rglob("*")):
            if path.name == "manifest.json":
                continue
            if path.is_symlink():
                raise ValueError(f"Artifact output contains a symlink: {path.name}")
            if any(parent.is_symlink() for parent in path.parents if parent != root.parent):
                raise ValueError(f"Artifact output is inside a symlinked directory: {path.name}")
            if not path.is_file():
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(root.resolve()):
                raise ValueError("Artifact output escapes its private operation directory.")
            size = path.stat().st_size
            total_bytes += size
            if total_bytes > max_bytes:
                raise ValueError("Tool artifacts exceed the configured size limit.")
            digest_builder = hashlib.sha256()
            with path.open("rb") as artifact_file:
                while chunk := artifact_file.read(1024 * 1024):
                    digest_builder.update(chunk)
            digest = digest_builder.hexdigest()
            references.append(
                ArtifactReference(
                    relative_path=self._relative_ref(path),
                    media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                    size_bytes=size,
                    sha256=digest,
                    operation_id=record.operation_id,
                    attempt_id=record.attempt_id,
                )
            )
        return references

    def _relative_ref(self, path: Path) -> str:
        return path.resolve().relative_to(self.artifact_root).as_posix()

    def _load_manifest(self, relative_ref: str | None) -> ToolExecutionResult:
        if not relative_ref:
            raise RuntimeError("A succeeded operation is missing its result manifest.")
        path = (self.artifact_root / relative_ref).resolve()
        if not path.is_relative_to(self.artifact_root) or not path.is_file():
            raise RuntimeError("The stored operation manifest is missing or outside the artifact root.")
        return ToolExecutionResult.model_validate_json(path.read_text(encoding="utf-8"))

    @staticmethod
    async def _communicate_bounded(
        process: asyncio.subprocess.Process,
        input_bytes: bytes,
        max_output_bytes: int,
    ) -> tuple[bytes, bytes]:
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None

        async def drain(stream: asyncio.StreamReader) -> bytes:
            captured = bytearray()
            while chunk := await stream.read(65536):
                remaining = max_output_bytes - len(captured)
                if remaining > 0:
                    captured.extend(chunk[:remaining])
            return bytes(captured)

        stdout_task = asyncio.create_task(drain(process.stdout))
        stderr_task = asyncio.create_task(drain(process.stderr))
        try:
            try:
                process.stdin.write(input_bytes)
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                process.stdin.close()
            await process.wait()
            return await stdout_task, await stderr_task
        except BaseException:
            stdout_task.cancel()
            stderr_task.cancel()
            raise

    @staticmethod
    def _result_from_record(record: Any, request: ToolOperationRequest, checksum: str) -> ToolExecutionResult:
        now = datetime.now(timezone.utc)
        return ToolExecutionResult(
            operation_id=record.operation_id,
            execution_id=request.execution_id,
            operation_key=request.operation_key,
            attempt_id=record.attempt_id,
            tool_id=request.tool_id,
            tool_version="unknown",
            operation=request.operation,
            status=record.status,
            fencing_generation=record.fencing_generation,
            input_checksum=checksum,
            started_at=record.updated_at,
            finished_at=record.updated_at,
            elapsed_seconds=0,
            error="This operation key already has a non-pending record; automatic relaunch is disabled.",
            manifest_ref=record.result_ref,
        )

    @staticmethod
    def _process_group_options() -> dict[str, Any]:
        if os.name == "nt":
            return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        return {"start_new_session": True}

    @staticmethod
    def _controlled_environment(configured: dict[str, str]) -> dict[str, str]:
        required = {
            "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "TEMP", "TMP",
            "PROCESSOR_ARCHITECTURE", "APPDATA", "LOCALAPPDATA", "USERPROFILE",
        }
        environment = {key: value for key, value in os.environ.items() if key.upper() in required}
        environment.update(configured)
        environment.setdefault("LANG", "C.UTF-8")
        environment.setdefault("LC_ALL", "C.UTF-8")
        return environment

    @staticmethod
    async def _terminate_process_tree(process: asyncio.subprocess.Process) -> None:
        try:
            if os.name == "nt":
                if process.returncode is not None:
                    return
                system_root = os.environ.get("SystemRoot")
                taskkill = Path(system_root, "System32", "taskkill.exe") if system_root else None
                if taskkill and taskkill.is_file():
                    try:
                        killer = await asyncio.create_subprocess_exec(
                            str(taskkill), "/PID", str(process.pid), "/T", "/F",
                            stdout=asyncio.subprocess.DEVNULL,
                            stderr=asyncio.subprocess.DEVNULL,
                        )
                        try:
                            await asyncio.wait_for(killer.wait(), timeout=5)
                        except asyncio.TimeoutError:
                            killer.kill()
                            process.kill()
                        else:
                            if killer.returncode != 0:
                                process.kill()
                    except OSError:
                        process.kill()
                else:
                    process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process.returncode is not None:
            return
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except asyncio.TimeoutError:
            process.kill()
            await asyncio.wait_for(process.wait(), timeout=5)
