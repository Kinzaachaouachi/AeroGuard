from __future__ import annotations

from ..state.models import CheckpointRecord, EngineeringExecutionState
from .persistence import ExecutionStore


class CheckpointService:
    def __init__(self, store: ExecutionStore) -> None:
        self.store = store

    def create(
        self,
        state: EngineeringExecutionState,
        node_name: str,
    ) -> CheckpointRecord:
        if not state.execution_id:
            raise ValueError("Execution ID is required.")
        if not node_name:
            raise ValueError("Checkpoint node/boundary is required.")
        return self.store.create_checkpoint(state, node_name)

    def list(self, execution_id: str) -> list[CheckpointRecord]:
        return self.store.list_checkpoints(execution_id)

    def get(
        self,
        execution_id: str,
        checkpoint_id: str,
    ) -> CheckpointRecord | None:
        return self.store.get_checkpoint(execution_id, checkpoint_id)
