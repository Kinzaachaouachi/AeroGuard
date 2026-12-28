from __future__ import annotations

from typing import Any


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}
        self._adapters: dict[str, Any] = {}

    def register(self, definition: dict[str, Any]) -> None:
        tool_id = definition["tool_id"]
        self._tools[tool_id] = definition

    def get(self, tool_id: str) -> dict[str, Any] | None:
        return self._tools.get(tool_id)

    def list_for_agent(self, agent: str) -> list[dict[str, Any]]:
        return [
            definition
            for definition in self._tools.values()
            if agent in definition["authorized_agents"]
        ]

    def register_adapter(self, adapter: Any) -> None:
        """Register an executable adapter in the code-owned allow-list."""
        tool_id = adapter.tool_id
        if tool_id in self._adapters:
            raise ValueError(f"Tool adapter '{tool_id}' is already registered.")
        self._adapters[tool_id] = adapter

    def get_adapter(self, tool_id: str) -> Any:
        try:
            return self._adapters[tool_id]
        except KeyError as exc:
            raise ValueError(f"Tool '{tool_id}' is not allow-listed.") from exc
