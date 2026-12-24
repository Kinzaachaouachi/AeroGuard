from typing import Literal
from pydantic import BaseModel, ConfigDict


class OperationsStatus(BaseModel):
    status: Literal["ready", "unavailable", "incompatible"]
    version: str | None = None
    engine_detected: bool = False
    copilot_key_configured: bool = False
    message: str


class OperationsAction(BaseModel):
    # Scientific inputs are validated by the existing V9.1 service, not
    # reinterpreted or rounded by this adapter.
    model_config = ConfigDict(extra="allow")
    action: Literal[
        "flights", "prediction", "references", "co2", "sim_catalog",
        "custom_limits", "humidity_check", "simulation", "simulation_archive",
        "simulation_custom", "saf", "chat_status", "chat", "chat_example",
        "reset", "history_list", "history_save", "history_remove"
    ]
