from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class AuthorizationDeniedError(RuntimeError):
    pass


@dataclass(frozen=True)
class AuthorizationContext:
    actor_id: str
    actor_role: str


class ApprovalAuthorization(ABC):
    @abstractmethod
    def authorize(
        self,
        context: AuthorizationContext,
        action: str,
    ) -> AuthorizationContext:
        """Return a verified authorization context or raise AuthorizationDeniedError."""


class FailClosedAuthorization(ApprovalAuthorization):
    def authorize(
        self,
        context: AuthorizationContext,
        action: str,
    ) -> AuthorizationContext:
        raise AuthorizationDeniedError(
            "Approval authorization is not configured in this service."
        )
