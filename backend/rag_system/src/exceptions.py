"""Domain exceptions shared across ingestion, retrieval and providers."""


class AeroGuardError(Exception):
    """Base class for all AeroGuard errors."""


class IngestionError(AeroGuardError):
    """Raised when a document cannot be ingested."""


class RetrievalError(AeroGuardError):
    """Raised when a retrieval operation cannot be completed."""


class ProviderUnavailableError(AeroGuardError):
    """Raised when a configured model/provider cannot be used."""


class EmptyIndexError(RetrievalError):
    """Raised when retrieval is attempted against an empty index."""
