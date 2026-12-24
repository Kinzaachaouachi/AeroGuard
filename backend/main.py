from fastapi import FastAPI
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from threading import RLock
from backend.services.objective2.service import InvestigationService
from backend.services.objective1.router import router as objective1_router
from backend.services.objective2.router import router as objective2_router
from backend.services.objective3.router import router as objective3_router
from backend.services.objective4.model_loader import Objective4ModelLoader
from backend.services.objective4.router import router as objective4_router
from backend.services.objective5.router import router as objective5_router
from backend.services.objective6.router import router as objective6_router

@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.investigation_service = service.initialize()
    application.state.objective4_model_loader = Objective4ModelLoader()
    try:
        yield
    finally:
        application.state.investigation_service = None
        application.state.objective4_model_loader = None


app = FastAPI(title="AERO Investigation Support API", version="1.0.0", description="Research prototype for aviation accident investigation support. Predictions are not confirmed causes.", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(objective1_router)
app.include_router(objective2_router)
app.include_router(objective3_router)
app.include_router(objective4_router)
app.include_router(objective5_router)
app.include_router(objective6_router)


class LazyInvestigationService:
    """Lazy compatibility proxy; app routes use the lifespan-owned instance."""

    def __init__(self):
        object.__setattr__(self, "_value", None)
        object.__setattr__(self, "_lock", RLock())

    def initialize(self) -> InvestigationService:
        value = self._value
        if value is None:
            with self._lock:
                value = self._value
                if value is None:
                    value = InvestigationService()
                    object.__setattr__(self, "_value", value)
        return value

    def __getattr__(self, name):
        return getattr(self.initialize(), name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self.initialize(), name, value)

    def __delattr__(self, name):
        if name.startswith("_"):
            object.__delattr__(self, name)
        else:
            delattr(self.initialize(), name)


# Existing test/tool imports remain usable without loading datasets at import.
service = LazyInvestigationService()


@app.exception_handler(Exception)
async def unexpected_error_handler(request, exc):
    # Avoid writing request contents or exception messages (which can contain
    # provider data) to logs; clients receive no traceback or internal detail.
    import logging
    logging.getLogger("aero.api").error("Unhandled API error for %s %s (%s)", request.method, request.url.path, type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "The request could not be completed due to an internal server error."})


