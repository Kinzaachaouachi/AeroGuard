"""Fixed local transport; no client-supplied hosts, URLs or filesystem paths."""
from pathlib import Path

OPERATIONS_HOST = "127.0.0.1"
OPERATIONS_PORT = 8765
MAX_REQUEST_BYTES = 20_000
MAX_RESPONSE_BYTES = 32 * 1024 * 1024
UI_DIR = Path(__file__).resolve().parent / "ui"
PREFIX = "/api/objective6"
