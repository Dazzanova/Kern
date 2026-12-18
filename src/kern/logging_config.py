"""Optional structured JSON logging (`KERN_LOG_JSON=true`).

Plain-text mode is the default and leaves logging untouched, so local
development output stays readable. JSON mode installs one formatter on the
root logger — idempotently, so repeated application starts (tests, uvicorn
reload) never stack duplicate handlers.
"""

import json
import logging
from datetime import UTC, datetime


class JsonFormatter(logging.Formatter):
    """One log record = one JSON object on one line."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        for key in ("request_id", "model_version", "endpoint"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload, separators=(",", ":"))


def configure_logging(json_mode: bool) -> None:
    """Install the JSON handler once; plain mode is a no-op."""
    if not json_mode:
        return
    root = logging.getLogger()
    if any(isinstance(handler.formatter, JsonFormatter) for handler in root.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
