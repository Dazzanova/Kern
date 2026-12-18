"""JSON logging formatter and idempotent handler installation."""

import logging

from kern.logging_config import JsonFormatter, configure_logging


def test_json_formatter_shape():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="kern.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="model %s promoted",
        args=("v9",),
        exc_info=None,
    )
    record.request_id = "req-1"

    import json

    payload = json.loads(formatter.format(record))
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "kern.test"
    assert payload["message"] == "model v9 promoted"
    assert payload["request_id"] == "req-1"
    assert "ts" in payload


def test_configure_logging_idempotent_and_cleanup():
    root = logging.getLogger()

    configure_logging(True)
    json_handlers = [
        h for h in root.handlers if isinstance(h.formatter, JsonFormatter)
    ]
    assert len(json_handlers) == 1

    configure_logging(True)
    json_handlers = [
        h for h in root.handlers if isinstance(h.formatter, JsonFormatter)
    ]
    assert len(json_handlers) == 1

    # Do not leak the handler into other tests.
    root.handlers = [h for h in root.handlers if h not in json_handlers]


def test_plain_mode_is_noop():
    root = logging.getLogger()
    before = list(root.handlers)

    configure_logging(False)
    assert root.handlers == before
