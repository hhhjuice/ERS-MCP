"""Publish current resources under a privately registered batch contract."""
import hashlib
import json
import os
from pathlib import Path

DISCOVERY_PROTOCOL = "asset-discovery-v1"
RESULT_SCHEMA_ID = "structured-input-v3"
RESULT_SCHEMA_URN = "urn:rs-benchmark:data-analysis-result:" + RESULT_SCHEMA_ID


class UnsupportedResultSchemaError(ValueError):
    code = "unsupported_result_schema"

    def __init__(self):
        super().__init__("unsupported_result_schema: structured-input-v3 registration is required")


def resource_path(repo, filename) -> Path:
    root = Path(repo) / "resources"
    if os.environ.get("RS_BENCHMARK_INPUT_PROTOCOL", DISCOVERY_PROTOCOL) != DISCOVERY_PROTOCOL:
        raise UnsupportedResultSchemaError()
    keys = ("RS_FORWARD_CASE_ID", "RS_FORWARD_CASE_DIR",
            "RS_BENCHMARK_RESULT_SCHEMA_ID", "RS_BENCHMARK_RESULT_SCHEMA_SHA256")
    if any(key in os.environ for key in keys):
        if (os.environ.get("RS_BENCHMARK_INPUT_PROTOCOL") != DISCOVERY_PROTOCOL
                or os.environ.get("RS_BENCHMARK_RESULT_SCHEMA_ID") != RESULT_SCHEMA_ID
                or not os.environ.get("RS_BENCHMARK_RESULT_SCHEMA_SHA256")):
            raise UnsupportedResultSchemaError()
        try:
            raw = (root / "data-analysis-result.schema.json").read_bytes()
            schema = json.loads(raw)
        except (OSError, ValueError) as error:
            raise ValueError("Registered result schema is unreadable") from error
        if not isinstance(schema, dict) or schema.get("$id") != RESULT_SCHEMA_URN:
            raise ValueError("Canonical result schema identity changed")
        if hashlib.sha256(raw).hexdigest() != os.environ["RS_BENCHMARK_RESULT_SCHEMA_SHA256"]:
            raise ValueError("Registered result schema fingerprint changed")
    return root / filename
