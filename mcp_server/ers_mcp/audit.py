"""Private, untruncated MCP attempts; transport IDs are not model tool-call IDs."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import uuid

from rs_tool_contracts.paths import AssetPaths


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _json(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", by_alias=True)
    raise TypeError(f"Cannot audit {type(value).__name__}")


class CallAudit:
    def __init__(self, root, server_name):
        root = Path(root).expanduser().resolve()
        assets = AssetPaths.from_environment()
        visible_roots = [path.resolve() for alias, path in assets.roots.items()
                         if alias in {"data", "outputs"}]
        case = os.environ.get("RS_FORWARD_CASE_DIR")
        if case:
            visible_roots.append(Path(case).expanduser().resolve())
        for visible in visible_roots:
            if root.is_relative_to(visible):
                raise ValueError("MCP audit must be outside agent-visible roots")
        self.instance_id = uuid.uuid4().hex
        self.directory = root / self.instance_id
        self.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.server_name = server_name
        self.case_id = os.environ.get("RS_FORWARD_CASE_ID")
        self.run_attempt_id = os.environ.get("RS_FORWARD_ATTEMPT_ID")

    @classmethod
    def from_environment(cls, server_name):
        root = os.environ.get("RS_MCP_AUDIT_ROOT")
        return cls(root, server_name) if root else None

    def _append(self, path, event):
        payload = (json.dumps(event, ensure_ascii=False, allow_nan=False, default=_json) + "\n").encode()
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "ab") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())

    async def __call__(self, context, call_next):
        if context.method not in ("tools/call", "resources/read", "prompts/get"):
            return await call_next(context)
        attempt_id = uuid.uuid4().hex
        path = self.directory / f"{attempt_id}.jsonl"
        identity = {"attempt_id": attempt_id, "server_instance_id": self.instance_id,
                    "server": self.server_name, "case_id": self.case_id,
                    "run_attempt_id": self.run_attempt_id,
                    "mcp_request_id": context.request_id}
        started = time.monotonic()
        self._append(path, {**identity, "event": "started", "time": _utc(),
                            "params": context.params})
        try:
            result = await call_next(context)
        except BaseException as error:
            self._append(path, {**identity, "event": "cancelled" if isinstance(error, asyncio.CancelledError) else "failed",
                                "time": _utc(), "elapsed_seconds": time.monotonic() - started,
                                "error": {"type": type(error).__name__, "message": str(error)}})
            raise
        self._append(path, {**identity, "event": "returned", "time": _utc(),
                            "elapsed_seconds": time.monotonic() - started, "response": result})
        return result
