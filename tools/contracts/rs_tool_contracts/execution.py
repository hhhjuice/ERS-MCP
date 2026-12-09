"""Atomic artifacts and structured failures shared by all method runtimes."""

import hashlib
import json
import logging
from pathlib import Path
import re
import uuid

from pydantic import ValidationError
from .models import Artifact, ErrorInfo


class InputAssetNotFoundError(FileNotFoundError):
    """User-supplied input or companion asset is missing."""


class ToolFailure(Exception):
    def __init__(self, code, message, suggestion="Check the tool's input contract.", retryable=False):
        super().__init__(message)
        self.info = ErrorInfo(code=code, message=message, suggestion=suggestion, retryable=retryable)


def check_cancelled(cancel):
    if cancel is not None and cancel.is_set():
        raise ToolFailure("CANCELLED", "Operation cancelled", "Start a new call if the result is still needed.")


def new_run_id():
    return uuid.uuid4().hex


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


_QUOTED_PATH_RE = re.compile(r"""(['"])(?:/|data/|outputs/)[^'"]*\1""")
_UNQUOTED_PATH_RE = re.compile(
    r"""(?:^|(?<=[\s:;,'"(=\[]))(?:/|data/|outputs/)"""
    r"""(?:[^\s/:;,'"()\[\]\r\n]+(?:[ \t]+(?!(?:data|outputs)/)[^\s/:;,'"()\[\]\r\n]+)*/)*"""
    r"""(?:(?:[^\s./:;,'"()\[\]\r\n]+[ \t]+)+[^\s/:;,'"()\[\]\r\n]+\.[A-Za-z][A-Za-z0-9]{0,7}(?=[\s:;,'"()\[\]]|$)|[^\s:;,'"()\[\]]+)"""
)


def _is_model_asset_error(message: str) -> bool:
    if "repo/RS-Weights/" in message:
        return True
    # Strip quoted and unquoted POSIX paths (including spaces inside directory or file names)
    # so user paths containing 'checkpoint' or 'sha-256' cannot masquerade as deployment errors.
    non_path = _QUOTED_PATH_RE.sub(" ", message)
    non_path = _UNQUOTED_PATH_RE.sub(" ", non_path).lower()
    return "checkpoint" in non_path or "sha-256" in non_path


def error_info(error, assets):
    if type(error).__name__ == "InferenceCancelled":
        return ErrorInfo(code="CANCELLED", message="Operation cancelled", suggestion="Submit a new call if needed.")
    if isinstance(error, ToolFailure):
        return error.info.model_copy(update={"message": assets.redact(error.info.message)})
    if isinstance(error, ValidationError):
        message = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors(include_input=False, include_url=False))
        return ErrorInfo(code="INVALID_INPUT", message=assets.redact(message), suggestion="Correct the listed fields using inputSchema.")
    if isinstance(error, InputAssetNotFoundError):
        return ErrorInfo(
            code="ASSET_NOT_FOUND",
            message=assets.redact(str(error)),
            suggestion="Check the asset, selected model and device before submitting a new call.",
        )
    message = assets.redact(str(error))
    if _is_model_asset_error(message):
        logging.getLogger("rs_tools").error("Deployment asset failure: %s", error)
        return ErrorInfo(code="MODEL_ASSET_ERROR", message="A required deployment asset is missing or invalid.",
                         suggestion="Restore the verified deployed model assets before retrying.")
    if isinstance(error, FileNotFoundError):
        code = "ASSET_NOT_FOUND"
    elif "cuda" in message.lower() or "device" in message.lower():
        code = "DEVICE_UNAVAILABLE"
    elif isinstance(error, (ValueError, OSError)):
        code = "INVALID_INPUT"
    else:
        logging.getLogger("rs_tools").exception("Inference failed")
        code, message = "INFERENCE_FAILED", "Inference failed; inspect the server stderr log."
    return ErrorInfo(code=code, message=message, suggestion="Check the asset, selected model and device before submitting a new call.")


class RunFiles:
    def __init__(self, assets, method, run_id, output_dir="outputs", cancel=None):
        self.assets, self.run_id, self.cancel = assets, run_id, cancel
        # Validate every component before following any directory or writing.
        # A method/run directory may already be a symlink even when output_dir
        # itself is safe. Only use the fully resolved, confined path below.
        if output_dir.split("/")[0] != "outputs":
            raise ValueError("Run directories must belong to outputs/")
        if any(not isinstance(value, str) or not value or "/" in value or "\\" in value
               or value in {".", ".."} for value in (method, run_id)):
            raise ValueError("Method and run identifiers must be single path components")
        self.path = assets.resolve(f"{output_dir}/{method}/{run_id}")
        self.path.mkdir(parents=True, exist_ok=False)
        write_json(self.path / "status.json", {"status": "running", "run_id": run_id})

    def artifact(self, role, path, media_type):
        path = Path(path)
        return Artifact(role=role, path=self.assets.reference(path), media_type=media_type,
                        sha256=digest(path), size_bytes=path.stat().st_size)

    def complete(self, response, preview_field, limit, extra_artifacts=()):
        check_cancelled(self.cancel)
        full = self.path / "predictions.json"
        write_json(full, response.model_dump(mode="json"))
        response.artifacts = [self.artifact("predictions", full, "application/json"), *extra_artifacts]
        result = response.result
        entries = getattr(result, preview_field)
        setattr(result, preview_field, entries[:limit])
        result.returned_count = len(entries[:limit])
        result.preview_truncated = len(entries) > limit
        check_cancelled(self.cancel)
        write_json(self.path / "summary.json", response.model_dump(mode="json"))
        check_cancelled(self.cancel)
        write_json(self.path / "status.json", {"status": "success", "run_id": self.run_id})
        return response

    def fail(self, error):
        (self.path / "summary.json").unlink(missing_ok=True)
        (self.path / "predictions.json").unlink(missing_ok=True)
        write_json(self.path / "status.json", {"status": "cancelled" if error.code == "CANCELLED" else "error",
                                               "run_id": self.run_id, "error": error.model_dump(mode="json")})
