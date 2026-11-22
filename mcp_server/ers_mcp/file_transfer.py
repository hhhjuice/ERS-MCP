"""Stream binary assets separately from MCP protocol messages."""

import base64
import errno
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath
from typing import BinaryIO

import anyio
from mcp.types import ResourceLink
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from rs_tool_contracts.models import Artifact
from rs_tool_contracts.paths import AssetPaths


_BINARY = "application/octet-stream"
_MEDIA_TYPE = re.compile(r"[a-z0-9!#$%&'*+.^_`|~-]+/[a-z0-9!#$%&'*+.^_`|~-]+", re.IGNORECASE | re.ASCII)


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status_code)


def _valid_filename(name: str) -> bool:
    return (name not in {"", ".", ".."} and "/" not in name and "\\" not in name
            and not PureWindowsPath(name).drive and len(os.fsencode(name)) <= 255
            and not any(ord(char) < 32 or 127 <= ord(char) < 160 for char in name))


def _publish_upload(staging: Path, filename: str, group: str | None) -> str:
    if group is not None:
        directory = staging.parent / group
        if directory.is_symlink() or not directory.is_dir():
            raise FileNotFoundError("Upload group unavailable")
        # Atomic publication without replacing a successful concurrent upload of the same name.
        os.link(staging / filename, directory / filename)
        return group
    while True:
        upload_id = uuid.uuid4().hex
        try:
            staging.rename(staging.with_name(upload_id))
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise
        else:
            return upload_id


class FileTransfers:
    def __init__(self, assets: AssetPaths, public_base_url: str, max_upload_bytes: int):
        self._assets = assets
        self._base_url = public_base_url
        self._signing_key = secrets.token_bytes(32)
        self.upload_url = f"{public_base_url}/uploads"
        self.max_upload_bytes = max_upload_bytes

    def routes(self) -> list[Route]:
        return [Route("/uploads", self._upload, methods=["POST"]),
                Route("/uploads/{ticket}", self._upload, methods=["POST"]),
                Route("/artifacts/{token}", self._download, methods=["GET", "HEAD"])]

    def _staging_directory(self) -> tempfile.TemporaryDirectory:
        try:
            uploads = self._assets.resolve("data/uploads")
        except RuntimeError as exc:
            raise ValueError("Invalid uploads directory") from exc
        if uploads != self._assets.roots["data"].resolve() / "uploads":
            raise ValueError("Invalid uploads directory")
        uploads.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(prefix=".upload-", dir=uploads)

    async def _upload(self, request: Request) -> JSONResponse:
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != _BINARY:
            return _error(415, "Use Content-Type: application/octet-stream")
        filenames = request.query_params.getlist("filename")
        if len(filenames) != 1 or not _valid_filename(filenames[0]):
            return _error(400, "Use a single filename without directory components")
        filename = filenames[0]
        group = None
        if "ticket" in request.path_params:
            group, _, signature = request.path_params["ticket"].partition(".")
            if (not re.fullmatch("[0-9a-f]{32}", group) or not signature.isascii()
                    or not hmac.compare_digest(signature, self._signature(f"upload/{group}"))):
                return _error(404, "Upload group not found")

        length = request.headers.get("content-length")
        expected_size = None
        if length is not None:
            try:
                if not length.isascii() or not length.isdecimal():
                    raise ValueError
                expected_size = int(length)
            except ValueError:
                return _error(400, "Invalid Content-Length")
            if expected_size > self.max_upload_bytes:
                return _error(413, "Upload exceeds the configured size limit")

        try:
            temporary = await anyio.to_thread.run_sync(self._staging_directory)
        except ValueError:
            return _error(400, "Invalid uploads directory")
        except OSError:
            return _error(500, "Upload could not be stored")

        try:
            staging = Path(temporary.name)
            digest = hashlib.sha256()
            size = 0
            stream = await anyio.open_file(staging / filename, "xb")
            try:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > self.max_upload_bytes:
                        return _error(413, "Upload exceeds the configured size limit")
                    if chunk:
                        await stream.write(chunk)
                        digest.update(chunk)
            finally:
                with anyio.CancelScope(shield=True):
                    await stream.aclose()
            if expected_size is not None and size != expected_size:
                return _error(400, "Body length does not match Content-Length")
            upload_id = await anyio.to_thread.run_sync(_publish_upload, staging, filename, group)
            signature = self._signature(f"upload/{upload_id}")
            return JSONResponse({"path": f"data/uploads/{upload_id}/{filename}",
                                 "companion_upload_url": f"{self.upload_url}/{upload_id}.{signature}",
                                 "size_bytes": size, "sha256": digest.hexdigest()}, status_code=201)
        except ClientDisconnect:
            return _error(400, "Upload interrupted")
        except FileExistsError:
            return _error(409, "A file with this name already exists in the upload group")
        except FileNotFoundError:
            return _error(404, "Upload group not found")
        except OSError:
            return _error(500, "Upload could not be stored")
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(temporary.cleanup)

    def _signature(self, payload: str) -> str:
        return hmac.digest(self._signing_key, payload.encode("ascii"), "sha256").hex()

    def _resolve_artifact(self, reference: str) -> Path:
        if not reference.startswith("outputs/"):
            raise ValueError("Artifact must reference an outputs file")
        try:
            return self._assets.resolve(reference)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError("Artifact file is unavailable") from exc

    def artifact_link(self, artifact: Artifact) -> ResourceLink:
        try:
            info = self._resolve_artifact(artifact.path).stat()
        except OSError as exc:
            raise ValueError("Artifact file is unavailable") from exc
        if not stat.S_ISREG(info.st_mode) or info.st_size != artifact.size_bytes:
            raise ValueError("Artifact must reference a regular file of the declared size")
        media_type = artifact.media_type if _MEDIA_TYPE.fullmatch(artifact.media_type) else _BINARY
        payload = json.dumps([artifact.path, media_type, _file_identity(info)],
                             ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        encoded = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        return ResourceLink(uri=f"{self._base_url}/artifacts/{encoded}.{self._signature(encoded)}",
                            name=artifact.path.rsplit("/", 1)[1], description=artifact.path,
                            mime_type=media_type, size=artifact.size_bytes)

    async def _download(self, request: Request) -> Response:
        try:
            encoded, signature = request.path_params["token"].split(".", 1)
            if not signature.isascii() or not hmac.compare_digest(self._signature(encoded), signature):
                raise ValueError
            payload = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
            reference, media_type, identity = json.loads(payload)
            path = await anyio.to_thread.run_sync(self._resolve_artifact, reference)
        except ValueError:
            return _error(404, "Artifact not found")

        return _ArtifactResponse(path, tuple(identity), filename=reference.rsplit("/", 1)[1],
                                 media_type=media_type)


_FileIdentity = tuple[int, int, int, int, int]


def _file_identity(info: os.stat_result) -> _FileIdentity:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _artifact_opener(path: str, flags: int) -> int:
    # Avoid blocking if the resolved path was replaced with a FIFO before open.
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))


class _ArtifactResponse(FileResponse):
    def __init__(self, path: Path, identity: _FileIdentity, *, filename: str, media_type: str):
        super().__init__(path, filename=filename, media_type=media_type,
                         headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
        self._identity = identity
        self._file: anyio.AsyncFile[bytes]

    def _open_verified_file(self) -> tuple[BinaryIO, os.stat_result]:
        file = open(self.path, "rb", opener=_artifact_opener)
        try:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or _file_identity(info) != self._identity:
                raise ValueError("Artifact has changed")
        except (OSError, ValueError):
            file.close()
            raise
        return file, info

    @asynccontextmanager
    async def _open_file(self) -> AsyncIterator[anyio.AsyncFile[bytes]]:
        yield self._file

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            file, info = await anyio.to_thread.run_sync(self._open_verified_file)
        except (OSError, ValueError):
            await _error(404, "Artifact not found")(scope, receive, send)
            return
        self._file = anyio.wrap_file(file)
        try:
            self.stat_result = info
            self.set_stat_headers(info)
            if "http.response.pathsend" in scope.get("extensions", {}):
                # The server must stream the validated descriptor without reopening the path.
                extensions = dict(scope["extensions"])
                extensions.pop("http.response.pathsend")
                scope = {**scope, "extensions": extensions}
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self._file.aclose()
