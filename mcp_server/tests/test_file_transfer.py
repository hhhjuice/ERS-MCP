import asyncio
import hashlib
import os

import anyio
import httpx2
import pytest
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.testclient import TestClient

from rs_tool_contracts.models import Artifact
from rs_tool_contracts.paths import AssetPaths


PUBLIC_BASE = "https://testserver/ers"
BINARY = {"content-type": "application/octet-stream"}


@pytest.fixture
def assets(tmp_path):
    return AssetPaths(repo=tmp_path, data=tmp_path / "data", outputs=tmp_path / "outputs")


@pytest.fixture
def transfers(assets):
    from ers_mcp.file_transfer import FileTransfers

    return FileTransfers(assets, PUBLIC_BASE, max_upload_bytes=12)


@pytest.fixture
def app(transfers):
    return Starlette(routes=[Mount("/ers", routes=transfers.routes())])


@pytest.fixture
def client(app):
    return TestClient(app, base_url="https://testserver")


def test_concurrent_same_name_uploads_publish_complete_assets(assets, app, transfers):
    filename = "卫星 影像.tif"

    async def upload(client, first, second):
        async def content():
            yield first
            await anyio.sleep(0)
            yield second

        request = client.build_request("POST", transfers.upload_url, params={"filename": filename},
                                       content=content(), headers=BINARY)
        assert "content-length" not in request.headers
        return await client.send(request)

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client:
            return await asyncio.gather(upload(client, b"one", b"\x00\x01"),
                                        upload(client, b"two", b"\x02\x03"))

    responses = anyio.run(run)
    paths = []
    for response, expected in zip(responses, [b"one\x00\x01", b"two\x02\x03"], strict=True):
        assert response.status_code == 201
        path = response.json()["path"]
        paths.append(path)
        assert path.split("/")[:2] == ["data", "uploads"]
        assert len(path.split("/")) == 4
        assert path.split("/")[-1] == filename
        assert response.json()["size_bytes"] == len(expected)
        assert response.json()["sha256"] == hashlib.sha256(expected).hexdigest()
        assert assets.resolve(path).read_bytes() == expected
    assert paths[0] != paths[1]


def test_companion_upload_requires_its_ticket_and_preserves_existing_files(client, transfers, assets):
    first = client.post(transfers.upload_url, params={"filename": "scene.dat"}, content=b"0123", headers=BINARY)
    ticket = first.json()["companion_upload_url"]
    query = {"filename": "scene.hdr"}
    companion = client.post(ticket, params=query, content=b"first header", headers=BINARY)
    assert companion.status_code == 201
    assert companion.json()["path"] == first.json()["path"].removesuffix(".dat") + ".hdr"
    conflict = client.post(ticket, params=query, content=b"replacement", headers=BINARY)
    assert conflict.status_code == 409
    assert assets.resolve(companion.json()["path"]).read_bytes() == b"first header"
    invalid = ticket[:-1] + ("1" if ticket[-1] == "0" else "0")
    assert client.post(invalid, params={"filename": "new"}, content=b"x", headers=BINARY).status_code == 404
    assert not assets.resolve(companion.json()["path"]).with_name("new").exists()


def test_upload_only_publishes_after_request_completion(assets, app, transfers):
    async def content():
        yield b"partial"
        uploads = assets.roots["data"] / "uploads"
        assert not any(not path.name.startswith(".") for path in uploads.iterdir())
        yield b" done"

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client:
            return await client.post(transfers.upload_url, params={"filename": "image.tif"},
                                     content=content(), headers=BINARY)

    response = anyio.run(run)
    assert response.status_code == 201
    assert assets.resolve(response.json()["path"]).read_bytes() == b"partial done"


def test_oversized_chunked_upload_cleans_up(assets, app, transfers):
    async def content():
        yield b"0123456789"
        yield b"0123"

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as client:
            return await client.post(transfers.upload_url, params={"filename": "big.tif"},
                                     content=content(), headers=BINARY)

    assert anyio.run(run).status_code == 413
    assert list((assets.roots["data"] / "uploads").iterdir()) == []


def test_known_oversized_upload_is_rejected_before_body_is_consumed(client, assets, transfers):
    def content():
        pytest.fail("Request body was consumed")
        yield b"unreachable"

    response = client.post(transfers.upload_url, params={"filename": "big.tif"}, content=content(),
                           headers={**BINARY, "content-length": "13"})
    assert response.status_code == 413
    assert not assets.roots["data"].exists()


@pytest.mark.parametrize("interruption", ["http.disconnect", "cancel"])
def test_interrupted_upload_cleans_up(assets, app, interruption):
    scope = {
        "type": "http", "method": "POST", "path": "/ers/uploads", "root_path": "",
        "query_string": b"filename=partial.tif", "headers": [(b"content-type", b"application/octet-stream")],
    }

    async def run():
        messages = []
        first_chunk = True

        async def receive():
            nonlocal first_chunk
            if first_chunk:
                first_chunk = False
                return {"type": "http.request", "body": b"first", "more_body": True}
            if interruption == "cancel":
                cancel_scope.cancel()
                await anyio.sleep_forever()
            return {"type": "http.disconnect"}

        async def send(message):
            messages.append(message)

        with anyio.CancelScope() as cancel_scope:
            await app(scope, receive, send)
        if interruption == "http.disconnect":
            assert messages[0]["status"] == 400

    anyio.run(run)
    assert list((assets.roots["data"] / "uploads").iterdir()) == []


@pytest.mark.parametrize("filename", [None, "", ".", "..", "../image.tif", "/image.tif",
                                      "sub/image.tif", "sub\\image.tif", "C:image.tif",
                                      "image\x00.tif", "image\n.tif", "地" * 86])
def test_invalid_upload_filenames_are_rejected(assets, client, transfers, filename):
    params = {} if filename is None else {"filename": filename}
    response = client.post(transfers.upload_url, params=params, content=b"sample", headers=BINARY)
    assert response.status_code == 400
    assert not assets.roots["data"].exists()


def test_upload_rejects_nonbinary_content(client, transfers):
    response = client.post(transfers.upload_url, params={"filename": "image.tif"}, json={"a": 1})
    assert response.status_code == 415


def test_upload_rejects_symlink_outside_data_root(assets, client, transfers, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    data_root = assets.roots["data"]
    data_root.mkdir()
    (data_root / "uploads").symlink_to(outside, target_is_directory=True)

    response = client.post(transfers.upload_url, params={"filename": "image.tif"}, content=b"sample",
                           headers=BINARY)
    assert response.status_code == 400
    assert list(outside.iterdir()) == []
    assert str(tmp_path) not in response.text


def write_artifact(assets, path="outputs/运行/输出 01.tif", *, media_type="image/tiff"):
    content = b"0123456789"
    target = assets.resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return Artifact(path=path, role="raster", media_type=media_type, size_bytes=len(content),
                    sha256=hashlib.sha256(content).hexdigest())


def test_signed_artifact_supports_binary_download_head_and_ranges(assets, client, transfers):
    artifact = write_artifact(assets)
    link = transfers.artifact_link(artifact)
    assert link.uri.startswith(f"{PUBLIC_BASE}/artifacts/")
    assert link.type == "resource_link"
    assert link.name == "输出 01.tif"
    assert link.model_dump(by_alias=True)["mimeType"] == "image/tiff"
    assert link.size == 10

    full = client.get(link.uri)
    assert full.status_code == 200
    assert full.content == b"0123456789"
    assert full.headers["content-type"] == "image/tiff"
    assert full.headers["content-disposition"].startswith("attachment; filename*=utf-8''")
    assert full.headers["x-content-type-options"] == "nosniff"

    head = client.head(link.uri)
    assert head.status_code == 200
    assert head.headers["content-length"] == "10"
    assert head.content == b""

    partial = client.get(link.uri, headers={"range": "bytes=2-4"})
    assert partial.status_code == 206
    assert partial.headers["content-range"] == "bytes 2-4/10"
    assert partial.content == b"234"


def test_unsigned_or_tampered_artifact_is_not_downloadable(assets, client, transfers):
    artifact = write_artifact(assets, "outputs/private.tif")
    link = transfers.artifact_link(artifact)
    tampered = link.uri[:-1] + ("b" if link.uri[-1] == "a" else "a")

    assert client.get(f"{PUBLIC_BASE}/artifacts/private.tif").status_code == 404
    assert client.get(tampered).status_code == 404


def test_only_outputs_regular_files_can_be_signed(assets, transfers):
    source = write_artifact(assets, "data/input.tif")
    with pytest.raises(ValueError):
        transfers.artifact_link(source)

    template = write_artifact(assets)
    with pytest.raises(ValueError):
        transfers.artifact_link(template.model_copy(update={"path": "outputs/运行"}))
    with pytest.raises(ValueError):
        transfers.artifact_link(template.model_copy(update={"path": "outputs/../data/input.tif"}))


def test_signed_output_symlink_outside_root_is_not_served(assets, client, transfers):
    artifact = write_artifact(assets)
    link = transfers.artifact_link(artifact)
    path = assets.resolve(artifact.path)
    outside = write_artifact(assets, "data/outside.tif")
    path.unlink()
    path.symlink_to(assets.resolve(outside.path))

    with pytest.raises(ValueError):
        transfers.artifact_link(artifact)
    assert client.get(link.uri).status_code == 404


def test_invalid_artifact_media_type_is_served_as_binary(assets, client, transfers):
    artifact = write_artifact(assets, media_type="image/tiff\r\nunsafe")
    link = transfers.artifact_link(artifact)

    assert link.model_dump(by_alias=True)["mimeType"] == "application/octet-stream"
    assert client.get(link.uri).headers["content-type"] == "application/octet-stream"


@pytest.mark.parametrize("replace_file", [True, False], ids=["new-inode", "modified-same-inode"])
def test_signed_link_rejects_equal_size_replacement(assets, client, transfers, replace_file):
    artifact = write_artifact(assets)
    link = transfers.artifact_link(artifact)
    path = assets.resolve(artifact.path)
    if replace_file:
        replacement = path.with_name("replacement.tif")
        replacement.write_bytes(b"abcdefghij")
        replacement.replace(path)
    else:
        original = path.stat()
        path.write_bytes(b"abcdefghij")
        # Make the metadata change deterministic on filesystems with coarse timestamps.
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000_000))

    assert client.head(link.uri).status_code == 404
    assert client.get(link.uri, headers={"range": "bytes=2-4"}).status_code == 404


@pytest.mark.parametrize("headers, status, content", [({}, 200, b"0123456789"),
                                                      ({"range": "bytes=2-4"}, 206, b"234")])
def test_download_uses_the_file_opened_before_response_headers(assets, app, transfers, headers, status, content):
    artifact = write_artifact(assets)
    link = transfers.artifact_link(artifact)
    path = assets.resolve(artifact.path)
    replacement = path.with_name("replacement.tif")
    replacement.write_bytes(b"abcdefghij")

    async def swap_on_headers(scope, receive, send):
        scope.setdefault("extensions", {})["http.response.pathsend"] = {}

        async def swap_then_send(message):
            if message["type"] == "http.response.start":
                replacement.replace(path)
            assert message["type"] != "http.response.pathsend"
            await send(message)

        await app(scope, receive, swap_then_send)

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=swap_on_headers)) as client:
            return await client.get(link.uri, headers=headers)

    response = anyio.run(run)
    assert response.status_code == status
    assert response.content == content
    assert path.read_bytes() == b"abcdefghij"


@pytest.mark.parametrize("method, headers, status", [("HEAD", {}, 200),
                                                     ("GET", {"range": "bytes=15-"}, 416),
                                                     ("GET", {}, 200)])
def test_download_closes_open_file_on_early_exit(assets, app, transfers, monkeypatch, method, headers, status):
    link = transfers.artifact_link(write_artifact(assets))
    wrapped = anyio.wrap_file
    files = []

    def track_file(file):
        files.append(file)
        return wrapped(file)

    monkeypatch.setattr(anyio, "wrap_file", track_file)

    async def interrupted_download(scope, receive, send):
        async def stop_after_headers(message):
            if message["type"] == "http.response.start":
                await send(message)
                if method == "GET" and not headers:
                    cancel_scope.cancel()
                    await anyio.sleep_forever()
            else:
                await send(message)

        with anyio.CancelScope() as cancel_scope:
            await app(scope, receive, stop_after_headers)
        if cancel_scope.cancel_called:
            await send({"type": "http.response.body", "body": b""})

    async def run():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=interrupted_download)) as client:
            return await client.request(method, link.uri, headers=headers)

    assert anyio.run(run).status_code == status
    assert len(files) == 1 and files[0].closed
