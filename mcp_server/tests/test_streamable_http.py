import asyncio
import base64
import hashlib
import json

import httpx2
import pytest
from jsonschema import validate
from mcp import Client, MCPError
from mcp.client.streamable_http import streamable_http_client

from ers_mcp.gateway import BenchmarkGateway
from deployment_expectations import BASIC_TOOLS


ORIGIN = "http://127.0.0.1:8000"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAAAAADhZOFXAAAADElEQVR4nGNgoA4AAABIAAEuuDx+AAAAAElFTkSuQmCC")


def make_app(**options):
    from ers_mcp.http import create_http_app

    return create_http_app(BenchmarkGateway(runtime_ids=["basic_shared"]), **options)


def test_remote_client_can_upload_process_and_download(tmp_path, monkeypatch):
    monkeypatch.setenv("ERS_DATA_ROOT", str(tmp_path / "inputs"))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(tmp_path / "results"))
    app = make_app(max_upload_bytes=1024)

    async def check():
        async with app.router.lifespan_context(app), httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url=ORIGIN,
        ) as http:
            endpoint = ORIGIN + "/mcp"
            async with Client(streamable_http_client(endpoint, http_client=http)) as client:
                assert (client.server_info.name, client.server_info.title) == (
                    "everything-remote-sensing", "Everything Remote Sensing")
                init = client.session.initialize_result or client.session.discover_result
                caps = init.capabilities
                assert caps.prompts is None
                assert caps.resources is not None
                instructions = init.instructions or ""
                assert "rs://transfers/http" in instructions
                assert "rs_data_analysis_guide" not in instructions
                assert "rs://catalogs" not in instructions
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                assert set(tools) == BASIC_TOOLS
                for call in (client.list_prompts(), client.get_prompt("rs_data_analysis_guide")):
                    with pytest.raises(MCPError) as prompt_err:
                        await call
                    assert prompt_err.value.code == -32601
                assert {str(r.uri) for r in (await client.list_resources()).resources} == {"rs://transfers/http"}
                for bad_uri in ("rs://catalogs/task-set", "rs://transfers/missing"):
                    with pytest.raises(MCPError) as missing:
                        await client.read_resource(bad_uri)
                    assert missing.value.code == -32602
                discovery = await client.read_resource("rs://transfers/http")
                transfer = json.loads(discovery.contents[0].text)
                assert transfer["max_upload_bytes"] == 1024
                receipt = await http.post(transfer["upload_url"], params={"filename": "样例 01.png"},
                                          headers={"Content-Type": "application/octet-stream"}, content=PNG)
                assert receipt.status_code == 201, receipt.text
                assert receipt.json()["sha256"] == hashlib.sha256(PNG).hexdigest()
                arguments = {"inputs": [{"path": receipt.json()["path"]}]}
                name = "pillow_render_raster_view"

                # A second client can leave without shutting down the first client's backends.
                monkeypatch.setattr("mcp.client.session.LATEST_HANDSHAKE_VERSION", "2025-03-26")
                async with Client(streamable_http_client(endpoint, http_client=http), mode="legacy") as legacy:
                    assert legacy.session.initialize_result.protocol_version == "2025-03-26"
                    assert {tool.name for tool in (await legacy.list_tools()).tools} == BASIC_TOOLS
                    old_result = await legacy.call_tool(name, arguments)
                    assert not old_result.is_error
                    assert all(item.type == "text" for item in old_result.content)
                    old_link = json.loads(old_result.content[1].text)
                    assert (await http.get(old_link["uri"])).status_code == 200
                result = await client.call_tool(name, arguments)
                assert not result.is_error, result.content
                assert result.structured_content["runtime"]["device_actual"] == "cpu"
                assert result.structured_content["model"] is None
                validate(result.structured_content, tools[name].output_schema)
                preview = result.structured_content["result"]["preview"]
                assert (preview["width"], preview["height"]) == (8, 8)
                links = [item for item in result.content if item.type == "resource_link"]
                artifacts = result.structured_content["artifacts"]
                assert len(links) == len(artifacts) > 0
                for link, artifact in zip(links, artifacts, strict=True):
                    downloaded = await http.get(link.uri)
                    assert downloaded.status_code == 200
                    assert downloaded.headers["Content-Type"].split(";")[0] == artifact["media_type"]
                    assert len(downloaded.content) == link.size == artifact["size_bytes"]
                    assert hashlib.sha256(downloaded.content).hexdigest() == artifact["sha256"]
                    if artifact["path"] == preview["path"]:
                        assert downloaded.content.startswith(b"\x89PNG\r\n\x1a\n")
                failed = await client.call_tool(name, {"inputs": [{"path": "data/missing.png"}]})
                assert failed.is_error
                assert all(item.type != "resource_link" for item in failed.content)

    asyncio.run(check())


def test_remote_envi_raster_with_its_header(tmp_path, monkeypatch):
    monkeypatch.setenv("ERS_DATA_ROOT", str(tmp_path / "inputs"))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(tmp_path / "results"))
    app = make_app()
    header = (b"ENVI\nsamples = 2\nlines = 2\nbands = 1\nheader offset = 0\nfile type = ENVI Standard\n"
              b"data type = 1\ninterleave = bsq\nbyte order = 0\n")

    async def check():
        async with app.router.lifespan_context(app), httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url=ORIGIN,
        ) as http:
            async with Client(streamable_http_client(ORIGIN + "/mcp", http_client=http)) as client:
                transfer = json.loads((await client.read_resource("rs://transfers/http")).contents[0].text)
                binary = {"Content-Type": "application/octet-stream"}
                raster = await http.post(transfer["upload_url"], params={"filename": "scene.dat"},
                                         headers=binary, content=bytes([1, 2, 3, 4]))
                sidecar = await http.post(raster.json()["companion_upload_url"], params={"filename": "scene.hdr"},
                                          headers=binary, content=header)
                assert sidecar.status_code == 201
                result = await client.call_tool("rasterio_inspect_raster_metadata",
                                                {"inputs": [{"path": raster.json()["path"]}]})
                assert not result.is_error, result.content
                data = result.structured_content["result"]
                assert (data["driver"], data["width"], data["height"], data["count"]) == ("ENVI", 2, 2, 1)

    asyncio.run(check())


@pytest.mark.parametrize("route", ["/mcp", "/uploads?filename=tile.tif", "/artifacts/invalid"])
def test_origin_is_checked_on_protocol_and_file_routes(route):
    app = make_app(host="0.0.0.0", public_base_url="https://rs.example.org/geodata")

    async def check():
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as http:
            url = "https://rs.example.org" + route
            method = "GET" if route.startswith("/artifacts") else "POST"
            denied = await http.request(method, url, headers={"Origin": "https://untrusted.example"})
            assert denied.status_code == 403
            denied = await http.request(method, url, headers={"Origin": "null", "Host": "untrusted.example"})
            assert denied.status_code == 403
            wrong_host = await http.request(method, url, headers={"Host": "untrusted.example"})
            assert wrong_host.status_code == 421

    asyncio.run(check())


@pytest.mark.parametrize("options", [
    {"host": "0.0.0.0"}, {"public_base_url": "file:///tmp/data"},
    {"public_base_url": "https://user:pass@rs.example.org"},
    {"public_base_url": "https://rs.example.org/#fragment"},
    {"max_upload_bytes": 0}, {"port": 65536},
])
def test_invalid_http_settings_are_rejected(options):
    with pytest.raises(ValueError):
        make_app(**options)


def test_http_mode_confines_inputs_to_data_and_output_roots(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    outside = tmp_path / "outside.png"
    inside = inputs / "inside.png"
    outside.write_bytes(PNG)
    inside.write_bytes(PNG)
    monkeypatch.setenv("ERS_DATA_ROOT", str(inputs))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(tmp_path / "results"))
    app = make_app()

    async def check():
        async with app.router.lifespan_context(app), httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url=ORIGIN,
        ) as http:
            async with Client(streamable_http_client(ORIGIN + "/mcp", http_client=http)) as client:
                for blocked in (str(outside), str(inside), "/etc/nonexistent_probe_file.tif"):
                    rejected = await client.call_tool(
                        "rasterio_inspect_raster_metadata", {"inputs": [{"path": blocked}]},
                    )
                    assert rejected.is_error, blocked
                    assert rejected.structured_content["error"]["code"] == "INVALID_INPUT", rejected.structured_content

                geom_rejected = await client.call_tool(
                    "shapely_measure_geometries",
                    {
                        "source": {
                            "kind": "inline",
                            "layer": {
                                "frame": {"reference_path": str(outside)},
                                "features": [{"feature_id": "line", "geometry": {"type": "LineString", "coordinates": [[0, 0], [3, 4]]}}],
                            },
                        }
                    },
                )
                assert geom_rejected.is_error
                assert geom_rejected.structured_content["error"]["code"] == "INVALID_INPUT"

                for allowed in ("inside.png", "data/inside.png"):
                    ok = await client.call_tool("rasterio_inspect_raster_metadata", {"inputs": [{"path": allowed}]})
                    assert not ok.is_error, ok.content

    asyncio.run(check())


def test_create_http_app_rejects_started_gateway(tmp_path, monkeypatch):
    from ers_mcp.http import create_http_app

    monkeypatch.setenv("ERS_DATA_ROOT", str(tmp_path / "inputs"))
    monkeypatch.setenv("ERS_OUTPUT_ROOT", str(tmp_path / "results"))

    async def check():
        gateway = BenchmarkGateway(runtime_ids=["basic_shared"])
        await gateway.start()
        try:
            with pytest.raises(RuntimeError, match="unstarted gateway"):
                create_http_app(gateway)
            assert gateway.input_policy is None
        finally:
            await gateway.close()

    asyncio.run(check())
