import asyncio
import json
from types import SimpleNamespace

import pytest
from mcp.types import CallToolResult, TextContent
from rs_benchmark_mcp.audit import CallAudit


@pytest.fixture(autouse=True)
def isolated_asset_configuration(monkeypatch):
    for name in ("RS_BENCHMARK_CONFIG", "RS_BENCHMARK_DATA_ROOT", "RS_BENCHMARK_OUTPUT_ROOT",
                 "RS_FORWARD_CASE_DIR", "RS_MCP_AUDIT_ROOT"):
        monkeypatch.delenv(name, raising=False)


def configure_roots(tmp_path, monkeypatch, *, output=True):
    configuration = tmp_path / "configuration"
    configuration.mkdir()
    settings = '[paths]\ndata_root = "../inputs"\n'
    if output:
        settings += 'output_root = "../results"\n'
    (configuration / "roots.toml").write_text(settings)
    monkeypatch.setenv("RS_BENCHMARK_ROOT", str(tmp_path))
    monkeypatch.setenv("RS_BENCHMARK_CONFIG", "configuration/roots.toml")


def test_audit_retains_full_result_and_separate_transport_identity(tmp_path):
    audit = CallAudit(tmp_path / "private", "rs_benchmark_mcp")
    context = SimpleNamespace(method="tools/call", request_id=7,
                              params={"name": "test", "arguments": {"path": "data/image"}})
    result = CallToolResult(content=[TextContent(type="text", text="x" * (1024 * 1024 + 1))],
                            structured_content={"run_id": "real-run"})

    async def handler(ctx):
        assert ctx is context
        return result

    assert asyncio.run(audit(context, handler)) is result
    events = [json.loads(line) for line in next(audit.directory.glob("*.jsonl")).read_text().splitlines()]
    assert [e["event"] for e in events] == ["started", "returned"]
    assert events[0]["params"] == context.params
    assert events[1]["response"]["content"][0]["text"] == result.content[0].text
    assert events[1]["response"]["structuredContent"]["run_id"] == "real-run"
    assert events[1]["mcp_request_id"] == 7
    assert "tool_call_id" not in events[1]


@pytest.mark.parametrize("error", [ValueError("invalid params"), asyncio.CancelledError()])
def test_audit_records_rejection_and_cancellation_before_dispatch(tmp_path, error):
    audit = CallAudit(tmp_path / "private", "rs_benchmark_mcp")
    context = SimpleNamespace(method="tools/call", request_id="request", params={"name": 42})

    async def handler(ctx):
        raise error

    with pytest.raises(type(error)):
        asyncio.run(audit(context, handler))
    events = [json.loads(line) for line in next(audit.directory.glob("*.jsonl")).read_text().splitlines()]
    assert events[0]["params"] == {"name": 42}
    assert events[1]["event"] == ("cancelled" if isinstance(error, asyncio.CancelledError) else "failed")
    assert events[1]["error"]["type"] == type(error).__name__


def test_private_audit_cannot_be_in_case_workdir(tmp_path, monkeypatch):
    monkeypatch.setenv("RS_FORWARD_CASE_DIR", str(tmp_path / "case"))
    with pytest.raises(ValueError, match="outside"):
        CallAudit(tmp_path / "case/private", "rs_benchmark_mcp")


@pytest.mark.parametrize("location", ["inputs", "inputs/private", "results", "results/private"])
def test_toml_roots_are_checked_before_creating_audit_files(tmp_path, monkeypatch, location):
    configure_roots(tmp_path, monkeypatch)
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="outside"):
        CallAudit(tmp_path / location, "rs_benchmark_mcp")
    assert set(tmp_path.rglob("*")) == before


def test_implicit_output_root_is_private_to_assets(tmp_path, monkeypatch):
    configure_roots(tmp_path, monkeypatch, output=False)
    destination = tmp_path / "inputs/tool-results/audit"
    with pytest.raises(ValueError, match="outside"):
        CallAudit(destination, "rs_benchmark_mcp")
    assert not destination.exists()


@pytest.mark.parametrize("variable,old_root", [("RS_BENCHMARK_DATA_ROOT", "inputs"),
                                              ("RS_BENCHMARK_OUTPUT_ROOT", "results")])
def test_environment_override_uses_configuration_relative_base(tmp_path, monkeypatch, variable, old_root):
    configure_roots(tmp_path, monkeypatch)
    monkeypatch.setenv(variable, "../override")
    # A relative environment override is resolved exactly like asset IO, against the TOML directory.
    with pytest.raises(ValueError, match="outside"):
        CallAudit(tmp_path / "override/audit", "rs_benchmark_mcp")
    assert not (tmp_path / "override").exists()
    audit = CallAudit(tmp_path / old_root / "audit", "rs_benchmark_mcp")
    assert audit.directory.is_dir()


@pytest.mark.parametrize("variable", ["RS_BENCHMARK_DATA_ROOT", "RS_BENCHMARK_OUTPUT_ROOT"])
def test_environment_only_roots_and_their_symlinks_are_rejected(tmp_path, monkeypatch, variable):
    visible = tmp_path / "visible"
    visible.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(visible, target_is_directory=True)
    monkeypatch.setenv(variable, str(alias))
    with pytest.raises(ValueError, match="outside"):
        CallAudit(visible, "rs_benchmark_mcp")
    with pytest.raises(ValueError, match="outside"):
        CallAudit(alias / "audit", "rs_benchmark_mcp")
    assert not list(visible.iterdir())


def test_valid_external_audit_still_records_calls_with_toml_roots(tmp_path, monkeypatch):
    configure_roots(tmp_path, monkeypatch)
    monkeypatch.setenv("RS_MCP_AUDIT_ROOT", str(tmp_path / "private"))
    audit = CallAudit.from_environment("rs_benchmark_mcp")
    context = SimpleNamespace(method="tools/call", request_id=1, params={"name": "fixture"})

    async def handler(ctx):
        return CallToolResult(content=[TextContent(type="text", text="retained")])

    asyncio.run(audit(context, handler))
    events = [json.loads(line) for line in next(audit.directory.glob("*.jsonl")).read_text().splitlines()]
    assert [event["event"] for event in events] == ["started", "returned"]
    assert events[-1]["response"]["content"][0]["text"] == "retained"
    assert audit.directory.stat().st_mode & 0o777 == 0o700


def test_audit_records_prompt_and_resource_reads_but_not_listings(tmp_path):
    audit = CallAudit(tmp_path / "private", "rs_benchmark_mcp")
    prompt = SimpleNamespace(method="prompts/get", request_id=3, params={"name": "rs_data_analysis_guide"})
    resource = SimpleNamespace(method="resources/read", request_id=4, params={"uri": "rs://catalogs/task-set"})
    prompt_listing = SimpleNamespace(method="prompts/list", request_id=5, params={})
    resource_listing = SimpleNamespace(method="resources/list", request_id=6, params={})

    async def passthrough(ctx):
        return "untouched"

    for context in (prompt, resource, prompt_listing, resource_listing):
        assert asyncio.run(audit(context, passthrough)) == "untouched"
    files = sorted(audit.directory.glob("*.jsonl"))
    assert len(files) == 2  # listings stay unrecorded
    recorded = set()
    for path in files:
        events = [json.loads(line) for line in path.read_text().splitlines()]
        assert [event["event"] for event in events] == ["started", "returned"]
        recorded.add(json.dumps(events[0]["params"], sort_keys=True))
    assert recorded == {json.dumps(prompt.params, sort_keys=True),
                        json.dumps(resource.params, sort_keys=True)}


def test_invalid_asset_configuration_does_not_create_audit_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("RS_BENCHMARK_CONFIG", str(tmp_path / "missing.toml"))
    with pytest.raises(FileNotFoundError):
        CallAudit(tmp_path / "private", "rs_benchmark_mcp")
    assert not (tmp_path / "private").exists()


def test_audit_binds_every_event_to_run_attempt_separately_from_call_id(tmp_path, monkeypatch):
    monkeypatch.setenv('RS_FORWARD_ATTEMPT_ID', 'frozen-claim-token')
    audit = CallAudit(tmp_path / 'private', 'rs_benchmark_mcp')
    context = SimpleNamespace(method='tools/call', request_id=1, params={'name': 'fixture'})

    async def handler(ctx):
        return 'done'

    asyncio.run(audit(context, handler))
    events = [json.loads(line) for line in next(audit.directory.glob('*.jsonl')).read_text().splitlines()]
    assert len(events) == 2
    assert all(event['run_attempt_id'] == 'frozen-claim-token' for event in events)
    assert events[0]['attempt_id'] == events[1]['attempt_id']
    assert events[0]['attempt_id'] != 'frozen-claim-token'
