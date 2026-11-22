import hashlib
import json
import pytest
from ers_mcp import catalogs, prompts
from rs_tool_contracts.paths import project_root

REGISTRATION = ('INPUT_PROTOCOL', 'RESULT_SCHEMA_ID', 'RESULT_SCHEMA_SHA256')
KEYS = ('RS_FORWARD_CASE_ID', 'RS_FORWARD_CASE_DIR', *(
    f'{prefix}{name}' for prefix in ('ERS_', 'RS_BENCHMARK_') for name in REGISTRATION))

@pytest.fixture(autouse=True)
def clear_protocol(monkeypatch):
    for key in KEYS: monkeypatch.delenv(key, raising=False)


def bind(monkeypatch, root=None, *, prefix='ERS_'):
    raw = ((root or project_root()) / 'resources/data-analysis-result.schema.json').read_bytes()
    monkeypatch.setenv('RS_FORWARD_CASE_ID', 'fixture')
    monkeypatch.setenv(f'{prefix}INPUT_PROTOCOL', 'asset-discovery-v1')
    monkeypatch.setenv(f'{prefix}RESULT_SCHEMA_ID', 'structured-input-v3')
    monkeypatch.setenv(f'{prefix}RESULT_SCHEMA_SHA256', hashlib.sha256(raw).hexdigest())
    return raw


def test_standalone_and_batch_publish_exact_current_bytes(monkeypatch):
    raw = bind(monkeypatch)
    for batch in (True, False):
        if not batch:
            for key in KEYS: monkeypatch.delenv(key, raising=False)
        result = catalogs.read_resource_result('rs://schemas/data-analysis-result')
        assert result.contents[0].text.encode() == raw
        assert json.loads(result.contents[0].text)['$id'].endswith(':structured-input-v3')
        assert 'input.json' not in prompts.guide()


def test_old_batch_environment_names_are_rejected(monkeypatch):
    bind(monkeypatch, prefix='RS_BENCHMARK_')
    with pytest.raises(ValueError, match='unsupported_result_schema'):
        prompts.guide()


@pytest.mark.parametrize('missing', [f'ERS_{name}' for name in REGISTRATION])
def test_missing_batch_registration_rejected(monkeypatch, missing):
    bind(monkeypatch); monkeypatch.delenv(missing)
    with pytest.raises(ValueError) as caught: prompts.guide()
    assert getattr(caught.value, 'code', None) == 'unsupported_result_schema'


@pytest.mark.parametrize('protocol', ['input-summary-v1', '../../other'])
def test_old_or_unknown_protocol_rejected(monkeypatch, protocol):
    monkeypatch.setenv('ERS_INPUT_PROTOCOL', protocol)
    with pytest.raises(ValueError) as caught: prompts.guide()
    assert getattr(caught.value, 'code', None) == 'unsupported_result_schema'


def test_old_id_and_drift_are_distinct_and_sanitized(monkeypatch, tmp_path):
    bind(monkeypatch)
    monkeypatch.setenv('ERS_RESULT_SCHEMA_ID', 'structured-input-v1')
    with pytest.raises(ValueError) as caught: prompts.guide()
    assert getattr(caught.value, 'code', None) == 'unsupported_result_schema'
    bind(monkeypatch)
    monkeypatch.setenv('ERS_RESULT_SCHEMA_SHA256', '0' * 64)
    with pytest.raises(ValueError) as caught: prompts.guide()
    assert getattr(caught.value, 'code', None) != 'unsupported_result_schema'
    assert str(project_root()) not in str(caught.value)


def test_crlf_bytes_survive_resource_publication(tmp_path, monkeypatch):
    directory = tmp_path / 'resources'; directory.mkdir()
    raw = (project_root() / 'resources/data-analysis-result.schema.json').read_bytes().replace(b'\n', b'\r\n')
    (directory / 'data-analysis-result.schema.json').write_bytes(raw)
    bind(monkeypatch, tmp_path)
    result = catalogs.read_resource_result('rs://schemas/data-analysis-result', tmp_path)
    assert result.contents[0].text.encode() == raw


def test_standalone_explicit_current_protocol_needs_no_batch_registration(monkeypatch):
    monkeypatch.setenv('ERS_INPUT_PROTOCOL', 'asset-discovery-v1')
    result = catalogs.read_resource_result('rs://schemas/data-analysis-result')
    assert json.loads(result.contents[0].text)['$id'].endswith(':structured-input-v3')
