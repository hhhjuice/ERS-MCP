import json

import pytest

from rs_benchmark_mcp import catalogs
from rs_tool_contracts.paths import project_root


def test_listing_exposes_the_public_catalogs_and_result_schema():
    listed = catalogs.list_resources_result(project_root()).resources
    assert {str(resource.uri) for resource in listed} == {
        "rs://catalogs/task-set", "rs://catalogs/global-element-list", "rs://schemas/data-analysis-result"}
    assert all(resource.mime_type == "application/json" for resource in listed)


def test_reads_return_the_repository_catalogs_verbatim():
    repo = project_root()
    for uri, filename, collection in (
            ("rs://catalogs/task-set", "TaskSet.json", "tasks"),
            ("rs://catalogs/global-element-list", "GlobalElementList.json", "elements")):
        text = catalogs.read_resource_result(uri, repo).contents[0].text
        assert text == (repo / "resources" / filename).read_text(encoding="utf-8")
        assert isinstance(json.loads(text)[collection], list)


def test_reads_return_the_result_schema_verbatim():
    repo = project_root()
    text = catalogs.read_resource_result("rs://schemas/data-analysis-result", repo).contents[0].text
    assert text == (repo / "resources/data-analysis-result.schema.json").read_text(encoding="utf-8")
    assert isinstance(json.loads(text), dict)


def test_unknown_uris_are_rejected():
    for uri in ("rs://catalogs/other", "rs://catalogs/task-set/x", "rs://schemas/other", "rs://elsewhere", "not-a-uri"):
        with pytest.raises(ValueError, match="Unknown resource"):
            catalogs.read_resource_result(uri, project_root())


def test_broken_catalog_files_report_path_free_errors(tmp_path):
    (tmp_path / "resources").mkdir()
    (tmp_path / "resources" / "TaskSet.json").write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        catalogs.read_resource_result("rs://catalogs/task-set", tmp_path)
    assert str(tmp_path) not in "not valid JSON"
    (tmp_path / "resources" / "GlobalElementList.json").write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        catalogs.read_resource_result("rs://catalogs/global-element-list", tmp_path)
    empty_root = tmp_path / "missing"
    empty_root.mkdir()
    with pytest.raises(ValueError, match="unreadable"):
        catalogs.read_resource_result("rs://catalogs/task-set", empty_root)
    valid = json.loads((project_root() / "resources" / "TaskSet.json").read_text(encoding="utf-8"))
    del valid["tasks"]
    (tmp_path / "resources" / "TaskSet.json").write_text(json.dumps(valid), encoding="utf-8")
    with pytest.raises(ValueError, match="tasks"):
        catalogs.read_resource_result("rs://catalogs/task-set", tmp_path)


def test_broken_result_schema_reports_path_free_errors(tmp_path):
    (tmp_path / "resources").mkdir()
    with pytest.raises(ValueError, match="unreadable"):
        catalogs.read_resource_result("rs://schemas/data-analysis-result", tmp_path)
    path = tmp_path / "resources/data-analysis-result.schema.json"
    path.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        catalogs.read_resource_result("rs://schemas/data-analysis-result", tmp_path)
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        catalogs.read_resource_result("rs://schemas/data-analysis-result", tmp_path)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object") as error:
        catalogs.read_resource_result("rs://schemas/data-analysis-result", tmp_path)
    assert str(tmp_path) not in str(error.value)
