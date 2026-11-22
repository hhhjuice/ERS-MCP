"""Public benchmark catalogs and result contract served as read-only MCP resources."""
import json

from mcp.types import (ListResourcesResult, ReadResourceResult, Resource,
                       TextResourceContents)
from rs_tool_contracts.paths import project_root

from .input_protocol import resource_path, RESULT_SCHEMA_URN

MIME = "application/json"
RESOURCES = (
    ("rs://catalogs/task-set", "TaskSet.json", "任务集（公共任务目录）", "tasks"),
    ("rs://catalogs/global-element-list", "GlobalElementList.json", "全要素清单（公共要素目录）", "elements"),
    ("rs://schemas/data-analysis-result", "data-analysis-result.schema.json", "数据分析结果契约（JSON Schema）", None),
)


class UnknownResource(ValueError):
    """The requested URI is outside the published catalogs."""


def _read(repo, filename, collection):
    path = resource_path(repo, filename)
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"Resource file is unreadable: {filename}") from error
    if not text.strip():
        raise ValueError(f"Resource file is empty: {filename}")
    try:
        document = json.loads(text)
    except ValueError as error:
        raise ValueError(f"Resource file is not valid JSON: {filename}") from error
    if not isinstance(document, dict):
        raise ValueError(f"Resource file is not a JSON object: {filename}")
    if filename == "data-analysis-result.schema.json" and document.get("$id") != RESULT_SCHEMA_URN:
        raise ValueError("Canonical result schema identity changed")
    if collection is not None and not isinstance(document.get(collection), list):
        raise ValueError(f"Catalog file lacks its {collection} collection: {filename}")
    return text


def list_resources_result(repo=None):
    return ListResourcesResult(resources=[
        Resource(uri=uri, name=name, mime_type=MIME, description=description)
        for uri, name, description, _ in RESOURCES])


def read_resource_result(uri, repo=None):
    root = repo or project_root()
    for candidate, filename, _, collection in RESOURCES:
        if uri == candidate:
            return ReadResourceResult(contents=[
                TextResourceContents(uri=uri, mime=MIME, text=_read(root, filename, collection))])
    raise UnknownResource(f"Unknown resource: {uri}")
