#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["jsonschema==4.23.0"]
# ///
"""Validate public catalogs and their maintenance registry without model dependencies.

Run from any directory: uv run scripts/validate_benchmark_catalogs.py
The optional --root is intended for checking a copied or staged benchmark release.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource


FORBIDDEN_KEYS = {
    "element_ids", "task_ids", "tool_id", "tool_ids", "tools", "methods",
    "method", "method_id", "method_ids", "dataset", "datasets", "dataset_id",
    "dataset_ids", "source_dataset", "label_sets", "class_id", "class_index",
    "dependencies", "prerequisites", "pipeline", "mcp_tool", "checkpoint",
    "weights", "supported_tasks", "required_tools", "target_elements",
}
IMPLEMENTATION_REFERENCE = re.compile(
    r"(?:https?://|(?<![A-Za-z0-9_./])/[A-Za-z0-9_.-]+/|"
    r"[A-Za-z]:[\\/]|\\\\[^\\\s]+\\[^\s]+|"
    r"tools/|methods/|method-Datasets|method-checkpoints|"
    r"\bM-(?:R|S|T)\d|\bP-[MR]\d|\bD-(?:R|S|T|P)\d|"
    r"P[²2]Net|DRNet|FAIR1M|FGSC(?:R)?-|RoofMapNet|PolyWorld|\bASD\b|"
    r"RS-Dataset|RS-Data(?![A-Za-z0-9_]))",
    re.IGNORECASE,
)
TASK_REFERENCE = re.compile(r"(?<![A-Za-z0-9_])T\d{2}(?![A-Za-z0-9_])")


def load_json(path: Path) -> dict:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def walk(value, path="$"):
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN_KEYS:
                raise ValueError(f"{path}.{key}: implementation or cross-catalog field is forbidden")
            yield from walk(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk(child, f"{path}[{index}]")
    elif isinstance(value, str):
        yield path, value


def unique_ids(rows, field, label):
    values = [row[field] for row in rows]
    if len(values) != len(set(values)):
        raise ValueError(f"{label}: duplicate {field}")
    return set(values)


def validate_tool_coverage(root: Path, task_ids: set, element_ids: set, parents: dict):
    """Check admitted concepts without exposing maintenance mappings to public catalogs."""
    schema = load_json(root / "tools" / "registry.schema.json")
    Draft202012Validator.check_schema(schema)
    data = load_json(root / "tools" / "registry.json")
    errors = sorted(
        Draft202012Validator(schema).iter_errors(data),
        key=lambda e: str(list(e.absolute_path)),
    )
    if errors:
        raise ValueError("\n".join(f"tools/registry.json:{list(e.absolute_path)}: {e.message}" for e in errors))

    unique_ids(data["tools"], "tool_id", "tools/registry.json tools")
    registered_tasks = set()
    registered_elements = set()
    for tool in data["tools"]:
        tid = tool["tool_id"]
        tool_tasks = set(tool.get("task_ids", []))
        tool_elements = set(tool.get("element_ids", []))
        label_elements = set((tool.get("label_to_element") or {}).values())
        for field, references, known_ids in (
            ("task_ids", tool_tasks, task_ids),
            ("element_ids", tool_elements, element_ids),
            ("label_to_element", label_elements, element_ids),
        ):
            unknown = references - known_ids
            if unknown:
                raise ValueError(f"tools/registry.json:{tid}.{field}: unknown catalog references {sorted(unknown)}")
        for field in ("task_support", "task_support_notes"):
            unassigned = set(tool.get(field) or {}) - tool_tasks
            if unassigned:
                raise ValueError(f"tools/registry.json:{tid}.{field}: tasks absent from task_ids {sorted(unassigned)}")
        task_support = tool.get("task_support")
        support_level = tool.get("support_level")
        if task_support is not None:
            missing = tool_tasks - set(task_support)
            if missing:
                raise ValueError(f"tools/registry.json:{tid}.task_support: missing registered tasks {sorted(missing)}")
            if support_level:
                conflicts = {task for task, level in task_support.items() if level != support_level}
                if conflicts:
                    raise ValueError(
                        f"tools/registry.json:{tid}.task_support: conflicts with support_level "
                        f"{support_level!r} for tasks {sorted(conflicts)}"
                    )
        notes = tool.get("task_support_notes") or {}
        blank_notes = {task for task, note in notes.items() if not note.strip()}
        if blank_notes:
            raise ValueError(f"tools/registry.json:{tid}.task_support_notes: blank notes for tasks {sorted(blank_notes)}")
        partial_tasks = {task for task, level in (task_support or {}).items() if level == "partial"}
        if support_level == "partial":
            partial_tasks.update(tool_tasks)
        missing_notes = partial_tasks - set(notes)
        if missing_notes:
            raise ValueError(f"tools/registry.json:{tid}.task_support_notes: missing partial support notes for tasks {sorted(missing_notes)}")
        registered_tasks.update(tool_tasks)
        registered_elements.update(tool_elements | label_elements)

    # Parent integrity and acyclicity are checked before walking these chains.
    for element_id in tuple(registered_elements):
        parent = parents[element_id]
        while parent is not None:
            registered_elements.add(parent)
            parent = parents[parent]
    extra_tasks = task_ids - registered_tasks
    extra_elements = element_ids - registered_elements
    if extra_tasks:
        raise ValueError(f"tasks without registered tool support: {sorted(extra_tasks)}")
    if extra_elements:
        raise ValueError(f"elements without registered tool support or required ancestry: {sorted(extra_elements)}")


def validate(root: Path) -> dict:
    schema_names = ("benchmark-common", "task-set", "global-element-list")
    registry = Registry()
    schema_uris = {}
    for name in schema_names:
        path = root / "schemas" / f"{name}.schema.json"
        schema = load_json(path)
        Draft202012Validator.check_schema(schema)
        uri = path.resolve().as_uri()
        registry = registry.with_resource(uri, Resource.from_contents(schema))
        schema_uris[name] = uri

    catalogs = {}
    for filename, schema_name in (
        ("TaskSet.json", "task-set"),
        ("GlobalElementList.json", "global-element-list"),
    ):
        data = load_json(root / "resources" / filename)
        validator = Draft202012Validator({"$ref": schema_uris[schema_name]}, registry=registry)
        errors = sorted(validator.iter_errors(data), key=lambda e: str(list(e.absolute_path)))
        if errors:
            raise ValueError("\n".join(f"{filename}:{list(e.absolute_path)}: {e.message}" for e in errors))
        for path, value in walk(data):
            if IMPLEMENTATION_REFERENCE.search(value):
                raise ValueError(f"{filename}:{path}: implementation/source/path reference")
        catalogs[filename] = data

    tasks = catalogs["TaskSet.json"]["tasks"]
    elements = catalogs["GlobalElementList.json"]["elements"]
    task_ids = unique_ids(tasks, "task_id", "tasks")
    element_ids = unique_ids(elements, "element_id", "elements")
    for path, value in walk(catalogs["GlobalElementList.json"]):
        if TASK_REFERENCE.search(value):
            raise ValueError(f"GlobalElementList.json:{path}: task ID in element catalog")
    for path, value in walk(catalogs["TaskSet.json"]):
        if re.fullmatch(r"\$\.tasks\[\d+\]\.task_id", path):
            continue
        if TASK_REFERENCE.search(value):
            raise ValueError(f"TaskSet.json:{path}: cross-task routing reference")
        if any(re.search(rf"(?<![a-z0-9_]){re.escape(eid)}(?![a-z0-9_])", value) for eid in element_ids):
            raise ValueError(f"TaskSet.json:{path}: element ID in task catalog")
    parents = {e["element_id"]: e.get("parent_id") for e in elements}
    for element in elements:
        eid = element["element_id"]
        if element.get("parent_id") is not None and element["parent_id"] not in element_ids:
            raise ValueError(f"{eid}: unknown parent {element['parent_id']}")
    for eid in element_ids:
        seen = set()
        current = eid
        while current is not None:
            if current in seen:
                raise ValueError(f"{eid}: cyclic ontology parent chain")
            seen.add(current)
            current = parents[current]

    for task in tasks:
        tid = task["task_id"]
        unique_ids(task["outputs"], "name", tid + " outputs")
    if catalogs["TaskSet.json"]["catalog_version"] != catalogs["GlobalElementList.json"]["catalog_version"]:
        raise ValueError("catalog versions must be released together")
    validate_tool_coverage(root, task_ids, element_ids, parents)
    return {
        "schema_version": catalogs["TaskSet.json"]["schema_version"],
        "catalog_version": catalogs["TaskSet.json"]["catalog_version"],
        "tasks": len(tasks), "elements": len(elements), "status": "valid",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        summary = validate(args.root.resolve())
    except (ValueError, OSError) as error:
        parser.exit(1, f"catalog validation failed: {error}\n")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
