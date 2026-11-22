"""Regression checks for the public benchmark contract and isolation rules.

Run with the validator's jsonschema dependency installed:
    python -m unittest discover -s scripts/tests -p 'test_benchmark_catalogs.py'
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
VALIDATOR_PATH = REPOSITORY_ROOT / "scripts" / "validate_benchmark_catalogs.py"
SPEC = importlib.util.spec_from_file_location("benchmark_catalog_validator", VALIDATOR_PATH)
assert SPEC is not None and SPEC.loader is not None
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


class BenchmarkCatalogValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="benchmark-catalog-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for relative in (
            "resources/TaskSet.json",
            "resources/GlobalElementList.json",
            "schemas/benchmark-common.schema.json",
            "schemas/task-set.schema.json",
            "schemas/global-element-list.schema.json",
            "tools/registry.json",
            "tools/registry.schema.json",
        ):
            destination = self.root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPOSITORY_ROOT / relative, destination)
        self.original_tasks = json.loads((self.root / "resources" / "TaskSet.json").read_text(encoding="utf-8"))
        self.original_elements = json.loads(
            (self.root / "resources" / "GlobalElementList.json").read_text(encoding="utf-8")
        )
        self.original_registry = json.loads(
            (self.root / "tools" / "registry.json").read_text(encoding="utf-8")
        )
        self.reset_catalogs()

    def reset_catalogs(self):
        self.tasks = copy.deepcopy(self.original_tasks)
        self.elements = copy.deepcopy(self.original_elements)
        self.registry = copy.deepcopy(self.original_registry)

    def write_catalogs(self):
        for name, data in (
            ("resources/TaskSet.json", self.tasks),
            ("resources/GlobalElementList.json", self.elements),
            ("tools/registry.json", self.registry),
        ):
            (self.root / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def assert_rejected(self, pattern=None):
        self.write_catalogs()
        if pattern is None:
            with self.assertRaises(ValueError):
                VALIDATOR.validate(self.root)
        else:
            with self.assertRaisesRegex(ValueError, pattern):
                VALIDATOR.validate(self.root)

    def test_release_validates_from_an_independent_root(self):
        result = VALIDATOR.validate(self.root)
        self.assertEqual(result["status"], "valid")
        self.assertEqual(result["schema_version"], "3.1.0")
        self.assertEqual(result["tasks"], len(self.tasks["tasks"]))
        self.assertEqual(result["elements"], len(self.elements["elements"]))

    def test_schema_rejects_extra_implementation_and_routing_fields(self):
        cases = (
            ("task", "tools", ["example_tool"]),
            ("task", "element_ids", ["example_element"]),
            ("element", "task_ids", ["T01"]),
            ("output", "checkpoint", "example_weights"),
            ("input", "implementation_hint", "undocumented field"),
        )
        for location, key, value in cases:
            with self.subTest(location=location, key=key):
                self.reset_catalogs()
                target = {
                    "task": self.tasks["tasks"][0],
                    "element": self.elements["elements"][0],
                    "output": self.tasks["tasks"][0]["outputs"][0],
                    "input": self.tasks["tasks"][0]["input_requirements"],
                }[location]
                target[key] = value
                self.assert_rejected("Additional properties")

    def test_duplicate_json_keys_are_rejected_at_every_depth(self):
        path = self.root / "resources" / "TaskSet.json"
        for nested in (False, True):
            with self.subTest(nested=nested):
                self.write_catalogs()
                raw = path.read_text(encoding="utf-8")
                if nested:
                    task_id = self.tasks["tasks"][0]["task_id"]
                    token = json.dumps("task_id") + ": " + json.dumps(task_id)
                    self.assertIn(token, raw)
                    raw = raw.replace(token, token + ", " + token, 1)
                else:
                    raw = '{"schema_version": "duplicate", ' + raw[1:]
                path.write_text(raw, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                    VALIDATOR.validate(self.root)

    def test_duplicate_identity_is_rejected_even_when_content_differs(self):
        for kind, field in (("tasks", "task_id"), ("elements", "element_id")):
            with self.subTest(kind=kind):
                self.reset_catalogs()
                rows = self.tasks[kind] if kind == "tasks" else self.elements[kind]
                duplicate = copy.deepcopy(rows[0])
                duplicate["name"] += "（另一条记录）"
                rows.append(duplicate)
                self.assert_rejected("duplicate " + field)

    def test_unknown_parent_is_rejected(self):
        self.elements["elements"][0]["parent_id"] = "missing_parent_for_test"
        self.assert_rejected("unknown parent")

    def test_unknown_parent_further_along_chain_is_rejected_without_key_error(self):
        first, second = self.elements["elements"][:2]
        first["parent_id"] = second["element_id"]
        second["parent_id"] = "missing_parent_for_test"
        self.assert_rejected("unknown parent")

    def test_direct_and_indirect_parent_cycles_are_rejected(self):
        for indirect in (False, True):
            with self.subTest(indirect=indirect):
                self.reset_catalogs()
                first, second = self.elements["elements"][:2]
                first["parent_id"] = second["element_id"] if indirect else first["element_id"]
                if indirect:
                    second["parent_id"] = first["element_id"]
                self.assert_rejected("cyclic")

    def test_unused_temporal_and_evaluation_structures_are_rejected(self):
        for field, value in (("temporal", {"mode": "single_epoch"}), ("evaluation", {})):
            with self.subTest(field=field):
                self.reset_catalogs()
                target = self.tasks["tasks"][0]
                if field == "temporal":
                    target = target["input_requirements"]
                target[field] = value
                self.assert_rejected("Additional properties")

    def test_catalog_schema_accepts_sar_physical_types_but_rejects_unknown(self):
        for value in ("sar_detected", "sar_complex"):
            with self.subTest(value=value):
                self.reset_catalogs()
                self.tasks["tasks"][0]["input_requirements"]["data_types"] = [value]
                self.write_catalogs()
                self.assertEqual(VALIDATOR.validate(self.root)["status"], "valid")
        for value in ("unknown", "SAR"):
            with self.subTest(value=value):
                self.reset_catalogs()
                self.tasks["tasks"][0]["input_requirements"]["data_types"] = [value]
                self.assert_rejected()

    def test_t01_admits_detected_sar_target_chips(self):
        tasks = {task["task_id"]: task for task in self.tasks["tasks"]}
        t01_input = tasks["T01"]["input_requirements"]
        self.assertEqual(t01_input["data_types"], ["optical_rgb", "sar_detected"])
        self.assertNotIn("sar_complex", t01_input["data_types"])
        self.assertIn("SAR 目标切片", t01_input["observation_unit"])
        self.assertTrue(any("幅度或功率" in item for item in t01_input["constraints"]))
        tools = {tool["tool_id"]: tool for tool in self.registry["tools"]}
        self.assertEqual(tools["mstar_sca_conet_classify_targets"]["task_support"]["T01"], "full")

    def test_release_preserves_t02_and_honest_partial_support(self):
        tasks = {task["task_id"]: task for task in self.tasks["tasks"]}
        self.assertEqual(list(tasks), [f"T{number:02d}" for number in range(1, 13)])
        self.assertEqual(tasks["T10"]["name"], "区域功能与土地利用分类")
        self.assertEqual(tasks["T11"]["name"], "线状网络提取和连通结构")
        self.assertEqual(tasks["T12"]["name"], "对象空间关系/场景图")
        outputs = {row["name"] for row in tasks["T02"]["outputs"]}
        self.assertEqual(outputs, {"subject_id", "class_path", "deepest_supported_label", "stop_reason"})
        tools = {tool["tool_id"]: tool for tool in self.registry["tools"]}
        drnet = tools["drnet_detect_oriented_objects"]
        self.assertEqual(drnet["task_support"]["T02"], "partial")
        self.assertIn("fixed parent-class mapping", drnet["task_support_notes"]["T02"])
        self.assertIn("per-level confidence", drnet["task_support_notes"]["T02"])
        polyworld = tools["polyworld_extract_building_polygons"]
        self.assertEqual(polyworld["task_support"]["T04"], "partial")
        self.assertIn("No complete instance separation", polyworld["task_support_notes"]["T04"])
        flair = tools["flair_predict_land_cover"]
        self.assertEqual(flair["task_support"]["T09"], "partial")
        self.assertIn("must be sliced upstream", flair["task_support_notes"]["T09"])
        fmow = tools["fmow_classify_land_use"]
        self.assertEqual(fmow["task_support"]["T10"], "partial")
        self.assertIn("Single-image evidence only", fmow["task_support_notes"]["T10"])
        sgg = tools["sgg_predict_scene_graph"]
        self.assertEqual(sgg["task_support"]["T12"], "partial")
        self.assertIn("opaque positional placeholders", sgg["task_support_notes"]["T12"])
        self.assertEqual(tools["dpa_predict_land_cover"]["task_support"]["T09"], "full")
        self.assertEqual(tools["satmae_classify_scene"]["task_support"]["T10"], "full")
        self.assertEqual(tools["samroad_extract_road_network"]["task_support"]["T11"], "full")
        self.assertEqual(len(self.elements["elements"]), 15)

    def test_fmow_element_mapping_admits_only_semantic_equivalents(self):
        tools = {tool["tool_id"]: tool for tool in self.registry["tools"]}
        fmow = tools["fmow_classify_land_use"]
        mapping = fmow["label_to_element"]
        self.assertEqual(len(mapping), 19)
        self.assertEqual(set(fmow["element_ids"]), set(mapping.values()))
        for element_id in set(mapping.values()):
            self.assertIn(element_id, {e["element_id"] for e in self.elements["elements"]})

    def test_unsupported_model_outputs_are_not_mandatory(self):
        tasks = {task["task_id"]: task for task in self.tasks["tasks"]}
        self.assertNotIn("abstained", {o["name"] for o in tasks["T01"]["outputs"]})
        self.assertNotIn("anomaly_regions", {o["name"] for o in tasks["T07"]["outputs"]})
        self.assertNotIn("uncertain_regions", {o["name"] for o in tasks["T07"]["outputs"]})

    def test_empty_and_whitespace_text_are_rejected(self):
        for value in ("", " \t\n"):
            with self.subTest(value=value):
                self.reset_catalogs()
                self.tasks["tasks"][0]["definition"] = value
                self.assert_rejected()

    def test_every_registered_task_contract_is_required(self):
        task_ids = {tid for tool in self.registry["tools"] for tid in tool.get("task_ids", [])}
        for task_id in task_ids:
            with self.subTest(task_id=task_id):
                self.reset_catalogs()
                self.tasks["tasks"] = [t for t in self.tasks["tasks"] if t["task_id"] != task_id]
                self.assert_rejected("task_ids: unknown catalog references.*" + task_id)

    def test_registry_schema_is_checked_before_its_references(self):
        cases = (
            ("task_ids", "T01"),
            ("element_ids", [None]),
            ("label_to_element", {"label": ["ship"]}),
            ("task_support", {"T01": "unsupported"}),
            ("unsupported_field", True),
        )
        for field, value in cases:
            with self.subTest(field=field):
                self.reset_catalogs()
                self.registry["tools"][0][field] = value
                self.assert_rejected("tools/registry.json:")

    def test_duplicate_tool_id_is_rejected(self):
        duplicate = copy.deepcopy(self.registry["tools"][0])
        duplicate["role"] = "another_role"
        self.registry["tools"].append(duplicate)
        self.assert_rejected("duplicate tool_id")

    def test_registry_references_must_resolve(self):
        cases = (
            ("task_ids", ["T99"]),
            ("element_ids", ["unknown_element"]),
            ("label_to_element", {"test.label": "unknown_element"}),
        )
        for field, value in cases:
            with self.subTest(field=field):
                self.reset_catalogs()
                self.registry["tools"][0][field] = value
                self.assert_rejected(field + ": unknown catalog references")

    def test_registered_element_cannot_be_removed(self):
        self.elements["elements"] = [e for e in self.elements["elements"] if e["element_id"] != "ship"]
        self.assert_rejected("element_ids: unknown catalog references.*ship")

    def test_support_metadata_cannot_reference_unassigned_tasks(self):
        for field in ("task_support", "task_support_notes"):
            with self.subTest(field=field):
                self.reset_catalogs()
                tool = self.registry["tools"][0]
                self.assertEqual(tool["task_ids"], [])
                tool[field] = {self.tasks["tasks"][0]["task_id"]: "partial"}
                self.assert_rejected(field + ": tasks absent from task_ids")

    def test_per_task_support_must_cover_every_registered_task(self):
        for empty in (False, True):
            with self.subTest(empty=empty):
                self.reset_catalogs()
                tool = next(tool for tool in self.registry["tools"] if tool["method_id"] == "drnet")
                if empty:
                    tool["task_support"] = {}
                else:
                    del tool["task_support"]["T02"]
                self.assert_rejected(tool["tool_id"] + r"\.task_support: missing registered tasks.*T02")

    def test_partial_support_requires_notes(self):
        for state in ("omitted", "null", "empty"):
            with self.subTest(state=state):
                self.reset_catalogs()
                tool = next(tool for tool in self.registry["tools"] if tool["method_id"] == "asd")
                if state == "omitted":
                    del tool["task_support_notes"]
                else:
                    tool["task_support_notes"] = None if state == "null" else {}
                self.assert_rejected(tool["tool_id"] + r"\.task_support_notes: missing partial support notes.*T07")

    def test_support_notes_must_contain_non_whitespace_text(self):
        for tool_id, task_id in (("asd_detect_anomalies", "T07"), ("p2net_classify_ships", "T01")):
            for note in ("", " \t\n"):
                with self.subTest(tool_id=tool_id, note=note):
                    self.reset_catalogs()
                    tool = next(tool for tool in self.registry["tools"] if tool["tool_id"] == tool_id)
                    tool["task_support_notes"][task_id] = note
                    self.assert_rejected(tool_id + r"\.task_support_notes: blank notes.*" + task_id)

    def test_overall_and_per_task_support_cannot_conflict(self):
        for overall, conflict in (("full", "T02"), ("partial", "T03")):
            with self.subTest(overall=overall):
                self.reset_catalogs()
                tool = next(tool for tool in self.registry["tools"] if tool["method_id"] == "drnet")
                tool["support_level"] = overall
                self.assert_rejected(tool["tool_id"] + r"\.task_support: conflicts with support_level.*" + conflict)

    def test_overall_partial_support_requires_notes_for_all_tasks(self):
        tool = next(tool for tool in self.registry["tools"] if tool["method_id"] == "drnet")
        tool.pop("task_support")
        tool["support_level"] = "partial"
        # The existing T02 note cannot explain the newly partial T03 support.
        self.assert_rejected(tool["tool_id"] + r"\.task_support_notes: missing partial support notes.*T03")

    def test_overall_partial_support_with_complete_notes_is_valid(self):
        for explicit_per_task in (False, True):
            with self.subTest(explicit_per_task=explicit_per_task):
                self.reset_catalogs()
                tool = next(tool for tool in self.registry["tools"] if tool["method_id"] == "drnet")
                tool["support_level"] = "partial"
                if explicit_per_task:
                    tool["task_support"] = {task_id: "partial" for task_id in tool["task_ids"]}
                else:
                    tool.pop("task_support")
                tool["task_support_notes"] = {task_id: "Only the stated subset is supported." for task_id in tool["task_ids"]}
                self.write_catalogs()
                self.assertEqual(VALIDATOR.validate(self.root)["status"], "valid")

    def test_optional_support_declarations_can_be_omitted_or_null(self):
        for explicit_null in (False, True):
            with self.subTest(explicit_null=explicit_null):
                self.reset_catalogs()
                tool = next(tool for tool in self.registry["tools"] if tool["tool_id"] == "p2net_classify_ships")
                for field in ("support_level", "task_support", "task_support_notes"):
                    if explicit_null:
                        tool[field] = None
                    else:
                        tool.pop(field, None)
                self.write_catalogs()
                self.assertEqual(VALIDATOR.validate(self.root)["status"], "valid")

    def test_empty_per_task_support_is_valid_for_taskless_discovery(self):
        tool = next(tool for tool in self.registry["tools"] if tool.get("role") == "model_discovery")
        tool["task_support"] = {}
        tool["task_support_notes"] = {}
        self.write_catalogs()
        self.assertEqual(VALIDATOR.validate(self.root)["status"], "valid")

    def test_unregistered_catalog_entries_are_rejected(self):
        for kind, field, new_id in (
            ("tasks", "task_id", "T99"),
            ("elements", "element_id", "unregistered_element"),
        ):
            with self.subTest(kind=kind):
                self.reset_catalogs()
                rows = self.tasks[kind] if kind == "tasks" else self.elements[kind]
                extra = copy.deepcopy(rows[0])
                extra[field] = new_id
                rows.append(extra)
                self.assert_rejected(kind + " without registered tool support")

    def test_required_ancestors_are_admitted_without_direct_registration(self):
        child = self.elements["elements"][0]
        for parent_id in ("test_parent", "test_grandparent"):
            parent = copy.deepcopy(child)
            parent["element_id"] = parent_id
            parent.pop("parent_id", None)
            child["parent_id"] = parent_id
            self.elements["elements"].append(parent)
            child = parent
        self.write_catalogs()
        self.assertEqual(VALIDATOR.validate(self.root)["status"], "valid")

    def test_label_mapping_target_is_admitted_without_element_ids(self):
        extra = copy.deepcopy(self.elements["elements"][0])
        extra["element_id"] = "label_only_element"
        self.elements["elements"].append(extra)
        tool = next(tool for tool in self.registry["tools"] if tool.get("task_ids"))
        tool["label_to_element"] = {"test.label": extra["element_id"]}
        self.write_catalogs()
        self.assertEqual(VALIDATOR.validate(self.root)["status"], "valid")

    def test_empty_optional_mappings_and_partial_support_are_valid(self):
        discovery = next(tool for tool in self.registry["tools"] if tool.get("role") == "model_discovery")
        self.assertEqual(discovery["task_ids"], [])
        self.assertEqual(discovery["element_ids"], [])
        discovery.pop("task_ids")
        discovery.pop("element_ids")
        discovery["label_to_element"] = None
        discovery["task_support"] = None
        discovery["task_support_notes"] = None
        anomaly = next(tool for tool in self.registry["tools"] if tool["method_id"] == "asd")
        self.assertEqual(anomaly["element_ids"], [])
        self.assertIn("partial", anomaly["task_support"].values())
        self.assertTrue(anomaly["task_support_notes"])
        self.write_catalogs()
        self.assertEqual(VALIDATOR.validate(self.root)["status"], "valid")

    def test_new_registered_task_and_element_do_not_require_fixed_counts(self):
        task = copy.deepcopy(self.tasks["tasks"][0])
        task["task_id"] = "T99"
        self.tasks["tasks"].append(task)
        element = copy.deepcopy(self.elements["elements"][0])
        element["element_id"] = "new_registered_element"
        self.elements["elements"].append(element)
        tool = copy.deepcopy(next(tool for tool in self.registry["tools"] if tool.get("task_ids")))
        tool.update(
            tool_id="example_analyze_objects",
            task_ids=[task["task_id"]],
            element_ids=[element["element_id"]],
            task_support={task["task_id"]: "partial"},
            task_support_notes={task["task_id"]: "Only the declared result subset is supported."},
        )
        tool.pop("label_to_element", None)
        tool.pop("support_level", None)
        self.registry["tools"].append(tool)
        self.write_catalogs()
        result = VALIDATOR.validate(self.root)
        self.assertEqual(result["tasks"], len(self.original_tasks["tasks"]) + 1)
        self.assertEqual(result["elements"], len(self.original_elements["elements"]) + 1)

    def test_task_removed_together_with_its_registration_is_valid(self):
        self.tasks["tasks"] = [task for task in self.tasks["tasks"] if task["task_id"] != "T01"]
        self.registry["tools"] = [tool for tool in self.registry["tools"] if "T01" not in tool.get("task_ids", [])]
        self.write_catalogs()
        self.assertEqual(VALIDATOR.validate(self.root)["status"], "valid")

    def test_text_cannot_encode_cross_catalog_or_cross_task_routes(self):
        element_id = self.elements["elements"][0]["element_id"]
        cases = (
            ("task", f"仅对 {element_id} 执行该分析。"),
            ("task", "先执行 T02 再继续。"),
            ("task", "先执行T02再继续。"),
            ("element", "识别后执行 T01。"),
            ("element", "识别后执行T01任务。"),
        )
        for location, value in cases:
            with self.subTest(location=location, value=value):
                self.reset_catalogs()
                row = self.tasks["tasks"][0] if location == "task" else self.elements["elements"][0]
                row["definition"] = value
                self.assert_rejected()

    def test_catalog_descriptions_do_not_bypass_route_isolation(self):
        element_id = self.elements["elements"][0]["element_id"]
        for location, value in (("task", f"对象 {element_id} 的分析规范。"), ("element", "执行T01任务。")):
            with self.subTest(location=location):
                self.reset_catalogs()
                catalog = self.tasks if location == "task" else self.elements
                catalog["description"] = value
                self.assert_rejected()

    def test_implementation_references_are_rejected_inside_text(self):
        for value in (
            "调用 tools/RemoteSensingAlgorithms/example 执行。",
            "调用 DRNet 执行。",
            "输入位于 RS-Data/data 下。",
            "结果位于 RS-Dataset/outputs 下。",
            "参见 M-R01。",
            "基于 D-R01 数据源。",
            "参见 https://example.invalid/model。",
        ):
            with self.subTest(value=value):
                self.reset_catalogs()
                self.tasks["tasks"][0]["definition"] = value
                self.assert_rejected()

    def test_absolute_paths_are_rejected_across_platforms(self):
        for value in (
            "/home/example/data/image.tif",
            "/data/benchmark/image.tif",
            "/opt/models/weights.bin",
            "路径为/home/example/image.tif",
            r"C:\benchmark\image.tif",
            r"\\fileserver\benchmark\image.tif",
        ):
            with self.subTest(value=value):
                self.reset_catalogs()
                self.tasks["tasks"][0]["input_requirements"]["constraints"] = [value]
                self.assert_rejected()

    def test_duplicate_output_names_are_rejected(self):
        rows = self.tasks["tasks"][0]["outputs"]
        duplicate = copy.deepcopy(rows[0])
        duplicate["description"] += "（不同说明）"
        rows.append(duplicate)
        self.assert_rejected("duplicate name")

    def test_catalog_versions_must_be_released_as_a_pair(self):
        self.tasks["catalog_version"] = "2.99.0"
        self.assert_rejected("catalog versions must be released together")

    def test_catalog_version_can_advance_independently_of_schema_version(self):
        for version in ("5.5.1", "5.6.0"):
            with self.subTest(version=version):
                self.tasks["catalog_version"] = version
                self.elements["catalog_version"] = version
                self.assertEqual(self.tasks["schema_version"], "3.1.0")
                self.assertEqual(self.elements["schema_version"], "3.1.0")
                self.write_catalogs()
                self.assertEqual(VALIDATOR.validate(self.root)["schema_version"], "3.1.0")


if __name__ == "__main__":
    unittest.main()
