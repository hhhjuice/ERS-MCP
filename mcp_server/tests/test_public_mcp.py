import asyncio
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest
from jsonschema import validate
from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import MCPError
from rs_tool_contracts.paths import project_root
from deployment_expectations import BASIC_TOOLS, PRODUCTION_TOOLS


def negotiated_instructions(session):
    if session.initialize_result is not None:
        return session.initialize_result.instructions
    discovered = session.discover_result
    return discovered.instructions if discovered is not None else None


def deployment_environment(data_dir):
    config = data_dir / "full.toml"
    config.write_text("", encoding="utf-8")
    env = dict(os.environ, ERS_CONFIG=str(config), ERS_DATA_ROOT=str(data_dir),
               ERS_OUTPUT_ROOT=str(data_dir / "results"), PYTHONDONTWRITEBYTECODE="1")
    env.pop("ERS_REGISTRY", None)
    return env


async def check_geometry_call(client, listing, data_dir):
    # A black 8 x 8 grayscale PNG provides a real reference frame without imaging dependencies in the gateway.
    (data_dir / "frame.png").write_bytes(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAAAAADhZOFXAAAADElEQVR4nGNgoA4AAABIAAEuuDx+AAAAAElFTkSuQmCC"))
    name = "shapely_measure_geometries"
    source = {"kind": "inline", "layer": {
        "frame": {"reference_path": "data/frame.png"},
        "features": [{"feature_id": "line",
                      "geometry": {"type": "LineString", "coordinates": [[0, 0], [3, 4]]}}],
    }}
    result = await client.call_tool(name, {"source": source})
    assert not result.is_error, result.content
    validate(result.structured_content, listing[name].output_schema)
    measurement = result.structured_content["result"]
    assert measurement["length_unit"] == "px"
    assert measurement["measurements"][0]["length"] == 5


@pytest.mark.parametrize("binding", ["manual", "json", "toml"])
def test_basic_deployment_from_another_workdir(tmp_path, binding):
    root = project_root()
    config = tmp_path / "basic.toml"
    data = tmp_path / "input"
    data.mkdir()
    config.write_text('[paths]\ndata_root = "input"\n[gateway]\nruntimes = ["basic_shared"]\n', encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ERS_")}
    if binding == "manual":
        server = {"command": "bash", "args": [str(root / "mcp_server/run.sh"), "--config", str(config)]}
    else:
        output = subprocess.check_output(
            [sys.executable, str(root / "mcp_server/scripts/client_config.py"), "--format", binding,
             "--config", config.name], cwd=tmp_path, env=env, text=True, timeout=15)
        servers = json.loads(output)["mcpServers"] if binding == "json" else tomllib.loads(output)["mcp"]["servers"]
        server = servers["everything-remote-sensing"]
    params = StdioServerParameters(command=server["command"], args=server["args"], cwd=str(data),
                                  env={**env, **server.get("env", {})})

    async def check():
        async with Client(params, read_timeout_seconds=60, mode="legacy") as client:
            info = client.session.initialize_result.server_info
            assert (info.name, info.title) == ("everything-remote-sensing", "Everything Remote Sensing")
            listing = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(listing) == BASIC_TOOLS
            assert [p.name for p in (await client.list_prompts()).prompts] == ["rs_data_analysis_guide"]
            assert (await client.get_prompt("rs_data_analysis_guide")).messages
            resources = (await client.list_resources()).resources
            assert {str(r.uri) for r in resources} == {
                "rs://catalogs/task-set", "rs://catalogs/global-element-list", "rs://schemas/data-analysis-result"}
            assert (await client.read_resource("rs://catalogs/task-set")).contents
            with pytest.raises(MCPError) as error:
                await client.call_tool("flair_list_models", {})
            assert error.value.code == -32602
            await check_geometry_call(client, listing, data)

    asyncio.run(check())


def test_unified_discovery_schemas_errors_and_legacy(tmp_path):
    async def check():
        root = project_root()
        env = deployment_environment(tmp_path)
        params = StdioServerParameters(command="bash", args=[str(root / "mcp_server/run.sh")], cwd=str(tmp_path), env=env)
        async with Client(params, read_timeout_seconds=120) as client:
            listing = {t.name: t for t in (await client.list_tools()).tools}
            assert set(listing) == PRODUCTION_TOOLS
            await check_geometry_call(client, listing, tmp_path)
            instructions = negotiated_instructions(client.session)
            assert instructions and "everything-remote-sensing" in instructions
            for source in ("fgsc", "fair1m", "rs-data/", "rs-dataset", "t01", "t02", "t04", "t07", "t12",
                           "packages.json", "rs_basic_mcp", "rs_perception_mcp", "rs_analysis_mcp",
                           "/home/", "/file/"):
                assert source not in instructions.lower()
            prompts = await client.list_prompts()
            assert [prompt.name for prompt in prompts.prompts] == ["rs_data_analysis_guide"]
            guide = await client.get_prompt("rs_data_analysis_guide")
            for source in ("fgsc", "fair1m", "rs-data/", "rs-dataset", "packages.json", "rs_basic_mcp",
                           "rs_perception_mcp", "rs_analysis_mcp", "/home/", "/file/"):
                assert source not in guide.messages[0].content.text.lower()
            # Public contracts are served as read-only resources, byte-identical
            # to the repository files the validators check.
            resources = await client.list_resources()
            assert {str(r.uri) for r in resources.resources} == {
                "rs://catalogs/task-set", "rs://catalogs/global-element-list", "rs://schemas/data-analysis-result"}
            for uri, filename, collection in (
                    ("rs://catalogs/task-set", "TaskSet.json", "tasks"),
                    ("rs://catalogs/global-element-list", "GlobalElementList.json", "elements")):
                body = (await client.read_resource(uri)).contents[0].text
                assert body == (root / "resources" / filename).read_text(encoding="utf-8")
                assert isinstance(json.loads(body)[collection], list)
            body = (await client.read_resource("rs://schemas/data-analysis-result")).contents[0].text
            assert body == (root / "resources/data-analysis-result.schema.json").read_text(encoding="utf-8")
            assert isinstance(json.loads(body), dict)
            for name, tool in listing.items():
                public_contract = json.dumps(tool.model_dump()).lower()
                for source in ("fgsc", "fair1m", "training_source", "crowdai", "roofmapset", "fas-datasets", "fas-checkpoints"):
                    assert source not in public_contract
                for suffix, schema in (("input",tool.input_schema),("output",tool.output_schema)):
                    assert schema == json.loads((root / f"tools/contracts/schemas/{name}.{suffix}.schema.json").read_text())
                # The published interface cannot turn a sample call into a
                # training run or a ground-truth evaluation workflow.
                forbidden = {"train", "training", "finetune", "evaluate", "evaluation",
                             "test", "mode", "ground_truth", "epochs", "optimizer", "command",
                             "device", "batch_size", "output_dir", "preview_limit", "response_format", "max_memory_mb"}
                if name in BASIC_TOOLS:
                    # Closed crop/conversion enums do not dispatch training.
                    forbidden.remove("mode")
                assert not forbidden.intersection(tool.input_schema["properties"])
                assert tool.input_schema["additionalProperties"] is False
                base = {} if name == "p2net_list_models" else {"inputs": [{"path": "data/missing.png"}]}
                for control in ({"mode": "train"}, {"mode": "evaluate"},
                                {"ground_truth": "data/truth.json"}, {"epochs": 1}):
                    response = await client.call_tool(name, {**base, **control})
                    assert response.is_error
                    assert response.structured_content["error"]["code"] == "INVALID_INPUT"
                    validate(response.structured_content, tool.output_schema)
            response = await client.call_tool("p2net_list_models", {})
            assert not response.is_error
            model = response.structured_content["result"]["model"]
            assert model["model_id"] == "p2net-ship-set-b-base-v1"
            assert len(model["classes"]) == 42
            for source in ("fgsc", "fair1m", "training_source", "ppnet_"):
                assert source not in json.dumps(response.model_dump()).lower()
            read_only = {n for n, t in listing.items() if not t.input_schema.get("properties")}
            for name in set(listing) - read_only:
                payload = {"inputs":[{"path":"data/missing.png"}]}
                if name in BASIC_TOOLS:
                    payload.update({
                        "rasterio_clip_raster_aoi": {"window": {"width": 1, "height": 1}},
                        "rasterio_resample_raster_grid": {"output_size": {"width": 1, "height": 1}},
                        "rasterio_convert_raster_vector": {"mode": "polygonize"},
                        "scipy_process_threshold_mask": {"threshold": 0.0},
                    }.get(name, {}))
                    if name.startswith(("affine_", "shapely_")):
                        payload.pop("inputs", None)
                        payload["source"] = {"kind": "layer", "path": "data/missing.png"}
                    if name == "affine_transform_coordinates":
                        payload["target_frame"] = {"reference_path": "data/missing.png"}
                    if name == "shapely_analyze_spatial_relations":
                        payload.update(operation="buffer", distance=1.0)
                if name == "damagetriage_classify_buildings":
                    payload["footprints"] = {"path": "data/missing_footprints.geojson"}
                if name == "satmae_classify_scene":
                    payload["model_id"] = "satmae-fmow-rgb-v1"
                response = await client.call_tool(name, payload)
                assert response.is_error and response.structured_content["error"]["code"] == "ASSET_NOT_FOUND", name
                assert "data/missing.png" in response.content[0].text
                assert str(tmp_path) not in response.content[0].text
                validate(response.structured_content, listing[name].output_schema)
            # Compare published contracts directly with each method backend.
            for relative, module, tool_name in (
                ("tools/BasicOperations", "rs_basic_operations.server", "rasterio_read_raster_window"),
                ("tools/RemoteSensingAlgorithms/P2Net", "p2net_tool.server", "p2net_classify_ships"),
                ("tools/RemoteSensingAlgorithms/DRNet", "drnet_tool.server", "drnet_detect_oriented_objects"),
                ("tools/RemoteSensingAlgorithms/PolyWorld", "polyworld_tool.server", "polyworld_extract_building_polygons"),
                ("tools/RemoteSensingAlgorithms/RoofMapNet", "roofmapnet_tool.server", "roofmapnet_extract_roof_structure"),
                ("tools/RemoteSensingAlgorithms/ASD", "asd_tool.server", "asd_detect_anomalies"),
                ("tools/RemoteSensingAlgorithms/SAMRoad", "samroad_tool.server", "samroad_extract_road_network"),
                ("tools/RemoteSensingAlgorithms/PrithviEO", "prithvi_tool.server", "prithvi_segment_anomalies"),
                ("tools/RemoteSensingAlgorithms/RoofMaterial", "roofmaterial_tool.server", "roofmaterial_classify_materials"),
                ("tools/RemoteSensingAlgorithms/DamageTriage", "damagetriage_tool.server", "damagetriage_classify_buildings"),
                ("tools/RemoteSensingAlgorithms/MSTAR-SCA-CoNet", "mstar_tool.server", "mstar_sca_conet_classify_targets"),
                ("tools/RemoteSensingAlgorithms/HiFRD-SegFormer", "hifrd_tool.server", "hifrd_segformer_segment_roof_materials"),
                ("tools/RemoteSensingAlgorithms/TornadoNet", "tornadonet_tool.server", "tornadonet_detect_building_damage"),
                ("tools/RemoteSensingAlgorithms/SGGToolkit", "sgg_tool.server", "sgg_predict_scene_graph")):
                directory = root / relative
                child = StdioServerParameters(command=str(directory / ".venv/bin/python"), args=["-B","-m",module], cwd=str(directory), env=env)
                async with Client(child, read_timeout_seconds=60) as backend:
                    for tool in (await backend.list_tools()).tools:
                        assert tool.model_dump() == listing[tool.name].model_dump()
        async with Client(params, mode="legacy", read_timeout_seconds=120) as client:
            assert {tool.name for tool in (await client.list_tools()).tools} == PRODUCTION_TOOLS
    asyncio.run(check())


def test_inference_only_cli_and_python_surface(tmp_path):
    root = project_root()
    env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
    inspect = """import importlib,importlib.util,json,sys
package=sys.argv[1]
api=importlib.import_module(package+'.api')
operations=getattr(api,'OPERATIONS',None) or [api.OPERATION]
assert importlib.util.find_spec(package+'.evaluation') is None
assert not any(hasattr(api,name) for name in ('train','fit','finetune','evaluate','test'))
print(json.dumps([op.name for op in operations]))
"""
    for directory, package, expected in (
        ("tools/BasicOperations", "rs_basic_operations", BASIC_TOOLS),
        ("tools/RemoteSensingAlgorithms/P2Net", "p2net_tool", {"p2net_classify_ships", "p2net_list_models"}),
        ("tools/RemoteSensingAlgorithms/DRNet", "drnet_tool", {"drnet_detect_oriented_objects"}),
        ("tools/RemoteSensingAlgorithms/PolyWorld", "polyworld_tool", {"polyworld_extract_building_polygons"}),
        ("tools/RemoteSensingAlgorithms/RoofMapNet", "roofmapnet_tool", {"roofmapnet_extract_roof_structure"}),
        ("tools/RemoteSensingAlgorithms/ASD", "asd_tool", {"asd_detect_anomalies"}),
        ("tools/RemoteSensingAlgorithms/SAMRoad", "samroad_tool", {"samroad_extract_road_network"}),
        ("tools/RemoteSensingAlgorithms/PrithviEO", "prithvi_tool", {"prithvi_segment_anomalies"}),
        ("tools/RemoteSensingAlgorithms/RoofMaterial", "roofmaterial_tool", {"roofmaterial_classify_materials"}),
        ("tools/RemoteSensingAlgorithms/DamageTriage", "damagetriage_tool", {"damagetriage_classify_buildings"}),
        ("tools/RemoteSensingAlgorithms/MSTAR-SCA-CoNet", "mstar_tool", {"mstar_sca_conet_classify_targets"}),
        ("tools/RemoteSensingAlgorithms/HiFRD-SegFormer", "hifrd_tool", {"hifrd_segformer_segment_roof_materials"}),
        ("tools/RemoteSensingAlgorithms/TornadoNet", "tornadonet_tool", {"tornadonet_detect_building_damage"}),
        ("tools/RemoteSensingAlgorithms/SGGToolkit", "sgg_tool", {"sgg_predict_scene_graph", "sgg_list_models"}),
    ):
        python = root / directory / ".venv/bin/python"
        result = subprocess.run([str(python), "-B", "-c", inspect, package], cwd=tmp_path, env=env,
                                capture_output=True, text=True, check=True, timeout=60)
        assert set(json.loads(result.stdout)) == expected
        for operation in ("train", "evaluate"):
            rejected = subprocess.run([str(python), "-B", "-m", package, operation],
                cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
            assert rejected.returncode == 2
            assert "invalid choice" in rejected.stderr


def test_geometry_discovery_contracts_errors_and_recovery(tmp_path):
    """Published geometry contracts remain usable after invalid requests."""
    async def check():
        root = project_root()
        env = deployment_environment(tmp_path)
        params = StdioServerParameters(command="bash", args=[str(root / "mcp_server/run.sh")],
            cwd=str(tmp_path), env=env)
        async with Client(params, read_timeout_seconds=120) as client:
            listing = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(listing) == PRODUCTION_TOOLS
            for name in ("polyworld_extract_building_polygons", "roofmapnet_extract_roof_structure"):
                tool = listing[name]
                for suffix, schema in (("input", tool.input_schema), ("output", tool.output_schema)):
                    assert schema == json.loads((root / f"tools/contracts/schemas/{name}.{suffix}.schema.json").read_text())
                properties = tool.input_schema["properties"]
                assert not {"preview_limit", "batch_size", "device", "model_id"} & properties.keys()
                assert tool.input_schema["additionalProperties"] is False
                if name.startswith("polyworld"):
                    assert "batch_size" not in properties
                    directory, module = root / "tools/RemoteSensingAlgorithms/PolyWorld", "polyworld_tool.server"
                else:
                    directory, module = root / "tools/RemoteSensingAlgorithms/RoofMapNet", "roofmapnet_tool.server"
                public_text = json.dumps(tool.model_dump()).lower()
                for private in ("crowdai", "spacenet", "urban3d", "method-datasets", "/file/", "t04", "t12"):
                    assert private not in public_text
                invalid = [
                    ({"images": ["data/missing.png"]}, "INVALID_INPUT"),
                    ({"inputs": [{"path": "data/missing.png"}], "dataset": "source"}, "INVALID_INPUT"),
                    ({"inputs": [{"path": "data/../outside.png"}]}, "INVALID_INPUT"),
                    ({"inputs": [{"path": "/absolute.png"}]}, "INVALID_INPUT"),
                    ({"inputs": [{"path": "data/missing.png"}], "device": "cuda"}, "INVALID_INPUT"),
                    ({"inputs": [{"path": "data/missing.png"}], "preview_limit": -1}, "INVALID_INPUT"),
                    ({"inputs": [{"path": "data/missing.png"}], "preview_limit": 101}, "INVALID_INPUT"),
                ]
                if name.startswith("polyworld"):
                    invalid.append(({"inputs": [{"path": "data/missing.png"}], "batch_size": 1}, "INVALID_INPUT"))
                else:
                    for batch in (0, -1, True):
                        invalid.append(({"inputs": [{"path": "data/missing.png"}], "batch_size": batch}, "INVALID_INPUT"))
                for payload, code in invalid:
                    response = await client.call_tool(name, payload)
                    assert response.is_error
                    assert response.structured_content["error"]["code"] == code
                    validate(response.structured_content, tool.output_schema)
                # Schema-valid requests after repeated failures reach input resolution;
                # validation failure must not poison a persistent method process.
                for _ in range(2):
                    response = await client.call_tool(name, {"inputs": [{"path": "data/missing.png"}]})
                    assert response.is_error
                    assert response.structured_content["error"]["code"] == "ASSET_NOT_FOUND"
                    assert str(tmp_path) not in json.dumps(response.structured_content)
                    validate(response.structured_content, tool.output_schema)
                child = StdioServerParameters(command=str(directory / ".venv/bin/python"),
                    args=["-B", "-m", module], cwd=str(directory), env=env)
                async with Client(child, read_timeout_seconds=60) as backend:
                    backends = (await backend.list_tools()).tools
                    assert len(backends) == 1
                    assert backends[0].model_dump() == tool.model_dump()
    asyncio.run(check())


def test_registry_references_independent_catalogs():
    root = project_root()
    tasks = {t["task_id"] for t in json.loads((root / "resources" / "TaskSet.json").read_text())["tasks"]}
    elements = {e["element_id"] for e in json.loads((root / "resources" / "GlobalElementList.json").read_text())["elements"]}
    registry = json.loads((root / "tools/registry.json").read_text())
    assert registry["servers"]["unified"]["name"] == "everything-remote-sensing"
    for entry in registry["tools"]:
        assert entry["tool_id"].startswith(entry["method_id"] + "_")
        assert set(entry.get("task_ids", [])) <= tasks
        assert set(entry.get("element_ids", [])) <= elements
        assert set(entry.get("label_to_element", {}).values()) <= elements


def test_asd_inference_contract_rejects_controls_and_recovers(tmp_path):
    """The anomaly backend exposes one fixed model and no fitting/evaluation controls."""
    async def check():
        root = project_root()
        environment = deployment_environment(tmp_path)
        params = StdioServerParameters(command="bash",
            args=[str(root / "mcp_server/run.sh")],
            cwd=str(tmp_path), env=environment)
        name = "asd_detect_anomalies"
        async with Client(params, read_timeout_seconds=120) as client:
            tool = next(tool for tool in (await client.list_tools()).tools if tool.name == name)
            inputs, outputs = tool.input_schema["properties"], tool.output_schema["properties"]
            assert set(inputs) == {"inputs"}
            assert outputs["tool_id"]["const"] == name
            assert outputs["tool_version"]["const"] == "4.0.0"
            assert outputs["schema_version"]["const"] == "4.0"
            assert tool.input_schema["additionalProperties"] is False
            forbidden = {"dataset", "train", "fit", "evaluate", "ground_truth", "background", "checkpoint_dir", "model_id"}
            assert not forbidden.intersection(inputs)
            public = json.dumps(tool.model_dump()).lower()
            for private in ("fas-datasets", "fas-checkpoints", "checkpoint-model", "t07", "methods/asd", "/file/"):
                assert private not in public
            base = {"inputs": [{"path": "data/missing.bin"}]}
            invalid = [{**base, key: "forbidden"} for key in forbidden]
            invalid += [
                {**base, "inputs": []},
                {**base, "inputs": [{"path": "/absolute.bin"}]},
                {**base, "inputs": [{"path": "data/../outside.bin"}]},
                {**base, "model_id": "asd-spectral-anomaly-v1"},
                {**base, "device": "cuda"},
                {**base, "preview_limit": -1},
                {**base, "preview_limit": 101},
            ]
            for payload in invalid:
                response = await client.call_tool(name, payload)
                assert response.is_error
                assert response.structured_content["error"]["code"] == "INVALID_INPUT"
                assert response.structured_content["tool_version"] == "4.0.0"
                validate(response.structured_content, tool.output_schema)
            for _ in range(2):
                response = await client.call_tool(name, base)
                assert response.is_error
                assert response.structured_content["error"]["code"] == "ASSET_NOT_FOUND"
                assert str(tmp_path) not in json.dumps(response.model_dump())
                validate(response.structured_content, tool.output_schema)
        assert not (tmp_path / "results").exists(), "Rejected requests must not create inference runs"
    asyncio.run(check())
