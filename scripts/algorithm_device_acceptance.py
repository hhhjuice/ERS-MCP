"""Maintenance-only, real-weight acceptance through the complete unified MCP.

Local storage roots are explicit arguments. No dataset or routing information is
added to the public tool contracts. See the accompanying dated acceptance report.
"""
import argparse
import asyncio
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile


REPO = Path(__file__).resolve().parents[1]


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def copy_verified(source, target, size, checksum):
    """Never publish an unverified copy, even over an existing deployment."""
    source, target = Path(source), Path(target)
    if target.is_file() and target.stat().st_size == size and digest(target) == checksum:
        return "matched"
    if not source.is_file() or source.stat().st_size != size or digest(source) != checksum:
        raise ValueError(f"Source size/SHA-256 mismatch: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".part", dir=target.parent)
    os.close(descriptor)
    try:
        shutil.copyfile(source, temporary)
        if Path(temporary).stat().st_size != size or digest(temporary) != checksum:
            raise ValueError(f"Copied size/SHA-256 mismatch: {target}")
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return "copied"


def prepare_tensorflow_links(environment):
    """Official TensorFlow pip GPU library discovery, confined to one venv.

https://www.tensorflow.org/install/pip#6_gpu_only_virtual_environment_configuration
No numerical code or shared system installation is changed.
"""
    environment = Path(environment).resolve()
    venv = environment / ".venv"
    records = []
    for tensorflow in venv.glob("lib/python*/site-packages/tensorflow"):
        site = tensorflow.parent
        candidates = [(p, tensorflow / p.name) for p in sorted((site / "nvidia").glob("*/lib/*.so*"))]
        candidates += [(p, venv / "bin/ptxas") for p in (site / "nvidia").glob("cuda_nvcc/bin/ptxas")]
        for source, target in candidates:
            if not source.resolve().is_relative_to(venv.resolve()):
                raise ValueError("NVIDIA library escapes the method environment")
            if target.exists() or target.is_symlink():
                if not target.is_symlink() or target.resolve() != source.resolve():
                    raise ValueError("Refusing to replace an existing TensorFlow library")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(os.path.relpath(source, target.parent))
            records.append({"path": str(target.relative_to(environment)), "target": os.readlink(target),
                            "sha256": digest(source), "size_bytes": source.stat().st_size})
    return records


def finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite numeric output")
    if isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, list):
        for child in value:
            finite(child)


def _artifact_path(reference, output_root):
    if not isinstance(reference, str) or not reference.startswith("outputs/"):
        raise ValueError("Unexpected artifact root")
    relative = Path(reference.removeprefix("outputs/"))
    if relative.is_absolute() or ".." in relative.parts or "\\" in reference:
        raise ValueError("Artifact escapes output root")
    path = (Path(output_root) / relative).resolve()
    if not path.is_relative_to(Path(output_root).resolve()):
        raise ValueError("Artifact escapes output root")
    return path


def _read_json(path):
    body = json.loads(path.read_text(encoding="utf-8"))
    finite(body)
    return body


def _read_csv(path):
    """Read every row; nullable skipped predictions stay nullable."""
    import re
    numeric = re.compile(r"(^|_)(confidence|score|probability|p_damaged|p[0-9]+|damage_level|area|length|distance|count|index|pixels|fraction|value|x|y|x1|y1|x2|y2|width|height|xmin|ymin|xmax|ymax)(_|$)")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader)
            if not header or len(set(header)) != len(header) or any(not cell for cell in header):
                raise ValueError("Invalid CSV header")
            count = 0
            for row in reader:
                if len(row) != len(header):
                    raise ValueError("Malformed CSV row width")
                for name, value in zip(header, row):
                    if value == "":
                        continue
                    try:
                        parsed = float(value)
                    except ValueError:
                        if numeric.search(name) and not name.endswith(("_type", "_name", "_id", "_unit")):
                            raise ValueError(f"Invalid numeric CSV field: {name}")
                    else:
                        if not math.isfinite(parsed):
                            raise ValueError("Nonfinite numeric CSV output")
                count += 1
        except (StopIteration, csv.Error) as error:
            raise ValueError("Unreadable CSV artifact") from error
    return {"rows": count, "columns": header}


def _validate_gpkg_geometry(blob):
    """Decode GeoPackage geometry + ISO WKB without a GeoPandas dependency."""
    import struct
    if not isinstance(blob, bytes) or len(blob) < 13 or blob[:3] != b"GP\x00":
        raise ValueError("Invalid GeoPackage geometry")
    flags = blob[3]
    envelope = (flags >> 1) & 7
    if envelope > 4 or flags & 0xE0:
        raise ValueError("Unsupported GeoPackage geometry flags")
    envelope_count = (0, 4, 6, 6, 8)[envelope]
    offset = 8 + envelope_count * 8
    if len(blob) < offset + 5:
        raise ValueError("Truncated GeoPackage geometry")
    if envelope_count:
        values = struct.unpack_from(("<" if flags & 1 else ">") + "d" * envelope_count, blob, 8)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("Nonfinite GeoPackage envelope")

    def unpack(fmt):
        nonlocal offset
        size = struct.calcsize(fmt)
        if offset + size > len(blob):
            raise ValueError("Truncated GeoPackage WKB")
        values = struct.unpack_from(fmt, blob, offset)
        offset += size
        return values

    def geometry(depth=0):
        nonlocal offset
        if depth > 100:
            raise ValueError("Excessive GeoPackage geometry nesting")
        order, = unpack("B")
        if order not in (0, 1):
            raise ValueError("Invalid GeoPackage WKB byte order")
        endian = "<" if order else ">"
        code, = unpack(endian + "I")
        # GeoPackage stores standard/ISO WKB; EWKB flags are not part of it.
        dimensions, kind = divmod(code, 1000)
        if dimensions > 3 or kind not in range(1, 8):
            raise ValueError("Unsupported GeoPackage WKB type")
        axes = (2, 3, 3, 4)[dimensions]
        def coordinates(count):
            if count > len(blob) // (8 * axes):
                raise ValueError("Invalid GeoPackage coordinate count")
            for _ in range(count):
                values = unpack(endian + "d" * axes)
                if any(not math.isfinite(value) for value in values):
                    # WKB empty points have all-NaN ordinates and must be
                    # explicitly declared empty by the GeoPackage header.
                    if not (flags & 0x10 and kind == 1 and all(math.isnan(v) for v in values)):
                        raise ValueError("Nonfinite GeoPackage coordinates")
        if kind == 1:
            coordinates(1)
        else:
            count, = unpack(endian + "I")
            if count > len(blob):
                raise ValueError("Invalid GeoPackage part count")
            if kind == 2:
                coordinates(count)
            elif kind == 3:
                for _ in range(count):
                    points, = unpack(endian + "I")
                    coordinates(points)
            else:
                for _ in range(count):
                    geometry(depth + 1)
    geometry()
    if offset != len(blob):
        raise ValueError("Trailing GeoPackage WKB bytes")


def validate_artifacts(response, output_root):
    """Verify registered bytes and decode each supported artifact format."""
    artifacts = response.get("artifacts", [])
    if not artifacts:
        raise ValueError("No algorithm artifacts")
    details = []
    seen = set()
    for artifact in artifacts:
        reference = artifact["path"]
        if reference in seen:
            raise ValueError("Duplicate artifact registration")
        seen.add(reference)
        path = _artifact_path(reference, output_root)
        if not path.is_file() or path.stat().st_size != artifact["size_bytes"] or digest(path) != artifact["sha256"]:
            raise ValueError("Artifact size/SHA-256 mismatch")
        if path.stat().st_size == 0:
            raise ValueError("Empty artifact file")
        detail = {"path": reference, "size_bytes": artifact["size_bytes"], "sha256": artifact["sha256"]}
        suffix = path.suffix.lower()
        if suffix in {".json", ".geojson"}:
            body = _read_json(path)
            if suffix == ".geojson" and (not isinstance(body, dict) or body.get("type") not in {
                    "FeatureCollection", "Feature", "Point", "Polygon", "MultiPolygon", "LineString", "MultiLineString", "MultiPoint", "GeometryCollection"}):
                raise ValueError("Invalid GeoJSON artifact")
        elif suffix == ".csv":
            detail.update(_read_csv(path))
        elif suffix in {".tif", ".tiff"}:
            import numpy as np
            import rasterio
            valid = 0
            with rasterio.open(path) as dataset:
                if min(dataset.width, dataset.height, dataset.count) <= 0:
                    raise ValueError("Empty raster artifact")
                for _, window in dataset.block_windows(1):
                    values = dataset.read(window=window, masked=True).compressed()
                    if not np.isfinite(values).all():
                        raise ValueError("Nonfinite raster artifact")
                    valid += int(values.size)
            if valid == 0:
                raise ValueError("Raster artifact has no valid pixels")
            detail["valid_values"] = valid
        elif suffix in {".npz", ".npy"}:
            import numpy as np
            loaded = np.load(path, allow_pickle=False)
            try:
                arrays = list(loaded.values()) if suffix == ".npz" else [loaded]
                if not arrays:
                    raise ValueError("Empty array artifact")
                for array in arrays:
                    if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
                        raise ValueError("Nonfinite array artifact")
            finally:
                if suffix == ".npz":
                    loaded.close()
        elif suffix in {".png", ".jpg", ".jpeg"}:
            from PIL import Image
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
        elif suffix == ".gpkg":
            import sqlite3
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as database:
                if database.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                    raise ValueError("Corrupt GeoPackage artifact")
                contents = database.execute("SELECT table_name, data_type FROM gpkg_contents").fetchall()
                if not contents:
                    raise ValueError("Missing GeoPackage contents")
                for table, kind in contents:
                    quoted = '"' + table.replace('"', '""') + '"'
                    columns = [row[1] for row in database.execute(f"PRAGMA table_info({quoted})")]
                    geometry_column = None
                    if kind == "features":
                        metadata = database.execute("SELECT column_name FROM gpkg_geometry_columns WHERE table_name=?", (table,)).fetchone()
                        if not metadata or metadata[0] not in columns:
                            raise ValueError("Missing GeoPackage geometry metadata")
                        geometry_column = columns.index(metadata[0])
                    for row in database.execute(f"SELECT * FROM {quoted}"):
                        for value in row:
                            finite(value)
                        if geometry_column is not None:
                            blob = row[geometry_column]
                            if blob is not None:
                                _validate_gpkg_geometry(blob)
        else:
            raise ValueError(f"Unsupported artifact format: {suffix}")
        details.append(detail)
    return details


def validate_success(response, requested_device, audits, output_root):
    """Historical API: require audited model inference and verified artifacts."""
    finite(response)
    if response.get("status") != "success":
        raise ValueError("Inner algorithm did not succeed")
    matching = [a for a in audits if a.get("run_id") == response.get("run_id")]
    def device_matches(a):
        actual = a.get("runtime", {}).get("device_actual")
        return (actual == "cpu" or (isinstance(actual, str) and actual.startswith("cuda"))) if requested_device == "auto" else actual == requested_device
    if not matching or not any(device_matches(a) for a in matching):
        raise ValueError("Missing matching actual-device audit")
    for audit in matching:
        runtime = audit.get("runtime", {})
        loads = runtime.get("model_loads")
        model = audit.get("model", {})
        legacy_p2net = (response.get("tool_id") == "p2net_classify_ships" and loads is None and
            model.get("available") is True and isinstance(model.get("checkpoint_sha256"), str) and
            len(model["checkpoint_sha256"]) == 64 and model.get("checkpoint_asset", "").startswith("repo/RS-Weights/P2Net/"))
        if not (isinstance(loads, int) and not isinstance(loads, bool) and loads > 0) and not legacy_p2net:
            raise ValueError("Model weights were not loaded; skipped observations are not inference")
    return [a["path"] for a in validate_artifacts(response, output_root)]


def validate_complete_result(response, output_root, *, expected_tool=None, expected_inputs=None):
    """Validate complete committed results; return serializable evidence details.

    Public response previews may be truncated. The registered predictions file
    must contain the complete result, with a matching committed summary/status.
    Model/device evidence is independently checked by validate_success.
    """
    finite(response)
    if response.get("status") != "success" or response.get("error") is not None:
        raise ValueError("Inner algorithm did not succeed")
    details = validate_artifacts(response, output_root)
    predictions = [a for a in response["artifacts"] if a.get("role") == "predictions"]
    if len(predictions) != 1:
        raise ValueError("Expected exactly one complete predictions artifact")
    prediction_path = _artifact_path(predictions[0]["path"], output_root)
    full = _read_json(prediction_path)
    for field in ("run_id", "tool_id", "schema_version", "type", "status", "inputs", "error"):
        if field in response or field in full:
            if full.get(field) != response.get(field):
                raise ValueError(f"Complete prediction {field} mismatch")
    if not full.get("run_id") or not full.get("tool_id") or not isinstance(full.get("result"), dict):
        raise ValueError("Incomplete prediction envelope")
    if expected_tool is not None and full["tool_id"] != expected_tool:
        raise ValueError("Unexpected prediction tool_id")
    def normalized(inputs):
        return [{"path": row, "object_id": None} if isinstance(row, str) else
                {"path": row["path"], "object_id": row.get("object_id")} for row in inputs]
    if expected_inputs is not None and normalized(full.get("inputs", [])) != normalized(expected_inputs):
        raise ValueError("Unexpected prediction inputs")
    status_path, summary_path = prediction_path.parent / "status.json", prediction_path.parent / "summary.json"
    status, summary = _read_json(status_path), _read_json(summary_path)
    if status.get("status") != "success" or status.get("run_id") != full["run_id"]:
        raise ValueError("Run artifact status did not complete")
    if summary != response:
        raise ValueError("Committed summary differs from response")
    result = full["result"]
    fields = [name for name in ("predictions", "detections", "instances", "lines", "maps", "masks",
        "segmentations", "networks", "buildings", "bands", "reports", "measurements", "relations", "features", "label_mappings", "triples") if isinstance(result.get(name), list)]
    count = result.get("total_count")
    if count is not None:
        if type(count) is not int or count < 0 or type(result.get("returned_count")) is not int or result.get("returned_count") != count or result.get("preview_truncated") is not False:
            raise ValueError("Complete prediction is truncated or has invalid counts")
        if len(fields) != 1 or len(result[fields[0]]) != count:
            raise ValueError("Complete prediction list/count mismatch")
    for artifact, detail in zip(response["artifacts"], details):
        if artifact.get("role") == "predictions_csv" and count is not None and detail.get("rows") != count:
            raise ValueError("Predictions CSV row count differs from complete result")
    public = response.get("result", {})
    for key in set(result) | set(public):
        if key in {"returned_count", "preview_truncated"}:
            continue
        if key in fields and public.get("preview_truncated") is True:
            if public.get(key) != result[key][:public.get("returned_count", 0)]:
                raise ValueError("Response preview differs from full prediction")
        elif public.get(key) != result.get(key):
            raise ValueError("Response result differs from full prediction")
    if count is not None:
        returned = public.get("returned_count")
        if type(returned) is not int or not 0 <= returned <= count or public.get("preview_truncated") != (returned < count):
            raise ValueError("Invalid response preview counts")
        if fields and len(public.get(fields[0], [])) != returned:
            raise ValueError("Response preview list/count mismatch")
    # Every declared derived output must have a checked artifact registration.
    registered = {a["path"] for a in response["artifacts"]}
    def linked(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key not in {"source", "source_frame", "frame", "reference_path", "image", "images", "footprints"}:
                    linked(child)
        elif isinstance(value, list):
            for child in value:
                linked(child)
        elif isinstance(value, str) and value.startswith("outputs/"):
            # Inputs may themselves be outputs of earlier successful operations.
            if value not in registered and value not in {i["path"] for i in full.get("inputs", [])}:
                raise ValueError(f"Unregistered linked artifact: {value}")
    linked(result)
    for artifact in full.get("artifacts", []):
        if artifact not in response["artifacts"]:
            raise ValueError("Full prediction artifact registration mismatch")
    kind = result.get("kind", "")
    if (kind == "classification" or (kind.endswith("_classifications") and "buildings" not in result) or
            (fields and fields[0] in {"maps", "masks", "segmentations", "networks"})):
        rows = result[fields[0]] if fields else []
        inputs = full.get("inputs", [])
        # Bind every explicit row identity to its actual observation. Matching
        # an ID never excuses a contradictory path (or the reverse). Inputs
        # without an observation ID may retain method-generated object IDs.
        temporal = (full["tool_id"] == "satmae_classify_scene" and any(
            warning.startswith("Temporal samples group inputs") for warning in full.get("warnings", [])))
        covered = set()
        for row in rows:
            references = []
            if row.get("path") is not None:
                references.append({"path": row["path"], "input_index": row.get("input_index")})
            images = row.get("images")
            if images is not None:
                if not isinstance(images, list) or not images:
                    raise ValueError("Prediction input identity has invalid temporal images")
                for image in images:
                    references.append({"path": image} if isinstance(image, str) else image)
            if not references:
                raise ValueError("Prediction input coverage lacks observation paths")
            row_covered = set()
            for reference in references:
                if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
                    raise ValueError("Prediction input identity lacks a valid path")
                index = reference.get("input_index")
                if index is not None and (type(index) is not int or not 0 <= index < len(inputs)):
                    raise ValueError("Prediction input identity has invalid input_index")
                candidates = [position for position, item in enumerate(inputs)
                              if item["path"] == reference["path"] and (index is None or position == index)]
                identities = [identifier for identifier in (row.get("object_id"), reference.get("object_id"))
                              if identifier is not None]
                candidates = [position for position in candidates if all(
                    inputs[position].get("object_id") is None or inputs[position]["object_id"] == identifier
                    for identifier in identities)]
                if not candidates:
                    raise ValueError("Prediction input identity contradicts the observations")
                row_covered.update(candidates)
            if temporal and images is None and row.get("object_id") is not None:
                group = [position for position, item in enumerate(inputs)
                         if item.get("object_id") == row["object_id"]]
                if group:
                    if row.get("path") != inputs[group[0]]["path"]:
                        raise ValueError("Prediction input identity is not the temporal primary observation")
                    row_covered.update(group)
            covered.update(row_covered)
        if not inputs or covered != set(range(len(inputs))):
            raise ValueError("Prediction input coverage incomplete")
    if "buildings" in result:
        buildings = result["buildings"]
        scored = sum(b.get("status") == "scored" for b in buildings)
        skipped = sum(b.get("status") == "skipped" for b in buildings)
        if scored < 1:
            raise ValueError("DamageTriage requires at least one scored footprint")
        if (scored != result.get("scored_count") or skipped != result.get("skipped_count") or
                scored + skipped != count or result.get("footprints", {}).get("total_features") != count):
            raise ValueError("DamageTriage footprint counts disagree")
        if any(not b.get("skip_reason") for b in buildings if b.get("status") == "skipped"):
            raise ValueError("Skipped footprints require a reason")
    return {"run_id": full["run_id"], "tool_id": full["tool_id"], "inputs": full.get("inputs", []),
            "prediction_path": predictions[0]["path"], "total_count": count,
            "artifacts_checked": [a["path"] for a in details], "artifact_details": details,
            "status_path": "outputs/" + status_path.relative_to(Path(output_root).resolve()).as_posix(),
            "summary_path": "outputs/" + summary_path.relative_to(Path(output_root).resolve()).as_posix()}


def native_source_directory(source_repo, relative, component):
    """Find the source project holding this asset, including files left behind by Git."""
    current = source_repo / relative
    previous = source_repo / "tools/SpecialAnalysis" / relative.name
    for directory in (current, previous):
        if any(path.is_file() for path in directory.glob(str(component))):
            return directory
    return current


def deploy(source, run, repo=REPO):
    records = []
    for manifest in sorted((repo / "RS-Weights").glob("*/manifest.json")):
        method = manifest.parent.name
        body = json.loads(manifest.read_text())
        components = body.get("components") or [{"file": body["file"], "size_bytes": body["bytes"],
                                                "sha256": body["sha256"], "role": "detector"}]
        for item in components:
            relative = Path(method) / item["file"]
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid deployment component path")
            row = {"method": method, **item}
            try:
                selected_source = source / relative
                if method == "SGGToolkit" and item["role"].startswith("pruning-autoencoder-") and not selected_source.is_file():
                    # These two original 55KB upstream files were formerly
                    # shipped beside vendored Python, outside the old manifest.
                    directory = Path("tools/RemoteSensingAlgorithms") / method
                    component = Path("maskrcnn_benchmark/modeling/roi_heads/relation_head") / item["file"]
                    selected_source = native_source_directory(source.parent, directory, component) / component
                row["source"] = str(selected_source)
                row["status"] = copy_verified(selected_source, repo / "RS-Weights" / relative,
                                              item["size_bytes"], item["sha256"])
            except (OSError, ValueError) as error:
                row.update(status="error", error=str(error))
            records.append(row)
            write_json(run / "weights.json", records)
            print(method, item["file"], row["status"], flush=True)
    if not any(row["method"] == "SGGToolkit" and row["status"] == "error" for row in records):
        archive_path = repo / "RS-Weights/SGGToolkit/glove.6B.200d.zip"
        vectors = []
        for dimension in (200, 300):
            target = repo / f"RS-Weights/SGGToolkit/glove/glove.6B.{dimension}d.pt"
            target.parent.mkdir(exist_ok=True)
            temporary = target.with_suffix(".pt.part")
            try:
                with zipfile.ZipFile(archive_path) as archive:
                    member = archive.getinfo(f"glove/glove.6B.{dimension}d.pt")
                    with archive.open(member) as inp, temporary.open("wb") as output:
                        shutil.copyfileobj(inp, output)
                    if temporary.stat().st_size != member.file_size:
                        raise ValueError("GloVe member size mismatch")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            vectors.append({"file": target.name, "member": member.filename, "crc32": member.CRC,
                            "size_bytes": target.stat().st_size, "sha256": digest(target)})
        write_json(run / "glove-preparation.json", {"archive_sha256": digest(archive_path), "components": vectors})
    return records


def full_gateway_args(repo, timeout):
    """Use the bundled unrestricted configuration for isolated acceptance."""
    return ["-B", "-u", "-m", "rs_benchmark_mcp", "--timeout", str(timeout),
            "--config", str(repo / "mcp_server/roots.example.toml")]


async def unit(config, device, directory, run, repo):
    from jsonschema import validate
    from mcp import Client, StdioServerParameters

    requested = "cpu" if device == "cpu" else "cuda:0"
    timeout = 1800 if device == "cpu" else 900
    output_root = directory / "outputs"
    output_root.mkdir(parents=True)
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("RS_FORWARD_", "RS_BENCHMARK_", "RS_TOOL_", "RS_MCP_")):
            env.pop(key)
    env.update(RS_BENCHMARK_ROOT=str(repo), RS_BENCHMARK_DATA_ROOT=str(run / "data"),
               RS_BENCHMARK_OUTPUT_ROOT=str(output_root), RS_TOOL_DEVICE=requested,
               RS_TOOL_AUDIT_ROOT=str(directory / "tool-audit"), RS_MCP_AUDIT_ROOT=str(directory / "mcp-audit"),
               CUDA_VISIBLE_DEVICES="" if device == "cpu" else "3", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="")
    write_json(directory / "request.json", {"tool_id": config["tool_id"], "arguments": config["arguments"],
               "device": requested, "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
               "gateway_timeout": timeout, "client_timeout": timeout + 60})
    params = StdioServerParameters(command=str(repo / "mcp_server/.venv/bin/python"),
        args=full_gateway_args(repo, timeout), cwd=str(repo), env=env)
    started = time.monotonic()
    phase = "startup"
    row = {"key": config["key"], "tool_id": config["tool_id"], "model_id": config.get("model_id"),
           "device": device, "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        manifest = json.loads((run / "inputs.json").read_text())
        write_json(directory / "input-manifest.json", manifest)
        relevant = [a for a in manifest["assets"] if a["key"] == config["key"] or
                    (config["key"] == "asd" and a["key"] == "asd-header")]
        if not relevant:
            raise ValueError("Missing frozen input hashes")
        for asset in relevant:
            path = run / asset["path"]
            if path.stat().st_size != asset["size_bytes"] or digest(path) != asset["sha256"]:
                raise ValueError("Prepared input hash drift")
        if config["key"] == "sgg":
            prepared = json.loads((run / "glove-preparation.json").read_text())
            vectors = prepared.get("components") or [{"file": "glove.6B.300d.pt", "sha256": prepared["sha256"]}]
            for vector in vectors:
                vector_path = repo / "RS-Weights/SGGToolkit/glove" / vector["file"]
                if digest(vector_path) != vector["sha256"]:
                    raise ValueError("Prepared GloVe vector hash drift")
        async with Client(params, read_timeout_seconds=timeout + 60) as client:
            listing = {tool.name: tool for tool in (await client.list_tools()).tools}
            expected = {t["tool_id"] for t in json.loads((repo / "tools/registry.json").read_text())["tools"]}
            if set(listing) != expected or len(listing) != 37:
                raise ValueError("Full 37-tool production discovery mismatch")
            for name, tool in listing.items():
                for side, schema in (("input", tool.input_schema), ("output", tool.output_schema)):
                    frozen = json.loads((repo / f"tools/contracts/schemas/{name}.{side}.schema.json").read_text())
                    if schema != frozen:
                        raise ValueError(f"Published {name} {side} schema drift")
            write_json(directory / "discovery.json", [t.model_dump(mode="json", by_alias=True) for t in listing.values()])
            resources = []
            for uri, filename in (("rs://catalogs/task-set", "TaskSet.json"),
                    ("rs://catalogs/global-element-list", "GlobalElementList.json"),
                    ("rs://schemas/data-analysis-result", "data-analysis-result.schema.json")):
                result = await client.read_resource(uri)
                content = result.contents[0].text
                if content.encode() != (repo / "resources" / filename).read_bytes():
                    raise ValueError("Public resource byte mismatch")
                resources.append({"uri": uri, "sha256": hashlib.sha256(content.encode()).hexdigest()})
            write_json(directory / "resources.json", resources)
            guide = await client.get_prompt("rs_data_analysis_guide")
            write_json(directory / "guide.json", guide.model_dump(mode="json", by_alias=True))
            validate(config["arguments"], listing[config["tool_id"]].input_schema)
            phase = "inference"
            call_started = time.monotonic()
            response = await client.call_tool(config["tool_id"], config["arguments"], read_timeout_seconds=timeout + 60)
            row["call_seconds"] = time.monotonic() - call_started
            write_json(directory / "response.json", response.model_dump(mode="json", by_alias=True))
            body = response.structured_content
            if body is None:
                raise ValueError("Missing structured algorithm response")
            validate(body, listing[config["tool_id"]].output_schema)
            row.update(run_id=body.get("run_id"), inner_status=body.get("status"), error=body.get("error"))
            if response.is_error or body.get("status") != "success":
                code = (body.get("error") or {}).get("code")
                if code == "BACKEND_TIMEOUT":
                    row["status"] = "timeout"
                elif code == "DEVICE_UNAVAILABLE" and config["key"] == "sgg" and device == "cpu":
                    row["status"] = "unsupported"
                elif code in {"MODEL_ASSET_ERROR", "BACKEND_START_FAILED", "CONFIGURATION_ERROR"}:
                    row["status"] = "deployment_failed"
                else:
                    row["status"] = "inference_failed"
            else:
                audits = [json.loads(p.read_text()) for p in (directory / "tool-audit").glob("*.json")]
                row["artifacts_checked"] = validate_success(body, requested, audits, output_root)
                prediction = next(a for a in body["artifacts"] if a["role"] == "predictions")
                status_path = (output_root / prediction["path"].removeprefix("outputs/")).parent / "status.json"
                if json.loads(status_path.read_text()).get("status") != "success":
                    raise ValueError("Run artifact status did not complete")
                events = [json.loads(line) for p in (directory / "mcp-audit").rglob("*.jsonl")
                          for line in p.read_text().splitlines()]
                if not any(e.get("event") == "returned" and
                           e.get("response", {}).get("structuredContent", {}).get("run_id") == body["run_id"] for e in events):
                    raise ValueError("Missing corresponding completed MCP audit")
                row["runtime"] = next(a["runtime"] for a in audits if a["run_id"] == body["run_id"])
                row["status"] = "available"
                if device == "gpu":
                    # Keep the actual backend CUDA context alive across the
                    # external 2-second physical-UUID sampler. This adds no
                    # computation and is excluded from call_seconds.
                    row["gpu_observation_hold_seconds"] = 3
                    await asyncio.sleep(3)
    except Exception as error:
        row.update(status="deployment_failed" if phase == "startup" else "inference_failed",
                   phase=phase, exception=f"{type(error).__name__}: {error}")
        import traceback
        traceback.print_exc()
    row["elapsed_seconds"] = time.monotonic() - started
    write_json(directory / "result.json", row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def process_snapshot(root_pid):
    processes = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            processes[int(path.name)] = {"ppid": int(fields[1]), "start": fields[19], "rss": int(fields[21]) * os.sysconf("SC_PAGE_SIZE")}
        except (OSError, ValueError, IndexError):
            pass
    owned = {root_pid}
    while True:
        expanded = owned | {pid for pid, info in processes.items() if info["ppid"] in owned}
        if expanded == owned:
            break
        owned = expanded
    return {pid: processes[pid] for pid in owned if pid in processes}


def _attempt_number(directory):
    return int(directory.name.removeprefix("attempt-"))


def latest_attempt_directory(parent):
    directories = (path for path in Path(parent).glob("attempt-*") if path.is_dir())
    return max(directories, key=_attempt_number, default=None)


def next_attempt(parent):
    """Atomically reserve a new attempt without replacing existing evidence."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    latest = latest_attempt_directory(parent)
    number = _attempt_number(latest) + 1 if latest is not None else 1
    while True:
        directory = parent / f"attempt-{number:02d}"
        try:
            directory.mkdir()
        except FileExistsError:
            number += 1
        else:
            return directory


def latest_attempt_result(parent):
    """A newer explicit attempt supersedes every older result, even unfinished."""
    latest = latest_attempt_directory(parent)
    if latest is None:
        return None
    result = latest / "result.json"
    if not result.is_file():
        return {"status": "pending", "attempt": latest.name,
                "reason": "The latest explicit attempt has not produced a result"}
    body = json.loads(result.read_text())
    body["attempt"] = latest.name
    return body


def run_units(run, repo, selected=None, devices=("cpu", "gpu"), resume=False):
    manifest = json.loads((run / "inputs.json").read_text())
    configs = manifest["configs"]
    results = []
    for config in configs:
        if selected and config["key"] not in selected:
            continue
        for device in devices:
            parent = run / "units" / config["key"] / device
            previous = latest_attempt_result(parent)
            if resume and previous and previous.get("status") in {"available", "unsupported"}:
                continue
            directory = next_attempt(parent)
            if config.get("input_status") != "ready":
                row = {"key": config["key"], "tool_id": config["tool_id"], "device": device,
                       "status": "input_evidence_insufficient", "reason": config.get("reason")}
                write_json(directory / "result.json", row)
                results.append(row)
                continue
            print("START", config["key"], device, directory.name, flush=True)
            command = [sys.executable, str(Path(__file__).resolve()), "--repo", str(repo), "unit",
                       "--run", str(run), "--key", config["key"], "--device", device, "--directory", str(directory)]
            tracked, peak_rss, gpu_observations = {}, 0, []
            started = time.monotonic()
            deadline = (1800 if device == "cpu" else 900) + 240
            timed_out = False
            with (directory / "stderr.log").open("w") as log, (directory / "resources.jsonl").open("w") as resources:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while process.poll() is None:
                    snapshot = process_snapshot(process.pid)
                    tracked.update({pid: info["start"] for pid, info in snapshot.items()})
                    rss = sum(info["rss"] for info in snapshot.values())
                    peak_rss = max(peak_rss, rss)
                    gpu = []
                    if device == "gpu":
                        sample = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory",
                                                 "--format=csv,noheader,nounits"], capture_output=True, text=True)
                        for line in sample.stdout.splitlines():
                            fields = [part.strip() for part in line.split(",")]
                            if len(fields) == 3 and fields[0].isdigit() and int(fields[0]) in snapshot:
                                gpu.append({"pid": int(fields[0]), "gpu_uuid": fields[1], "memory_mib": fields[2]})
                        gpu_observations.extend(gpu)
                    resources.write(json.dumps({"seconds": time.monotonic() - started, "rss_bytes": rss,
                                                "pids": sorted(snapshot), "gpu": gpu}) + "\n")
                    resources.flush()
                    if time.monotonic() - started > deadline:
                        timed_out = True
                        break
                    time.sleep(2)
                # The MCP context normally closes everything; also reap owned processes on failures/timeouts.
                for pid, birth in reversed(list(tracked.items())):
                    try:
                        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
                        if fields[19] == birth:
                            os.kill(pid, signal.SIGTERM)
                    except (ProcessLookupError, FileNotFoundError):
                        pass
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            path = directory / "result.json"
            row = json.loads(path.read_text()) if path.exists() else {"key": config["key"], "tool_id": config["tool_id"], "device": device,
                "status": "timeout" if timed_out else "deployment_failed", "exit_code": process.returncode}
            row.update(attempt=directory.name, evidence=str(directory.relative_to(repo)),
                       wall_seconds=time.monotonic() - started, peak_tree_rss_bytes=peak_rss,
                       gpu_observations=gpu_observations)
            if device == "gpu" and row.get("status") == "available":
                expected_uuid = manifest["gpu_uuid"]
                observed = {g["gpu_uuid"] for g in gpu_observations}
                if expected_uuid not in observed or observed != {expected_uuid}:
                    row.update(status="inference_failed", exception="No exclusive physical GPU 3 process evidence")
            write_json(path, row)
            results.append(row)
            print("END", config["key"], device, row["status"], round(row["wall_seconds"], 1), flush=True)
            if row.get("phase") == "startup" and row["status"] == "deployment_failed":
                print("STOP: repair full-service startup before further cells", flush=True)
                return results
    return results


def summarize(run, report, repo=REPO):
    manifest = json.loads((run / "inputs.json").read_text())
    labels = {"available": "可用", "unsupported": "不支持", "input_evidence_insufficient": "输入证据不足",
              "deployment_failed": "部署失败", "inference_failed": "推理失败", "timeout": "超时", "pending": "未执行"}
    rows, statuses, groups = [], Counter(), Counter()
    for config in manifest["configs"]:
        row = {"configuration": config["key"], "tool_id": config["tool_id"], "model_id": config.get("model_id")}
        for device in ("cpu", "gpu"):
            result = latest_attempt_result(run / "units" / config["key"] / device) or {"status": "pending"}
            row[device] = result
            statuses[result["status"]] += 1
        cpu, gpu = row["cpu"]["status"], row["gpu"]["status"]
        if cpu == gpu == "available":
            group = "双设备可用"
        elif cpu == "available":
            group = "仅 CPU 可用"
        elif gpu == "available":
            group = "仅 GPU 可用"
        else:
            group = next((labels[s] for s in ("input_evidence_insufficient", "deployment_failed", "timeout", "inference_failed", "pending") if s in {cpu, gpu}), "不支持")
        row["classification"] = group
        groups[group] += 1
        rows.append(row)
    summary = {"configurations": len(rows), "units": len(rows) * 2, "unit_status_counts": dict(statuses),
               "configuration_counts": dict(groups), "rows": rows}
    write_json(run / "summary.json", summary)
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report.parent / "summary.json", summary)
    with (report.parent / "results.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["configuration", "tool_id", "model_id", "device", "status", "call_seconds", "wall_seconds", "peak_tree_rss_bytes", "evidence"])
        for row in rows:
            for device in ("cpu", "gpu"):
                result = row[device]
                writer.writerow([row["configuration"], row["tool_id"], row["model_id"], device, result["status"],
                    result.get("call_seconds"), result.get("wall_seconds"), result.get("peak_tree_rss_bytes"), result.get("evidence")])
    def cell(result):
        time_label = f" / {result['call_seconds']:.2f}s" if "call_seconds" in result else ""
        return labels[result["status"]] + time_label
    lines = ["# 全部算法工具 CPU / GPU 3 推理验收记录", "", "执行日期：2026-11-11。结论限于所选真实输入、部署权重及正式统一 MCP 的调用可用性，不是模型精度或科学有效性验收。", "",
        f"覆盖 {len(rows)} 个模型配置、{len(rows)*2} 个设备单元；当前结果：" + "，".join(f"{labels[k]} {v}" for k,v in statuses.items()) + "。", "",
        "GPU：物理索引 3，NVIDIA H100 PCIe，UUID `" + manifest["gpu_uuid"] + "`；进程内 `cuda:0`，`CUDA_VISIBLE_DEVICES=3`、`CUDA_DEVICE_ORDER=PCI_BUS_ID`。CPU 隐藏 CUDA。两种设备均设置 OMP/MKL/OpenBLAS 环境线程数为 4；工具内部实际线程以审计为准（如 P2Net 为 8）。", "",
        "每个执行单元重新启动正式 `rs_benchmark_mcp`，核对完整 37 工具及导出的输入/输出 Schema，读取三个公共资源和分析提示词，通过 MCP `call_tool` 执行；结束后关闭网关、后端并清理本单元拥有的进程。CPU 网关/客户端超时 1800/1860 秒，GPU 为 900/960 秒。", "",
        "判定同时要求内层成功、匹配 run_id 的实际设备审计、对应完整 MCP 返回审计、契约有效、产物大小和哈希一致、可读取且有效数值有限。GPU 另核对本单元进程实际使用的物理 UUID。发现查询、环境探测和合成测试不计作推理通过。", "",
        "| 配置 | CPU（MCP 调用耗时） | GPU 3（MCP 调用耗时） | 分类 |", "| --- | --- | --- | --- |"]
    lines.extend(f"| `{row['configuration']}` | {cell(row['cpu'])} | {cell(row['gpu'])} | {row['classification']} |" for row in rows)
    lines.extend(["", "设备分类按最新一次显式尝试汇总；先前失败证据保留，未拼接多次尝试的最佳结果。调用耗时包含工具内资产核验、预处理、模型构建/加载及推理；服务启动/关闭的全单元耗时另在 CSV/JSON 中记录。GPU 成功后为物理 UUID 采样保留上下文 3 秒，不增加计算、不计入调用耗时；驱动/JIT 缓存未统一清空，不能据此发布冷启动性能排名。", "", "## 未通过与输入边界", ""])
    for row in rows:
        for device in ("cpu", "gpu"):
            result = row[device]
            if result["status"] == "available":
                continue
            error = result.get("error") or {}
            reason = result.get("reason") or result.get("exception") or error.get("message") or "尚未执行"
            lines.append(f"- `{row['configuration']}` / {device}：{labels[result['status']]}。{reason}")
    lines.extend(["", "采样、原始通道、原生窗口、时间戳、源文件与输入哈希见 `inputs.json`。DPA 五个 profile 使用同一真实四通道测试窗口，不声称五城市匹配；SpaceNet 建筑 profile 使用已有真实 RGB 产品的原生窗口，不声称与建筑训练裁片尺度/域等价。SpaceNet、HiFRD 和 RoofMaterial 的划分限制均如实登记。DamageTriage 缺少可靠地理配对时不补造坐标。", "", "## 证据与复跑", "", f"本机完整证据根：`{run.relative_to(repo)}`（Git 忽略，包含真实输入和完整产物）。", "", "- `weights.json`、`weight-validation-final.json`、`glove-preparation.json`：18 方法全部资产与派生词向量哈希。", "- `inputs.json`、`archive-selection.json`：27 配置的来源、划分、预处理、输入哈希。", "- `environment-versions.json`、`environments/`、`*-native-check.json`：20 个环境版本、锁文件哈希、安装日志与原生组件验证。", "- `units/<配置>/<设备>/attempt-NN/`：请求、响应、发现、资源、提示词、输入快照、MCP/工具审计、资源采样、stderr、完整产物和判定。", "- 本目录 `summary.json`、`results.csv`、`progress.md`：最新汇总与执行决策；完整回归与逐项核实由本目录补充记录。", "", "从仓库根复跑（数据根和源部署根由参数注入）：", "", "```bash", "python3 scripts/algorithm_device_acceptance.py deploy --source <源部署根>/RS-Weights --run <独立验收根>", "python3 scripts/algorithm_device_acceptance.py sync --source-repo <源部署根> --run <独立验收根>/environments", "uv run --with py7zr==1.0.0 --with multivolumefile==0.2.3 python scripts/prepare_algorithm_acceptance_archives.py <真实数据根> <独立验收根>", "tools/BasicOperations/.venv/bin/python scripts/prepare_algorithm_acceptance_inputs.py --source <真实数据根> --run <独立验收根> --gpu-uuid <宿主GPU3的UUID>", "tools/BasicOperations/.venv/bin/python scripts/algorithm_device_acceptance.py run --run <独立验收根>", "# 修复后明确选择受影响配置/设备；旧尝试保留", "tools/BasicOperations/.venv/bin/python scripts/algorithm_device_acceptance.py run --run <独立验收根> --only <配置> --device <cpu或gpu>", "tools/BasicOperations/.venv/bin/python scripts/algorithm_device_acceptance.py summarize --run <独立验收根> --report <报告路径>", "```", "", "真实设备检查与运行须在能访问驱动的宿主环境执行。`--resume` 只保留最新已可用/已确认不支持的单元，其余仍需本轮显式重跑。公共 API、结果 Schema、类别顺序、网络结构及前向数学定义保持原样；仅修复等价 Pillow 枚举、同版本 TensorFlow 部署依赖和 SGG 原资产的集中加载。", ""])
    report.write_text("\n".join(lines))
    print(json.dumps({k:v for k,v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))
    return summary


def _sgg_source_hashes(engine):
    return {path.relative_to(engine): digest(path)
            for path in sorted((engine / "csrc").rglob("*")) if path.is_file()}


def _verify_sgg_record(record_path, binary_paths, checksum, sources):
    for component in json.loads(record_path.read_text(encoding="utf-8")):
        binary = Path(component["path"])
        if binary not in binary_paths or component.get("sha256") != checksum:
            continue
        expected = {str(binary.parent / path): sha for path, sha in sources.items()}
        rows = component.get("sources", [])
        if len(rows) == len(expected) and {row["path"]: row["sha256"] for row in rows} == expected:
            return
    raise ValueError(f"SGG extension or source hashes do not match {record_path}. "
                     "Supply the original --source-native-components record or rebuild the extension.")


def _sync_sgg_extension(source_repo, repo, sgg_directory, source_native_components):
    relative = sgg_directory / "maskrcnn_benchmark"
    target_engine = repo / relative
    pattern = "_C.cpython-310-*.so"
    source_method = native_source_directory(source_repo, sgg_directory, f"maskrcnn_benchmark/{pattern}")
    source_engine = source_method / "maskrcnn_benchmark"
    extensions = [path for path in source_engine.glob(pattern) if path.is_file()]
    if len(extensions) != 1:
        raise ValueError("Expected exactly one compiled CPython 3.10 SGG extension")
    extension = extensions[0]
    checksum = digest(extension)
    sources = _sgg_source_hashes(target_engine)
    if not sources:
        raise ValueError("No SGG extension sources verified")

    if source_method != source_repo / sgg_directory and not (source_engine / "csrc").exists():
        # Git moved the sources but left the ignored binary. Bind both to the same earlier build record.
        record = source_native_components or repo / sgg_directory / "build-info/pre-migration-native-components.json"
        binary_paths = (extension.relative_to(source_repo), relative / extension.name)
        _verify_sgg_record(record, binary_paths, checksum, sources)
    elif _sgg_source_hashes(source_engine) != sources:
        raise ValueError(f"Native extension source mismatch: {source_engine / 'csrc'}")

    copy_verified(extension, target_engine / extension.name, extension.stat().st_size, checksum)
    return {"path": str(relative / extension.name), "sha256": checksum,
            "sources": [{"path": str(relative / path), "sha256": sha} for path, sha in sources.items()]}


def sync_environments(source_repo, run, repo=REPO, uv="uv", cache=None, offline=False, *,
                      source_native_components=None):
    """Install frozen environments; local native wheels must match uv.lock."""
    import tomllib

    run.mkdir(parents=True, exist_ok=True)
    native = []
    registry = json.loads((repo / "tools/registry.json").read_text())
    runtimes = registry["runtimes"]
    for runtime_id in ("drnet", "sgg"):
        relative = Path(runtimes[runtime_id]["directory"])
        lock = tomllib.loads((repo / relative / "uv.lock").read_text())
        package = next(p for p in lock["package"] if p["name"] == "mmcv-full")
        wheel = Path(package["source"]["path"])
        checksum = package["wheels"][0]["hash"].removeprefix("sha256:")
        source = native_source_directory(source_repo, relative, wheel) / wheel
        status = copy_verified(source, repo / relative / wheel, source.stat().st_size, checksum)
        native.append({"path": str(relative / wheel), "sha256": checksum, "status": status})
    sgg_directory = Path(runtimes["sgg"]["directory"])
    native.append(_sync_sgg_extension(source_repo, repo, sgg_directory, source_native_components))
    write_json(run / "native-components.json", native)
    directories = [Path("mcp_server")] + [Path(v["directory"]) for v in runtimes.values()]
    records = []
    for relative in directories:
        metadata = tomllib.loads((repo / relative / "pyproject.toml").read_text())
        requirement = metadata["project"]["requires-python"]
        python_version = "3.10" if "<3.11" in requirement else "3.11"
        command = [str(uv), "sync", "--project", str(repo / relative), "--frozen", "--python", python_version]
        if cache:
            command.extend(["--cache-dir", str(cache)])
        if offline:
            command.append("--offline")
        started = time.monotonic()
        logfile = run / (relative.name + "-sync.log")
        print("sync", relative, flush=True)
        with logfile.open("w") as output:
            try:
                result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=1200,
                                        env={**os.environ, "UV_HTTP_TIMEOUT": "120"})
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        records.append({"directory": str(relative), "command": command, "exit_code": code,
                        "elapsed_seconds": time.monotonic() - started, "log": logfile.name})
        write_json(run / "environment-sync.json", records)
        if code == 0 and relative.name in {"FMoW", "RoofMaterial"}:
            write_json(run / (relative.name + "-native-links.json"), prepare_tensorflow_links(repo / relative))
        print(relative, code, flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("deploy")
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--run", type=Path, required=True)
    command = sub.add_parser("run")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--only", action="append")
    command.add_argument("--device", action="append", choices=["cpu", "gpu"])
    command.add_argument("--resume", action="store_true", help="Keep completed available/unsupported cells; explicitly retry the others")
    command = sub.add_parser("unit")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--key", required=True)
    command.add_argument("--device", choices=["cpu", "gpu"], required=True)
    command.add_argument("--directory", type=Path, required=True)
    command = sub.add_parser("sync")
    command.add_argument("--source-repo", type=Path, required=True)
    command.add_argument("--source-native-components", type=Path,
                         help="Pre-migration native-components.json for a locally built SGG extension left in the old directory")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--uv", default="uv")
    command.add_argument("--cache-dir", type=Path)
    command.add_argument("--offline", action="store_true")
    command = sub.add_parser("summarize")
    command.add_argument("--run", type=Path, required=True)
    command.add_argument("--report", type=Path, required=True)
    command = sub.add_parser("native-libs")
    command.add_argument("--environment", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "deploy":
        rows = deploy(args.source.resolve(), args.run.resolve(), args.repo.resolve())
        return int(any(row["status"] == "error" for row in rows))
    if args.command == "sync":
        rows = sync_environments(args.source_repo.resolve(), args.run.resolve(), args.repo.resolve(), args.uv,
                                 args.cache_dir, args.offline, source_native_components=args.source_native_components)
        return int(any(row["exit_code"] for row in rows))
    if args.command == "run":
        rows = run_units(args.run.resolve(), args.repo.resolve(), args.only, args.device or ("cpu", "gpu"), args.resume)
        return int(any(row["status"] not in {"available", "unsupported"} for row in rows))
    if args.command == "unit":
        config = next(c for c in json.loads((args.run / "inputs.json").read_text())["configs"] if c["key"] == args.key)
        asyncio.run(unit(config, args.device, args.directory.resolve(), args.run.resolve(), args.repo.resolve()))
    if args.command == "summarize":
        summarize(args.run.resolve(), args.report.resolve(), args.repo.resolve())
    if args.command == "native-libs":
        write_json(args.output.resolve(), prepare_tensorflow_links(args.environment.resolve()))


if __name__ == "__main__":
    raise SystemExit(main())
