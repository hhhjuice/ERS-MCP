"""Typed public contract and complete artifacts for RoofMapNet roof lines."""
from __future__ import annotations

import os
import threading
import time

import torch

from rs_tool_contracts.execution import RunFiles, ToolFailure, check_cancelled, digest, error_info
from rs_tool_contracts.geometry import RoofLine, RoofStructureRequest, RoofStructureResponse, RoofStructureResult
from rs_tool_contracts.imagery import read_rgb
from rs_tool_contracts.method_runtime import model_descriptor, select_device, verify_weights
from rs_tool_contracts.models import RuntimeInfo
from rs_tool_contracts.protocol import Operation
from rs_tool_contracts.paths import method_weights_dir
from .runtime import RoofStructureExtractor

MODEL_ID = "roofmapnet-roof-lines-v1"
MODEL_VERSION = "1.0.0"
_LOCK = threading.RLock()
_EXTRACTORS = {}
_MODEL_LOADS = 0


def extract_handler(request, assets, run_id, cancel):
    global _MODEL_LOADS
    started = time.perf_counter()
    # Validate every asset before allocating the model or starting a run.
    images, observed = [], []
    for index, item in enumerate(request.inputs):
        check_cancelled(cancel)
        array, metadata = read_rgb(assets.resolve_input(item.path, must_exist=True), item.path,
                                   item.object_id or f"input-{index}", required_shape=(512, 512))
        images.append(metadata)
        if metadata.observation_status == "observed":
            observed.append((index, array))
    device = select_device(request.device)
    run = RunFiles(assets, "roofmapnet", run_id, request.output_dir, cancel)
    acquired = False
    try:
        while not _LOCK.acquire(timeout=0.1):
            check_cancelled(cancel)
        acquired = True
        check_cancelled(cancel)
        threads = int(os.environ.get("RS_TOOL_CPU_THREADS", "4"))
        if threads < 1:
            raise ValueError("RS_TOOL_CPU_THREADS must be positive")
        torch.set_num_threads(threads)
        lines = []
        if observed:
            components = verify_weights("RoofMapNet", repo=assets.roots["repo"])
            if set(components) != {"roof_structure"}:
                raise ToolFailure("MODEL_ASSET_ERROR", "Unexpected roof model component roles")
            root = method_weights_dir("RoofMapNet", repo=assets.roots["repo"])
            key = (str(device), str(root), digest(root / "manifest.json"))
            for stale in list(_EXTRACTORS):
                if stale[0] == key[0] and stale != key:
                    _EXTRACTORS.pop(stale, None)
            if key not in _EXTRACTORS:
                _EXTRACTORS[key] = RoofStructureExtractor(request.device, repo=assets.roots["repo"])
                _MODEL_LOADS += 1
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            engine = _EXTRACTORS[key]
            try:
                raw = engine.extract_arrays([array for _, array in observed], request.batch_size, cancel)
            except Exception:
                _EXTRACTORS.pop(key, None)
                raise
            for (index, _), prediction in zip(observed, raw):
                metadata = images[index]
                images[index] = metadata.model_copy(update={"result_count": len(prediction["scores"])})
                for ordinal, (endpoints, score) in enumerate(zip(prediction["endpoints_pixels"], prediction["scores"])):
                    lines.append(RoofLine(line_id=f"{index}:line:{ordinal}", input_index=index,
                        object_id=metadata.object_id, path=metadata.path,
                        endpoints_pixels=tuple(tuple(float(value) for value in point) for point in endpoints),
                        score=float(score)))
        check_cancelled(cancel)
        result = RoofStructureResult(images=images, lines=lines, total_count=len(lines), returned_count=len(lines))
        response = RoofStructureResponse(
            run_id=run_id,
            inputs=request.inputs,
            model=model_descriptor("RoofMapNet", assets, MODEL_ID, MODEL_VERSION),
            runtime=RuntimeInfo(
                device_requested=request.device,
                device_actual=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                elapsed_seconds=time.perf_counter() - started,
                cpu_threads=torch.get_num_threads(),
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" and observed else None,
                model_loads=_MODEL_LOADS,
            ),
            result=result,
            warnings=[f"UNOBSERVABLE_INPUT: input {index} has no valid pixels; inference was skipped."
                      for index, image in enumerate(images) if image.observation_status == "unobservable"],
        )
        return run.complete(response, "lines", request.preview_limit)
    except Exception as error:
        run.fail(error_info(error, assets))
        raise
    finally:
        if acquired:
            _LOCK.release()


OPERATION = Operation("roofmapnet_extract_roof_structure", "RoofMapNet 屋顶结构线提取",
    "Extract two-dimensional roof structure lines from one or more 512x512 three-channel uint8 RGB object crops. "
    "Returns continuous original-pixel (x,y) endpoints and uncalibrated sigmoid model scores. "
    "Does not locate buildings or classify line types. Fully masked inputs are unobservable; partially masked crops "
    "must be replaced by a valid ROI. Georeferencing is preserved as metadata. Full predictions are artifacts.",
    RoofStructureRequest, RoofStructureResponse, extract_handler)


def extract_roof_structure(**arguments):
    return OPERATION.execute(arguments).model_dump(mode="json")


def execute(arguments, *, assets=None, cancel=None):
    return OPERATION.execute(arguments, assets=assets, cancel=cancel).model_dump(mode="json")
