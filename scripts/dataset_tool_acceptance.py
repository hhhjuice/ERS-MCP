"""Maintenance-only native-package acceptance through the complete MCP service.

Package routing and source metadata stay in this private runner. Input images and
labels are never rewritten; derived building supports come from successful tools.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

try:
    from .algorithm_device_acceptance import digest, write_json, process_snapshot
except ImportError:
    from algorithm_device_acceptance import digest, write_json, process_snapshot


MODELS = {
    'flair': 'flair-lc-aerial-v1', 'satmae': 'satmae-fmow-rgb-v1',
    'fmow': 'fmow-densenet161-nometa-v1', 'dpa': 'dpa-unet-wuhan-v1',
    'samroad': 'samroad-road-v1', 'sgg': 'sgg-rpcm-hbb-sgdet-v1',
}
CPU_METHODS = {'asd', 'p2net', 'roofmaterial', 'mstar_sca_conet', 'damagetriage'}
CLEANUP_GRACE_SECONDS = 20
ROOF_ROI_SCOPE = 'Classification covers only the selected fully observed native ROI; resampling adds no spatial detail.'


def mandatory_implementation_paths(repo):
    """Return every required source for the final maintenance implementation audit."""
    relatives = [
        'scripts/dataset_tool_acceptance.py', 'scripts/algorithm_device_acceptance.py', 'scripts/mcp_auxiliary_acceptance.py',
        'tools/SpecialAnalysis/SAMRoad/samroad_tool/runtime.py',
        'tools/SpecialAnalysis/DamageTriage/damagetriage_tool/api.py',
        'tools/SpecialAnalysis/DamageTriage/damagetriage_tool/contracts.py',
        'tools/SpecialAnalysis/DamageTriage/damagetriage_tool/runtime.py',
        'tools/GeneralPerception/SatMAE/satmae_tool/api.py',
        'tools/GeneralPerception/SatMAE/satmae_tool/device.py',
        'tools/GeneralPerception/SatMAE/satmae_tool/runtime.py']
    paths = [Path(repo) / relative for relative in relatives]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing mandatory implementation source: ' + ', '.join(missing))
    return paths


def confined(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Asset must be a confined relative path')
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError('Asset escapes data root')
    return resolved


def build_manifest(dataset_root, inventory_path, registry_path, *, expected_count=90, gpu_uuid, gpu_index=3):
    """Validate the whole inventory before returning any executable case."""
    dataset_root, inventory_path, registry_path = map(Path, (dataset_root, inventory_path, registry_path))
    data = dataset_root / 'data'
    packages_path = data / 'packages.json'
    packages = json.loads(packages_path.read_text())['packages']
    with inventory_path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected_count or len(packages) != expected_count:
        raise ValueError('Package count differs from the frozen expected count')
    for key in ('sample_id', 'primary_asset', 'package_id'):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f'duplicate inventory {key}')
    if len({p['package_id'] for p in packages}) != len(packages):
        raise ValueError('duplicate package identity')
    package_by_id = {p['package_id']: p for p in packages}
    if set(package_by_id) != {r['package_id'] for r in rows}:
        raise ValueError('Package identity set differs from inventory')
    tools = {t['tool_id']: t for t in json.loads(registry_path.read_text())['tools']}
    cases = []
    for row in sorted(rows, key=lambda r: r['sample_id']):
        package = package_by_id[row['package_id']]
        if row['primary_asset'] != 'data/' + package['primary_asset']:
            raise ValueError('Package primary asset binding differs from inventory')
        registration = tools.get(row['tool_id'], {})
        if registration.get('method_id') != row['method_id']:
            raise ValueError('Tool/method mapping differs from registry')
        files = [package['primary_asset'], *package['companion_assets']]
        if len(set(files)) != len(files):
            raise ValueError('duplicate package asset')
        assets = []
        for relative in files:
            path = confined(data, relative)
            size, checksum = path.stat().st_size, digest(path)
            if relative == package['primary_asset'] and (size != int(row['size_bytes']) or checksum != row['sha256']):
                raise ValueError(f"Native input size/hash drift for {row['sample_id']}")
            assets.append(dict(path='data/' + relative, size_bytes=size, sha256=checksum))
        method = row['method_id']
        item = dict(path=row['primary_asset'], object_id='observation-' + row['sample_id'])
        arguments = {'inputs': [item]}
        if method in MODELS:
            arguments['model_id'] = MODELS[method]
        if method == 'satmae':
            from PIL import Image
            with Image.open(confined(data, package['primary_asset'])) as image:
                timestamp = image.info.get('acquisition_time')
            if timestamp:
                parsed = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                item['timestamp'] = parsed.strftime('%Y-%m-%dT%H')
        if method == 'pix2poly':
            source = row['source_reference'].lower()
            names = [name for name in ('whu', 'inria', 'spacenet') if name in source]
            if len(names) != 1:
                raise ValueError('Ambiguous maintenance Pix2Poly profile')
            arguments['model_id'] = 'pix2poly-' + names[0] + '-v1'
        if method == 'prithvi':
            import rasterio
            with rasterio.open(confined(data, package['primary_asset'])) as image:
                bands = image.count
            if bands not in (6, 13):
                raise ValueError('Unsupported native Prithvi band count')
            arguments['model_id'] = 'prithvi-flood-v2' if bands == 13 else 'prithvi-burn-scar-v2'
        cases.append(dict(sample_id=row['sample_id'], package_id=row['package_id'],
                          primary_asset=row['primary_asset'], method_id=method, tool_id=row['tool_id'],
                          runtime_id=registration.get('runtime_id', method), arguments=arguments,
                          device='auto' if method == 'satmae' else 'cpu' if method in CPU_METHODS else 'gpu',
                          timeout_seconds=1800 if method in {'dpa', 'samroad'} else 900,
                          assets=assets, source_reference=row['source_reference'], source_split=row['split'],
                          prerequisites=['polyworld_extract_building_polygons', 'shapely_validate_repair_geometries']
                          if method == 'damagetriage' else []))
    return dict(schema_version='rs-native-tool-acceptance/1.0', created_at=datetime.now(timezone.utc).isoformat(),
                package_count=len(cases), gpu_uuid=gpu_uuid, gpu_index=gpu_index,
                source_inventory_sha256=digest(inventory_path), source_packages_sha256=digest(packages_path),
                cases=cases)


def latest_result(parent):
    attempts = sorted((p for p in Path(parent).glob('attempt-*') if p.is_dir()),
                      key=lambda p: int(p.name.removeprefix('attempt-')))
    if not attempts:
        return None
    path = attempts[-1] / 'result.json'
    if not path.exists():
        return {'status': 'interrupted', 'attempt': attempts[-1].name}
    return {**json.loads(path.read_text()), 'attempt': attempts[-1].name}


def next_attempt(parent):
    parent = Path(parent)
    attempts = sorted((p for p in parent.glob('attempt-*') if p.is_dir()),
                      key=lambda p: int(p.name.removeprefix('attempt-')))
    number = int(attempts[-1].name.split('-')[-1]) + 1 if attempts else 1
    result = parent / f'attempt-{number:02d}'
    result.mkdir(parents=True, exist_ok=False)
    return result


def load_manifest(run):
    """Check a new preparation seal, or existing legacy result hash bindings.

    Legacy running sessions deliberately keep their method/device/attempts format.
    Their already-recorded result digests bind the same frozen inputs bytes; no
    sidecar is retroactively created or trusted from a mutable summary.
    """
    raw = (run / 'inputs.json').read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    cases = manifest['cases']
    if manifest['package_count'] != len(cases):
        raise ValueError('Frozen manifest package count mismatch')
    for key in ('sample_id', 'package_id', 'primary_asset'):
        if len({c[key] for c in cases}) != len(cases):
            raise ValueError('duplicate frozen manifest ' + key)
    for case in cases:
        sid = case['sample_id']
        if not isinstance(sid, str) or not sid or Path(sid).name != sid or sid in ('.', '..'):
            raise ValueError('Invalid frozen manifest sample identity')
    seal = run / 'inputs.sha256.json'
    if seal.exists() and json.loads(seal.read_text()).get('inputs_sha256') != checksum:
        raise ValueError('Frozen manifest seal digest mismatch')
    # Historical rows cannot authenticate a changed manifest, even when the
    # latest attempt has not yet written its own result.
    for path in (run / 'cases').glob('*/attempt-*/result.json'):
        row = json.loads(path.read_text())
        if 'inputs_sha256' in row and row['inputs_sha256'] != checksum:
            raise ValueError('Frozen manifest digest differs from recorded evidence: ' + str(path))
    return manifest, checksum


def validated_result(run, case, checksum):
    """Never count or skip an unbound latest success; never select an older one."""
    result = latest_result(run / 'cases' / case['sample_id'])
    if result is None:
        return None
    success = result.get('status') == 'success'
    for key in ('sample_id', 'package_id', 'method_id', 'tool_id'):
        if (success or key in result) and result.get(key) != case[key]:
            raise ValueError('Case evidence identity mismatch: ' + key)
    if 'primary_asset' in result and result['primary_asset'] != case['primary_asset']:
        raise ValueError('Case evidence identity mismatch: primary_asset')
    if (success or 'inputs_sha256' in result) and result.get('inputs_sha256') != checksum:
        raise ValueError('Case evidence manifest digest mismatch')
    attempt = run / 'cases' / case['sample_id'] / result['attempt']
    saved_case = attempt / 'case.json'
    if success or saved_case.exists():
        if not saved_case.exists() or json.loads(saved_case.read_text()) != case:
            raise ValueError('Saved case evidence differs from frozen manifest')
    if not success:
        return result
    session = confined(run, result.get('session', ''))
    setting_path = session / 'session.json'
    if not setting_path.exists():
        raise ValueError('Missing session identity evidence')
    setting = json.loads(setting_path.read_text())
    if (setting.get('method') != case['method_id'] or setting.get('device') != case['device']
            or setting.get('attempts', {}).get(case['sample_id']) != str(attempt.relative_to(run))):
        raise ValueError('Session case/configuration identity mismatch')
    requested = 'cuda:0' if case['device'] == 'gpu' else case['device']
    request_path = attempt / '03-target/request.json'
    if not request_path.exists():
        raise ValueError('Missing target request evidence')
    request = json.loads(request_path.read_text())
    expected_arguments = json.loads(json.dumps(case['arguments']))
    expected_producers = []
    if case['method_id'] == 'damagetriage':
        derived, expected_producers = validate_damage_derivation(case, attempt, session, result)
        expected_arguments['footprints'] = {'path': derived['path']}
    if case['method_id'] == 'roofmaterial' and ((attempt / 'derived-input.json').exists() or result.get('derived_input')):
        derived = validate_roofmaterial_derivation(run, case, attempt, session, result)
        expected_arguments['inputs'][0]['path'] = derived['path']
        expected_producers = [('rasterio_clip_raster_aoi', derived['crop']['run_id']),
                              ('rasterio_resample_raster_grid', derived['resample']['run_id'])]
    if (request.get('tool_id') != case['tool_id'] or request.get('arguments') != expected_arguments
            or request.get('device_requested') != requested or result.get('device_requested') != requested):
        raise ValueError('Target request/configuration identity mismatch')
    outputs = session / 'outputs'
    if result.get('output_root') != str(outputs.relative_to(run)):
        raise ValueError('Saved target output-root identity mismatch')
    body, detail = _saved_successful_call(attempt, '03-target', case['tool_id'], expected_arguments, session, result)
    if (result.get('run_id') != body['run_id'] or result.get('runtime') != detail['runtime']
            or result.get('full_result') != detail['verification']):
        raise ValueError('Saved target result run/runtime/verification identity mismatch')
    if [(call.get('tool_id'), call.get('run_id')) for call in result['calls']] != [*expected_producers, (case['tool_id'], body['run_id'])]:
        raise ValueError('Saved call sequence differs from the required producer/target chain')
    return result


def verify_assets(case, data):
    for asset in case['assets']:
        path = confined(data, asset['path'].removeprefix('data/'))
        if path.stat().st_size != asset['size_bytes'] or digest(path) != asset['sha256']:
            raise ValueError('Frozen native asset size/hash drift: ' + asset['path'])


def largest_valid_square(mask):
    """O(HW) time/O(W) memory; ties use earliest native top-left row, then column."""
    height = len(mask)
    width = len(mask[0]) if height else 0
    if not width or any(len(row) != width for row in mask):
        raise ValueError('Valid mask must be a nonempty rectangular grid')
    previous = [0] * (width + 1)
    best_size, best_y, best_x = 0, 0, 0
    for y, row in enumerate(mask):
        current = [0] * (width + 1)
        for x, valid in enumerate(row):
            if valid:
                size = 1 + min(previous[x], previous[x + 1], current[x])
                current[x + 1] = size
                top, left = y - size + 1, x - size + 1
                if size > best_size or (size == best_size and (top, left) < (best_y, best_x)):
                    best_size, best_y, best_x = size, top, left
        previous = current
    if not best_size:
        raise ValueError('Native RGB observation has no fully valid square')
    return {'x': best_x, 'y': best_y, 'width': best_size, 'height': best_size}


def roofmaterial_native_plan(case, data):
    import numpy as np
    import rasterio
    verify_assets(case, data)
    item = case['arguments']['inputs'][0]
    if len(case['arguments']['inputs']) != 1 or item['path'] != case['primary_asset']:
        raise ValueError('RoofMaterial preparation requires its frozen primary input')
    assets = [a for a in case['assets'] if a['path'] == item['path']]
    if len(assets) != 1:
        raise ValueError('Missing frozen primary asset identity')
    with rasterio.open(confined(data, item['path'].removeprefix('data/'))) as raster:
        if raster.count < 3:
            raise ValueError('RoofMaterial preparation requires three native RGB bands')
        valid = (raster.read_masks([1, 2, 3]) > 0).all(axis=0)
        valid &= np.isfinite(raster.read([1, 2, 3])).all(axis=0)
        source = {**assets[0], 'object_id': item.get('object_id'), 'width': raster.width, 'height': raster.height,
                  'total_pixels': raster.width * raster.height, 'valid_rgb_pixels': int(valid.sum())}
    if source['valid_rgb_pixels'] == source['total_pixels']:
        return None
    return source, largest_valid_square(valid)


def _output_asset(outputs, reference):
    if not isinstance(reference, str) or not reference.startswith('outputs/'):
        raise ValueError('Derived input must reference a registered output asset')
    return confined(outputs, reference.removeprefix('outputs/'))


def _roof_raster_files(body, outputs, side, object_id):
    import numpy as np
    import rasterio
    info = body['result']['raster']
    if (info.get('width'), info.get('height'), info.get('count'), info.get('object_id')) != (side, side, 3, object_id):
        raise ValueError('Derived RGB raster dimensions/object identity mismatch')
    mask = info.get('valid_mask')
    if not isinstance(mask, dict) or mask.get('reference_path') != info['path'] or mask.get('key') is not None:
        raise ValueError('Derived RGB raster has no bound explicit validity mask')
    artifacts = {}
    for artifact in body['artifacts']:
        reference = artifact['path']
        path = _output_asset(outputs, reference)
        if reference in artifacts or path.stat().st_size != artifact['size_bytes'] or digest(path) != artifact['sha256']:
            raise ValueError('Derived producer artifact size/hash identity mismatch')
        artifacts[reference] = {key: artifact[key] for key in ('path', 'sha256', 'size_bytes')}
    if info['path'] not in artifacts or mask['path'] not in artifacts:
        raise ValueError('Derived raster/mask is not a registered producer artifact')
    for reference, is_mask in ((info['path'], False), (mask['path'], True)):
        with rasterio.open(_output_asset(outputs, reference)) as raster:
            values = raster.read()
            if (raster.width, raster.height, raster.count) != (side, side, 3):
                raise ValueError('Derived artifact RGB grid mismatch')
            if not (raster.read_masks() > 0).all() or not np.isfinite(values).all():
                raise ValueError('Derived artifact contains invalid observation pixels')
            if is_mask and not np.isin(values, [1, 255]).all():
                raise ValueError('Selected ROI is not fully valid in its explicit mask')
    if info.get('valid_pixels') != [side * side] * 3:
        raise ValueError('Derived raster validity counts mismatch')
    return artifacts[info['path']], artifacts[mask['path']]


def _roof_transform(transform, source, target, source_size, target_size, backward):
    a, b, c, d, e, f = backward
    forward = [1/a, 0., -c/a, 0., 1/e, -f/e]
    if (transform.get('source_path') != source or transform.get('target_path') != target
            or transform.get('source_size') != source_size or transform.get('target_size') != target_size
            or transform.get('convention') != 'continuous_pixel_xy_top_left_corner'):
        raise ValueError('Derived raster transform identity mismatch')
    for key, expected in (('target_to_source', backward), ('source_to_target', forward)):
        actual = transform.get(key, [])
        if len(actual) != 6 or not all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12) for x, y in zip(actual, expected)):
            raise ValueError('Derived raster transform mapping mismatch')


def roofmaterial_derived_record(case, source, window, crop, resized, outputs):
    """Validate the declared physical chain and build one canonical evidence record."""
    primary = [a for a in case['assets'] if a['path'] == case['primary_asset']]
    item = case['arguments']['inputs'][0]
    if (len(primary) != 1 or any(source.get(k) != primary[0][k] for k in ('path', 'sha256', 'size_bytes'))
            or source.get('object_id') != item.get('object_id')):
        raise ValueError('Derived preparation source differs from frozen primary identity')
    width, height = source.get('width'), source.get('height')
    total, observed = source.get('total_pixels'), source.get('valid_rgb_pixels')
    if (type(width) is not int or type(height) is not int or min(width, height) <= 0
            or type(observed) is not int or total != width * height or not 0 < observed < total):
        raise ValueError('Invalid native ROI observation counts')
    if set(window) != {'x', 'y', 'width', 'height'} or any(type(v) is not int for v in window.values()):
        raise ValueError('Native ROI requires an integer pixel window')
    x, y, side = window['x'], window['y'], window['width']
    if min(x, y) < 0 or side <= 0 or window['height'] != side or x + side > width or y + side > height or side * side > observed:
        raise ValueError('Native ROI is outside its observed source grid')
    c, r = crop['result'], resized['result']
    if c.get('window') != window or c.get('truncated') is not False or c.get('mode') != 'rectangle':
        raise ValueError('Saved crop result differs from selected native ROI')
    crop_files = _roof_raster_files(crop, outputs, side, item.get('object_id'))
    resized_files = _roof_raster_files(resized, outputs, 64, item.get('object_id'))
    crop_size, target_size = {'width': side, 'height': side}, {'width': 64, 'height': 64}
    _roof_transform(c['transform'], item['path'], c['raster']['path'],
                    {'width': width, 'height': height}, crop_size, [1., 0., float(x), 0., 1., float(y)])
    _roof_transform(r['transform'], c['raster']['path'], r['raster']['path'],
                    crop_size, target_size, [side/64, 0., 0., 0., side/64, 0.])
    if (r.get('source', {}).get('path') != c['raster']['path'] or r.get('resampling') != 'nearest'
            or r.get('spatial_detail_added') is not False):
        raise ValueError('Resampling must preserve the crop identity with no added spatial detail')
    return {'kind': 'roofmaterial_valid_square/1.0', 'source': source, 'window': window,
            'coverage_fraction': side * side / total, 'resampling': 'nearest', 'spatial_detail_added': False,
            'path': r['raster']['path'], 'sha256': resized_files[0]['sha256'],
            'crop': {'run_id': crop['run_id'], 'raster': crop_files[0], 'valid_mask': crop_files[1], 'transform': c['transform']},
            'resample': {'run_id': resized['run_id'], 'raster': resized_files[0], 'valid_mask': resized_files[1], 'transform': r['transform']},
            'scope': ROOF_ROI_SCOPE}


async def prepare_roofmaterial_input(case, data, attempt, outputs, call, call_log=None):
    arguments = json.loads(json.dumps(case['arguments']))
    calls = call_log if call_log is not None else []
    plan = roofmaterial_native_plan(case, data)
    if plan is None:
        return arguments, None, calls
    source, window = plan
    crop, detail = await call('rasterio_clip_raster_aoi',
        {'inputs': arguments['inputs'], 'bands': [1, 2, 3], 'window': window, 'require_all_valid': True},
        attempt / '01-valid-roi', inference=False)
    calls.append(detail)
    cropped = crop['result']['raster']
    resized, detail = await call('rasterio_resample_raster_grid',
        {'inputs': [{'path': cropped['path'], 'object_id': arguments['inputs'][0].get('object_id')}],
         'mask': cropped['valid_mask'], 'output_size': {'width': 64, 'height': 64}, 'resampling': 'nearest'},
        attempt / '02-resample', inference=False)
    calls.append(detail)
    record = roofmaterial_derived_record(case, source, window, crop, resized, outputs)
    verify_assets(case, data)
    write_json(attempt / 'derived-input.json', record)
    arguments['inputs'][0]['path'] = record['path']
    return arguments, record, calls


def _saved_successful_call(attempt, stage, tool_id, arguments, session, result, *, inference=True):
    """Reopen saved transport, private audit and complete committed artifacts."""
    try:
        from .algorithm_device_acceptance import validate_success, validate_complete_result
    except ImportError:
        from algorithm_device_acceptance import validate_success, validate_complete_result
    directory = attempt / stage
    def read(name):
        path = directory / name
        if not path.is_file():
            raise ValueError('Missing preparation call evidence: ' + str(path))
        return json.loads(path.read_text())
    if read('request.json') != {'tool_id': tool_id, 'arguments': arguments, 'device_requested': result['device_requested']}:
        raise ValueError('Preparation request identity mismatch')
    response, events, detail = read('response.json'), read('mcp-events.json'), read('verification.json')
    body = response.get('structuredContent')
    def identities(items):
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise ValueError('Saved response has invalid observation identities')
        return [{'path': item.get('path'), 'object_id': item.get('object_id')} for item in items]
    if (response.get('isError') or not isinstance(body, dict) or body.get('tool_id') != tool_id
            or not isinstance(body.get('run_id'), str) or not body['run_id']
            or body.get('status') != 'success' or identities(body.get('inputs', [])) != identities(arguments.get('inputs', []))):
        raise ValueError('Preparation response identity/status mismatch')
    if (detail.get('status') != 'success' or detail.get('tool_id') != tool_id or detail.get('run_id') != body.get('run_id')
            or detail.get('response_sha256') != digest(directory / 'response.json') or result.get('calls', []).count(detail) != 1):
        raise ValueError('Preparation verification/result call identity mismatch')
    started, returned = ([e for e in events if e.get('event') == name] for name in ('started', 'returned'))
    if (len(events) != 2 or len(started) != 1 or len(returned) != 1 or started[0].get('attempt_id') != returned[0].get('attempt_id')
            or started[0].get('params', {}).get('name') != tool_id or started[0]['params'].get('arguments') != arguments
            or returned[0].get('response', {}).get('isError')
            or returned[0].get('response', {}).get('structuredContent') != body):
        raise ValueError('Missing or contradictory paired preparation MCP audit')
    if matching_events(session / 'mcp-audit', body, tool_id, arguments) != events:
        raise ValueError('Saved call differs from the complete session MCP audit')
    private_path = session / 'tool-audit' / (body['run_id'] + '.json')
    if not private_path.is_file():
        raise ValueError('Missing private saved-call runtime/model audit')
    private = json.loads(private_path.read_text())
    if private.get('run_id') != body['run_id']:
        raise ValueError('Private saved-call audit run identity mismatch')
    outputs = session / 'outputs'
    if inference:
        if read('tool-audit.json') != private or detail.get('runtime') != private.get('runtime'):
            raise ValueError('Saved inference runtime/model audit identity mismatch')
        if 'model_id' in arguments and private.get('model', {}).get('model_id') != arguments['model_id']:
            raise ValueError('Saved inference model configuration identity mismatch')
        validate_success(body, result['device_requested'], [private], outputs)
    elif detail.get('runtime') is not None or private.get('runtime', {}).get('device_actual') != 'cpu':
        raise ValueError('Saved BasicOperations runtime audit identity mismatch')
    checked = validate_complete_result(body, outputs, expected_tool=tool_id, expected_inputs=arguments.get('inputs'))
    if detail.get('verification') != checked:
        raise ValueError('Saved verification differs from reopened complete call evidence')
    return body, detail


def validate_damage_derivation(case, attempt, session, result):
    detected, _ = _saved_successful_call(attempt, '01-detection', 'polyworld_extract_building_polygons',
        {'inputs': case['arguments']['inputs']}, session, result)
    prediction = next(a['path'] for a in detected['artifacts'] if a['role'] == 'predictions')
    repaired, _ = _saved_successful_call(attempt, '02-geometry', 'shapely_validate_repair_geometries',
        {'source': {'kind': 'result', 'path': prediction, 'image_path': case['primary_asset']}, 'repair': True},
        session, result, inference=False)
    path = attempt / 'derived-input.json'
    if not path.is_file():
        raise ValueError('Missing derived DamageTriage support evidence')
    derived = json.loads(path.read_text())
    support = repaired['result']['layer_path']
    if (derived.get('path') != support or derived.get('source_tool_run_id') != repaired['run_id']
            or derived.get('sha256') != digest(_output_asset(session / 'outputs', support))):
        raise ValueError('DamageTriage support differs from the audited producer layer/hash')
    return derived, [('polyworld_extract_building_polygons', detected['run_id']),
                     ('shapely_validate_repair_geometries', repaired['run_id'])]


def validate_roofmaterial_derivation(run, case, attempt, session, result):
    path = attempt / 'derived-input.json'
    if not path.is_file():
        raise ValueError('Missing derived ROI evidence')
    derived = json.loads(path.read_text())
    if derived.get('kind') != 'roofmaterial_valid_square/1.0' or result.get('derived_input') != derived:
        raise ValueError('Unknown or contradictory derived ROI policy/row evidence')
    if result.get('output_root') != str((session / 'outputs').relative_to(run)):
        raise ValueError('Derived output-root identity mismatch')
    crop, _ = _saved_successful_call(attempt, '01-valid-roi', 'rasterio_clip_raster_aoi',
        {'inputs': case['arguments']['inputs'], 'bands': [1, 2, 3],
         'window': derived['window'], 'require_all_valid': True}, session, result, inference=False)
    raster = crop['result']['raster']
    resized, _ = _saved_successful_call(attempt, '02-resample', 'rasterio_resample_raster_grid',
        {'inputs': [{'path': raster['path'], 'object_id': case['arguments']['inputs'][0].get('object_id')}],
         'mask': raster['valid_mask'], 'output_size': {'width': 64, 'height': 64}, 'resampling': 'nearest'},
        session, result, inference=False)
    expected = roofmaterial_derived_record(case, derived['source'], derived['window'], crop, resized, session / 'outputs')
    if derived != expected:
        raise ValueError('Derived ROI record differs from its audited producer chain')
    return expected


def matching_events(root, body, tool_id, arguments):
    events = [json.loads(line) for p in root.rglob('*.jsonl') for line in p.read_text().splitlines()]
    returned = [e for e in events if e.get('event') == 'returned'
                and e.get('response', {}).get('structuredContent', {}).get('run_id') == body['run_id']]
    if len(returned) != 1 or returned[0]['response']['structuredContent'] != body:
        raise ValueError('Missing or contradictory completed MCP response audit')
    selected = [e for e in events if e['attempt_id'] == returned[0]['attempt_id']]
    starts = [e for e in selected if e['event'] == 'started']
    if len(starts) != 1 or starts[0]['params']['name'] != tool_id or starts[0]['params']['arguments'] != arguments:
        raise ValueError('MCP request identity/arguments mismatch')
    return selected


def sample_gpu(expected_uuid):
    owned = process_snapshot(os.getpid())
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_gpu_memory',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    values = []
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 3 and parts[0].isdigit() and int(parts[0]) in owned:
            values.append(dict(pid=int(parts[0]), gpu_uuid=parts[1], memory_mib=parts[2]))
    if {v['gpu_uuid'] for v in values} != {expected_uuid}:
        raise ValueError('Missing exclusive actual GPU UUID evidence for this session')
    return values


async def execute_session(repo, run, data, session_file):
    from jsonschema import validate
    from mcp import Client, StdioServerParameters
    try:
        from .algorithm_device_acceptance import validate_success, validate_complete_result
    except ImportError:
        from algorithm_device_acceptance import validate_success, validate_complete_result
    manifest, manifest_checksum = load_manifest(run)
    setting = json.loads(session_file.read_text())
    cases = [c for c in manifest['cases'] if c['sample_id'] in setting['attempts']]
    session = session_file.parent
    outputs, audit_root, mcp_root = (session / n for n in ('outputs', 'tool-audit', 'mcp-audit'))
    outputs.mkdir()
    requested = 'cuda:0' if setting['device'] == 'gpu' else setting['device']
    env = {k: v for k, v in os.environ.items() if not k.startswith(('RS_TOOL_', 'RS_MCP_', 'RS_FORWARD_', 'RS_BENCHMARK_'))}
    env.update(RS_BENCHMARK_ROOT=str(repo), RS_BENCHMARK_DATA_ROOT=str(data),
               RS_BENCHMARK_OUTPUT_ROOT=str(outputs), RS_TOOL_DEVICE=requested,
               RS_TOOL_AUDIT_ROOT=str(audit_root), RS_MCP_AUDIT_ROOT=str(mcp_root),
               CUDA_VISIBLE_DEVICES='' if requested == 'cpu' else str(manifest['gpu_index']),
               CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', RS_TOOL_CPU_THREADS='4', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='')
    timeout = max(c['timeout_seconds'] for c in cases)
    params = StdioServerParameters(command=str(repo / 'mcp_server/.venv/bin/python'),
                                  args=['-B', '-u', '-m', 'rs_benchmark_mcp', '--timeout', str(timeout)],
                                  cwd=str(repo), env=env)
    async with Client(params, read_timeout_seconds=timeout + 60) as client:
        listing = {t.name: t for t in (await client.list_tools()).tools}
        registered = {t['tool_id'] for t in json.loads((repo / 'tools/registry.json').read_text())['tools']}
        if set(listing) != registered or len(listing) != 37:
            raise ValueError('Full 37-tool discovery mismatch')
        for name, tool in listing.items():
            for side, schema in [('input', tool.input_schema), ('output', tool.output_schema)]:
                if schema != json.loads((repo / f'tools/contracts/schemas/{name}.{side}.schema.json').read_text()):
                    raise ValueError('Published schema drift: ' + name + '/' + side)
        write_json(session / 'discovery.json', [t.model_dump(mode='json', by_alias=True) for t in listing.values()])
        resources = []
        for uri, filename in [('rs://catalogs/task-set', 'TaskSet.json'), ('rs://catalogs/global-element-list', 'GlobalElementList.json'),
                              ('rs://schemas/data-analysis-result', 'data-analysis-result.schema.json')]:
            content = (await client.read_resource(uri)).contents[0].text
            if content.encode() != (repo / 'resources' / filename).read_bytes():
                raise ValueError('Public resource byte drift')
            resources.append({'uri': uri, 'sha256': digest(repo / 'resources' / filename)})
        write_json(session / 'resources.json', resources)
        guide = await client.get_prompt('rs_data_analysis_guide')
        write_json(session / 'guide.json', guide.model_dump(mode='json', by_alias=True))

        async def call(tool_id, arguments, directory, inference=True):
            directory.mkdir(parents=True, exist_ok=False)
            write_json(directory / 'request.json', {'tool_id': tool_id, 'arguments': arguments, 'device_requested': requested})
            validate(arguments, listing[tool_id].input_schema)
            started = time.monotonic()
            response = await client.call_tool(tool_id, arguments, read_timeout_seconds=timeout + 60)
            elapsed = time.monotonic() - started
            write_json(directory / 'response.json', response.model_dump(mode='json', by_alias=True))
            body = response.structured_content
            if body is None:
                raise ValueError('Missing structured MCP response')
            validate(body, listing[tool_id].output_schema)
            events = matching_events(mcp_root, body, tool_id, arguments)
            write_json(directory / 'mcp-events.json', events)
            if response.is_error or body.get('status') != 'success':
                raise ValueError('MCP inner failure: ' + json.dumps(body.get('error'), ensure_ascii=False))
            runtime = None
            audit = None
            if inference:
                audit = json.loads((audit_root / (body['run_id'] + '.json')).read_text())
                write_json(directory / 'tool-audit.json', audit)
                validate_success(body, requested, [audit], outputs)
                runtime = audit['runtime']
            verification = validate_complete_result(body, outputs, expected_tool=tool_id,
                                                    expected_inputs=arguments.get('inputs'))
            gpu = sample_gpu(manifest['gpu_uuid']) if runtime and runtime['device_actual'].startswith('cuda') else []
            detail = dict(tool_id=tool_id, run_id=body['run_id'], status='success', call_seconds=elapsed,
                          runtime=runtime, gpu_observations=gpu, verification=verification,
                          response_sha256=digest(directory / 'response.json'))
            write_json(directory / 'verification.json', detail)
            return body, detail

        for case in cases:
            attempt = run / setting['attempts'][case['sample_id']]
            started = time.monotonic()
            row = dict(sample_id=case['sample_id'], package_id=case['package_id'], method_id=case['method_id'],
                       tool_id=case['tool_id'], device_requested=requested,
                       session=str(session.relative_to(run)), output_root=str(outputs.relative_to(run)),
                       inputs_sha256=manifest_checksum, calls=[])
            write_json(attempt / 'case.json', case)
            try:
                verify_assets(case, data)
                arguments = json.loads(json.dumps(case['arguments']))
                if case['method_id'] == 'damagetriage':
                    detected, detail = await call('polyworld_extract_building_polygons',
                                                  {'inputs': arguments['inputs']}, attempt / '01-detection')
                    row['calls'].append(detail)
                    prediction = next(a['path'] for a in detected['artifacts'] if a['role'] == 'predictions')
                    checked, detail = await call('shapely_validate_repair_geometries',
                        {'source': {'kind': 'result', 'path': prediction, 'image_path': case['primary_asset']}, 'repair': True},
                        attempt / '02-geometry', inference=False)
                    row['calls'].append(detail)
                    arguments['footprints'] = {'path': checked['result']['layer_path']}
                    support = confined(outputs, arguments['footprints']['path'].removeprefix('outputs/'))
                    write_json(attempt / 'derived-input.json', {'path': arguments['footprints']['path'],
                        'sha256': digest(support), 'source_tool_run_id': checked['run_id'],
                        'origin': 'model-predicted geometry; no private labels used'})
                if case['method_id'] == 'roofmaterial':
                    arguments, derived, _ = await prepare_roofmaterial_input(case, data, attempt, outputs, call, row['calls'])
                    if derived is not None:
                        row['derived_input'] = derived
                body, detail = await call(case['tool_id'], arguments, attempt / '03-target')
                row['calls'].append(detail)
                verify_assets(case, data)
                row.update(status='success', run_id=body['run_id'], runtime=detail['runtime'],
                           full_result=detail['verification'], elapsed_seconds=time.monotonic()-started)
            except Exception as error:
                import traceback
                traceback.print_exc()
                row.update(status='failed', error=f'{type(error).__name__}: {error}', elapsed_seconds=time.monotonic()-started)
            write_json(attempt / 'result.json', row)
            print(json.dumps({'sample_id': case['sample_id'], 'status': row['status'], 'error': row.get('error'),
                              'seconds': row['elapsed_seconds']}, ensure_ascii=False), flush=True)


def process_identity(pid):
    try:
        fields = (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
        return fields
    except (FileNotFoundError, ProcessLookupError):
        return None


def cleanup_processes(process, owned):
    """Stop only observed PID/birth identities, including orphaned group members."""
    signalled, killed, sampling_errors = [], [], []
    terminated = set()

    def refresh():
        # The isolated process group also finds children reparented before the
        # tree sampler could see them. Never signal an unobserved group blindly.
        if process.poll() is None:
            try:
                snapshot = process_snapshot(process.pid)
            except Exception as error:
                sampling_errors.append(f'{type(error).__name__}: {error}')
            else:
                for pid, info in snapshot.items():
                    owned.setdefault(pid, info['start'])
        for path in Path('/proc').iterdir():
            if path.name.isdigit():
                fields = process_identity(int(path.name))
                if fields and int(fields[2]) == process.pid and int(fields[3]) == process.pid:
                    owned.setdefault(int(path.name), fields[19])

    def alive():
        result = []
        for pid, birth in owned.items():
            fields = process_identity(pid)
            if fields and fields[19] == birth and fields[0] != 'Z':
                result.append(pid)
        return result

    def send(pid, sig, evidence):
        fields = process_identity(pid)
        if fields and fields[19] == owned[pid] and fields[0] != 'Z':
            try:
                os.kill(pid, sig)
                evidence.append(pid)
            except ProcessLookupError:
                pass

    deadline = time.monotonic() + CLEANUP_GRACE_SECONDS
    while True:
        refresh()
        remaining = alive()
        for pid in reversed(remaining):
            identity = (pid, owned[pid])
            if identity not in terminated:
                send(pid, signal.SIGTERM, signalled)
                terminated.add(identity)
        process.poll()
        if not remaining or time.monotonic() >= deadline:
            break
        threading.Event().wait(.05)
    # A successful wait on the immediate parent does not discharge surviving
    # backend descendants. Escalate each still-matching identity independently.
    refresh()
    for pid in reversed(alive()):
        send(pid, signal.SIGKILL, killed)
    process.wait(timeout=5)
    deadline = time.monotonic() + 5
    while alive() and time.monotonic() < deadline:
        threading.Event().wait(.01)
    return {'terminated_pids': signalled, 'killed_pids': killed, 'survivors': alive(),
            'sampling_errors': sampling_errors}


def interrupt_runner(signum, frame):
    raise KeyboardInterrupt('Runner received signal ' + str(signum))


def run_cases(repo, run, data, selected=None, resume=False):
    manifest, manifest_checksum = load_manifest(run)
    # Validate all latest evidence before allocating even the first attempt.
    latest_by_id = {c['sample_id']: validated_result(run, c, manifest_checksum) for c in manifest['cases']}
    cases = [c for c in manifest['cases'] if not selected or c['sample_id'] in selected or c['method_id'] in selected]
    if selected and not cases:
        raise ValueError('Selection does not match any frozen package')
    for case in cases:
        verify_assets(case, data)
    groups = {}
    for case in cases:
        latest = latest_by_id[case['sample_id']]
        if resume and latest and latest['status'] == 'success':
            continue
        groups.setdefault((case['method_id'], case['device']), []).append(case)
    for (method, device), group in groups.items():
        session = run / 'sessions' / (method + '-' + uuid.uuid4().hex[:12])
        session.mkdir(parents=True)
        attempts = {c['sample_id']: str(next_attempt(run/'cases'/c['sample_id']).relative_to(run)) for c in group}
        write_json(session/'session.json', dict(method=method, device=device, attempts=attempts))
        print('START', method, device, ','.join(attempts), flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), 'session', '--repo', str(repo), '--run', str(run),
                   '--data-root', str(data), '--session-file', str(session/'session.json')]
        owned, peak_rss = {}, 0
        deadline = time.monotonic() + sum(c['timeout_seconds'] for c in group) * (3 if method == 'damagetriage' else 1) + 240
        with (session/'stderr.log').open('w') as log, (session/'resources.jsonl').open('w') as resources:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            error = None
            try:
                fields = process_identity(process.pid)
                if fields:
                    owned[process.pid] = fields[19]
                while process.poll() is None:
                    snapshot = process_snapshot(process.pid)
                    for pid, value in snapshot.items():
                        owned.setdefault(pid, value['start'])
                    rss = sum(value['rss'] for value in snapshot.values()); peak_rss=max(peak_rss,rss)
                    resources.write(json.dumps({'time':time.time(), 'rss_bytes':rss, 'pids':list(snapshot)})+'\n');resources.flush()
                    if time.monotonic()>deadline:
                        break
                    time.sleep(2)
            except BaseException as caught:
                error = f'{type(caught).__name__}: {caught}'
                raise
            finally:
                cleanup = cleanup_processes(process, owned)
                for case in group:
                    result = run / attempts[case['sample_id']] / 'result.json'
                    if not result.exists():
                        write_json(result, {**{key: case[key] for key in ('sample_id', 'package_id', 'method_id', 'tool_id')},
                            'status': 'interrupted', 'session': str(session.relative_to(run)),
                            'inputs_sha256': manifest_checksum, 'exit_code': process.returncode,
                            'error': error or 'Session ended without a final case result'})
                write_json(session/'completion.json', {'exit_code': process.returncode, 'peak_tree_rss_bytes': peak_rss,
                    'tracked_process_count': len(owned), 'error': error, 'cleanup': cleanup})
                if cleanup['survivors']:
                    raise RuntimeError('Owned session processes survived cleanup: ' + str(cleanup['survivors']))
        print('END',method,process.returncode,flush=True)
        summarize(run)


def summarize(run):
    manifest, manifest_checksum = load_manifest(run)
    rows=[]
    for case in manifest['cases']:
        result=validated_result(run, case, manifest_checksum) or {'status':'pending'}
        rows.append({**result, **{k:case[k] for k in ('sample_id','package_id','tool_id','method_id','primary_asset')}})
    counts=dict(Counter(row['status'] for row in rows))
    summary={'schema_version':manifest['schema_version'],'package_count':len(rows),'status_counts':counts,
             'all_packages_passed':len(rows)==90 and counts=={'success':90},
             'successful_target_tools':sorted({r['tool_id'] for r in rows if r['status']=='success'}),'rows':rows}
    write_json(run/'summary.json',summary)
    with (run/'results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=['sample_id','package_id','primary_asset','method_id','tool_id','status','attempt','device_actual','run_id','error']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:
            values={key:row.get(key,'') for key in fields};values['device_actual']=(row.get('runtime') or {}).get('device_actual','')
            writer.writerow(values)
    print(json.dumps({'package_count':len(rows),'status_counts':counts,'successful_target_tools':len(summary['successful_target_tools'])}),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run','session','summarize'])
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--dataset-root',type=Path)
    parser.add_argument('--inventory',type=Path)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--gpu-uuid')
    parser.add_argument('--gpu-index',type=int,default=3)
    parser.add_argument('--only',action='append')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--session-file',type=Path)
    args=parser.parse_args(); repo=args.repo.resolve(); run=args.run.resolve();run.mkdir(parents=True,exist_ok=True)
    data=(args.data_root or (args.dataset_root or repo/'RS-Dataset')/'data').resolve()
    if args.command=='prepare':
        path=run/'inputs.json'
        if path.exists(): raise FileExistsError('Frozen inputs already exist; use a separate run')
        if not args.gpu_uuid: parser.error('--gpu-uuid is required for preparation')
        dataset=args.dataset_root or repo/'RS-Dataset'
        inventory=args.inventory or dataset/'maintenance/expansion-20261111/inventory-90.csv'
        write_json(path,build_manifest(dataset,inventory,repo/'tools/registry.json',gpu_uuid=args.gpu_uuid,gpu_index=args.gpu_index))
        write_json(run/'inputs.sha256.json', {'inputs_sha256': digest(path)})
        return 0
    if args.command=='session':
        asyncio.run(execute_session(repo,run,data,args.session_file.resolve())); return 0
    if args.command=='run':
        with (run/'runner.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            previous = signal.signal(signal.SIGTERM, interrupt_runner)
            try:
                run_cases(repo,run,data,args.only,args.resume)
            finally:
                signal.signal(signal.SIGTERM, previous)
    summary=summarize(run)
    return 0 if summary['all_packages_passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
