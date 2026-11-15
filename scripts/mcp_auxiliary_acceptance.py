"""Maintenance-only acceptance of seven model queries and twelve basic tools.

Run using tools/BasicOperations/.venv/bin/python for the local image readers.
All calls use the formal unified rs_benchmark_mcp service and public schemas.
Geometry fixtures are explicit pixel operation regions, never object labels.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.algorithm_device_acceptance import digest, finite, validate_complete_result, write_json


MODEL_TOOLS = (
    'p2net_list_models', 'pix2poly_list_models', 'satmae_list_models',
    'fmow_list_models', 'dpa_list_models', 'flair_list_models', 'sgg_list_models',
)
BASIC_TOOLS = (
    'rasterio_inspect_raster_metadata', 'rasterio_read_raster_window',
    'rasterio_clip_raster_aoi', 'rasterio_resample_raster_grid',
    'numpy_summarize_valid_pixels', 'pillow_render_raster_view',
    'shapely_validate_repair_geometries', 'shapely_measure_geometries',
    'shapely_analyze_spatial_relations', 'affine_transform_coordinates',
    'scipy_process_threshold_mask', 'rasterio_convert_raster_vector',
)


def auxiliary_arguments(name, results, image_reference='data/016.jpg'):
    """Build a current-schema request, resolving dependencies from real results."""
    if name in MODEL_TOOLS:
        return {}
    inputs = [{'path': image_reference}]
    frame = {'reference_path': image_reference, 'space': 'pixel', 'crs': None,
             'convention': 'continuous_pixel_xy_top_left_corner'}
    region = {'kind': 'inline', 'layer': {'schema_version': '1.0', 'frame': frame, 'features': [
        {'feature_id': 'operation-region-1', 'geometry': {'type': 'Polygon',
            'coordinates': [[[30., 30.], [180., 30.], [180., 180.], [30., 180.], [30., 30.]]]}}]}}
    if name == 'rasterio_inspect_raster_metadata':
        return {'inputs': inputs}
    if name == 'rasterio_read_raster_window':
        return {'inputs': inputs, 'window': {'x': 15, 'y': 15, 'width': 240, 'height': 240}, 'bands': [1, 2, 3]}
    if name == 'rasterio_clip_raster_aoi':
        return {'inputs': inputs, 'window': {'x': 30, 'y': 30, 'width': 150, 'height': 150}}
    if name == 'rasterio_resample_raster_grid':
        return {'inputs': [{'path': results['rasterio_clip_raster_aoi']['result']['raster']['path']}],
                'output_size': {'width': 75, 'height': 75}, 'resampling': 'nearest'}
    if name == 'numpy_summarize_valid_pixels':
        return {'inputs': [{'path': results['rasterio_resample_raster_grid']['result']['raster']['path']}],
                'quantiles': [0., 0.5, 1.]}
    if name == 'pillow_render_raster_view':
        return {'inputs': inputs, 'bands': [1, 2, 3], 'overlays': region}
    if name == 'shapely_validate_repair_geometries':
        return {'source': region, 'repair': True}
    if name in {'shapely_measure_geometries', 'shapely_analyze_spatial_relations', 'affine_transform_coordinates'}:
        source = {'kind': 'layer', 'path': results['shapely_validate_repair_geometries']['result']['layer_path']}
        if name == 'shapely_measure_geometries':
            return {'source': source}
        if name == 'shapely_analyze_spatial_relations':
            return {'source': source, 'operation': 'buffer', 'distance': 3.}
        return {'source': source, 'target_frame': frame, 'transforms': [[1., 0., 5., 0., 1., 5.]]}
    if name == 'scipy_process_threshold_mask':
        return {'inputs': [{'path': results['rasterio_read_raster_window']['result']['raster']['path']}],
                'bands': [1], 'threshold': 128., 'opening_radius_px': 1, 'closing_radius_px': 1,
                'min_component_pixels': 16}
    if name == 'rasterio_convert_raster_vector':
        return {'inputs': [{'path': results['scipy_process_threshold_mask']['result']['after']['path']}],
                'mode': 'polygonize', 'bands': [1], 'data_kind': 'mask'}
    raise ValueError(f'Unknown auxiliary tool: {name}')


def validate_call_audit(root, name, arguments, body):
    """Require one paired complete transport audit with exact request/response."""
    matches = []
    for path in Path(root).rglob('*.jsonl'):
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for end in events:
            if end.get('event') != 'returned':
                continue
            response = end.get('response', {})
            if response.get('structuredContent') != body or response.get('isError', False):
                continue
            starts = [event for event in events if event.get('event') == 'started' and
                      event.get('attempt_id') == end.get('attempt_id') and
                      event.get('params', {}).get('name') == name and
                      event.get('params', {}).get('arguments', {}) == arguments]
            if len(starts) == 1:
                matches.append({'attempt_id': end['attempt_id'], 'path': str(path),
                                'sha256': digest(path), 'events': events})
    if len(matches) != 1:
        raise ValueError('Missing unique matching completed MCP audit')
    return matches[0]


async def run_auxiliary(repo, data_root, output_root, evidence):
    from jsonschema import validate
    from mcp import Client, StdioServerParameters
    from PIL import Image

    repo, data_root, output_root, evidence = [Path(path).resolve() for path in (repo, data_root, output_root, evidence)]
    if evidence.is_relative_to(output_root) or evidence.is_relative_to(data_root):
        raise ValueError('Private evidence must be outside public data/output roots')
    evidence.mkdir(parents=True, exist_ok=False)
    output_root.mkdir(parents=True, exist_ok=True)
    if any(output_root.iterdir()):
        raise ValueError('Auxiliary acceptance requires an empty output root')
    image = data_root / '016.jpg'
    with Image.open(image) as opened:
        opened.load()
        if opened.size != (300, 300) or opened.mode != 'RGB':
            raise ValueError('Expected the real 300x300 RGB data/016.jpg input')
    frozen = {'path': 'data/016.jpg', 'sha256': digest(image), 'size_bytes': image.stat().st_size,
              'purpose': 'Real imagery; pixel geometry fixtures are explicit operation regions, not labels'}
    write_json(evidence / 'input-manifest.json', frozen)
    env = {key: value for key, value in os.environ.items() if not key.startswith(
        ('RS_FORWARD_', 'RS_BENCHMARK_', 'RS_TOOL_', 'RS_MCP_'))}
    env.update(RS_BENCHMARK_ROOT=str(repo), RS_BENCHMARK_DATA_ROOT=str(data_root),
        RS_BENCHMARK_OUTPUT_ROOT=str(output_root), RS_TOOL_DEVICE='cpu',
        RS_TOOL_AUDIT_ROOT=str(evidence / 'tool-audit'), RS_MCP_AUDIT_ROOT=str(evidence / 'mcp-audit'),
        PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    params = StdioServerParameters(command=str(repo / 'mcp_server/.venv/bin/python'),
        args=['-B', '-u', '-m', 'rs_benchmark_mcp', '--timeout', '300'], cwd=str(repo), env=env)
    names = [*MODEL_TOOLS, *BASIC_TOOLS]
    rows, results = [], {}

    def persist():
        successful = [row['tool_id'] for row in rows if row['status'] == 'success']
        summary = {'status': 'success' if len(successful) == len(names) else 'incomplete',
            'expected_calls': len(names), 'successful_calls': len(successful),
            'coverage': {'expected_tools': names, 'successful_tools': successful,
                         'missing_tools': [name for name in names if name not in successful]},
            'input': frozen, 'rows': rows,
            'scope': 'Tool execution and readable artifacts only; no model accuracy or autonomous-planning score'}
        write_json(evidence / 'summary.json', summary)
        return summary

    persist()
    async with Client(params, read_timeout_seconds=360) as client:
        listing = {tool.name: tool for tool in (await client.list_tools()).tools}
        expected = {tool['tool_id'] for tool in json.loads((repo / 'tools/registry.json').read_text())['tools']}
        if set(listing) != expected or len(listing) != 37:
            raise ValueError('Full 37-tool production discovery mismatch')
        for name, tool in listing.items():
            for side, schema in (('input', tool.input_schema), ('output', tool.output_schema)):
                if schema != json.loads((repo / f'tools/contracts/schemas/{name}.{side}.schema.json').read_text()):
                    raise ValueError(f'Published {name} {side} schema drift')
        write_json(evidence / 'discovery.json', [tool.model_dump(mode='json', by_alias=True) for tool in listing.values()])
        for uri, filename in [('rs://catalogs/task-set', 'TaskSet.json'),
                ('rs://catalogs/global-element-list', 'GlobalElementList.json'),
                ('rs://schemas/data-analysis-result', 'data-analysis-result.schema.json')]:
            resource = await client.read_resource(uri)
            if resource.contents[0].text.encode() != (repo / 'resources' / filename).read_bytes():
                raise ValueError('Public resource byte mismatch')
            write_json(evidence / 'resources' / filename, resource.model_dump(mode='json', by_alias=True))
        guide = await client.get_prompt('rs_data_analysis_guide')
        write_json(evidence / 'guide.json', guide.model_dump(mode='json', by_alias=True))
        for index, name in enumerate(names, 1):
            directory = evidence / 'calls' / f'{index:02d}-{name}'
            row = {'tool_id': name, 'status': 'running'}
            rows.append(row)
            persist()
            started = time.monotonic()
            try:
                if digest(image) != frozen['sha256']:
                    raise ValueError('Frozen input hash drift')
                arguments = auxiliary_arguments(name, results)
                write_json(directory / 'request.json', {'tool_id': name, 'arguments': arguments})
                validate(arguments, listing[name].input_schema)
                response = await client.call_tool(name, arguments, read_timeout_seconds=360)
                write_json(directory / 'response.json', response.model_dump(mode='json', by_alias=True))
                body = response.structured_content
                validate(body, listing[name].output_schema)
                finite(body)
                if response.is_error or body.get('status') != 'success' or body.get('tool_id') != name:
                    raise ValueError(f'Inner tool failed: {body.get("error")}')
                audit = validate_call_audit(evidence / 'mcp-audit', name, arguments, body)
                write_json(directory / 'mcp-audit.json', audit)
                if name in BASIC_TOOLS:
                    verification = validate_complete_result(body, output_root,
                        expected_tool=name, expected_inputs=arguments.get('inputs', []))
                    audits = [json.loads(path.read_text()) for path in (evidence / 'tool-audit').glob('*.json')]
                    matching = [entry for entry in audits if entry.get('run_id') == body['run_id']]
                    if len(matching) != 1 or matching[0].get('runtime', {}).get('device_actual') != 'cpu':
                        raise ValueError('Missing BasicOperations actual CPU audit')
                    write_json(directory / 'tool-audit.json', matching)
                    row['verification'] = verification
                else:
                    result = body.get('result', {})
                    model = result.get('model')
                    models = result.get('models') or ([model] if model else [])
                    if result.get('kind') != 'model_catalog' or not models:
                        raise ValueError('Empty model catalogue')
                    row['model_catalog'] = result
                results[name] = body
                row.update(status='success', run_id=body['run_id'], audit_path=audit['path'])
            except Exception as error:
                row.update(status='failed', error=f'{type(error).__name__}: {error}')
            row['elapsed_seconds'] = time.monotonic() - started
            write_json(directory / 'result.json', row)
            persist()
            print(json.dumps({'tool_id': name, 'status': row['status'], 'error': row.get('error')}), flush=True)
    return persist()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--evidence', required=True, type=Path)
    args = parser.parse_args(argv)
    summary = asyncio.run(run_auxiliary(args.repo, args.data_root, args.output_root, args.evidence))
    return 0 if summary['status'] == 'success' else 1


if __name__ == '__main__':
    raise SystemExit(main())
