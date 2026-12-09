"""Auxiliary acceptance uses current public schemas and actual derived references."""
import json
import tempfile
import unittest
from pathlib import Path


class AuxiliaryAcceptanceTests(unittest.TestCase):
    def module(self):
        from scripts import mcp_auxiliary_acceptance
        return mcp_auxiliary_acceptance

    def results(self):
        return {
            'rasterio_read_raster_window': {'result': {'raster': {'path': 'outputs/actual/window.tif'}}},
            'rasterio_clip_raster_aoi': {'result': {'raster': {'path': 'outputs/actual/clip.tif'}}},
            'rasterio_resample_raster_grid': {'result': {'raster': {'path': 'outputs/actual/resample.tif'}}},
            'shapely_validate_repair_geometries': {'result': {'layer_path': 'outputs/actual/layer.json'}},
            'scipy_process_threshold_mask': {'result': {'after': {'path': 'outputs/actual/mask.tif'}}},
        }

    def test_fifteen_distinct_calls_use_current_public_input_schemas(self):
        module = self.module()
        from jsonschema import validate
        repo = Path(__file__).resolve().parents[2]
        names = [*module.MODEL_TOOLS, *module.BASIC_TOOLS]
        self.assertEqual(len(names), 15)
        self.assertEqual(len(set(names)), 15)
        for name in names:
            with self.subTest(name=name):
                arguments = module.auxiliary_arguments(name, self.results())
                schema = json.loads((repo / f'tools/contracts/schemas/{name}.input.schema.json').read_text())
                validate(arguments, schema)
                self.assertFalse({'device', 'output_dir', 'preview_limit'} & arguments.keys())

    def test_downstream_arguments_preserve_actual_upstream_references(self):
        module = self.module()
        arguments = module.auxiliary_arguments('rasterio_resample_raster_grid', self.results())
        self.assertEqual(arguments['inputs'][0]['path'], 'outputs/actual/clip.tif')
        arguments = module.auxiliary_arguments('shapely_measure_geometries', self.results())
        self.assertEqual(arguments['source']['path'], 'outputs/actual/layer.json')
        arguments = module.auxiliary_arguments('rasterio_convert_raster_vector', self.results())
        self.assertEqual(arguments['inputs'][0]['path'], 'outputs/actual/mask.tif')
        geometry = module.auxiliary_arguments('shapely_validate_repair_geometries', {})['source']['layer']
        self.assertEqual(geometry['frame']['reference_path'], 'data/016.jpg')
        self.assertIsNone(geometry['frame']['crs'])
        self.assertTrue(all(feature['feature_id'].startswith('operation-region-') for feature in geometry['features']))

    def test_registry_alignment_for_auxiliary_and_model_discovery_tools(self):
        module = self.module()
        repo = Path(__file__).resolve().parents[2]
        registry = json.loads((repo / 'tools/registry.json').read_text())
        basic = {t['tool_id'] for t in registry['tools'] if t['category'] == 'basic'}
        discovery = {t['tool_id'] for t in registry['tools'] if t.get('role') == 'model_discovery'}
        self.assertEqual(set(module.BASIC_TOOLS), basic)
        self.assertEqual(set(module.MODEL_TOOLS), discovery)
