"""The fixed public v4 vocabulary, confined assets and private deployment evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from p2net_tool import classify_ships, list_models
from p2net_tool import inference
from test_contract import FakeRunner


class PublicContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'data').mkdir()
        self.env = patch.dict('os.environ', {
            'RS_BENCHMARK_DATA_ROOT': str(self.root / 'data'),
            'RS_BENCHMARK_OUTPUT_ROOT': str(self.root / 'results'),
            'RS_TOOL_AUDIT_ROOT': str(self.root / 'audit'), 'RS_TOOL_DEVICE': 'cpu'})
        self.env.start()
        self.addCleanup(self.env.stop)
        inference._cached_runner = None
        self.addCleanup(setattr, inference, '_cached_runner', None)
        Image.new('RGB', (40, 40), 'white').save(self.root / 'data/custom.png')

    def test_catalog_is_complete_fixed_and_rejects_removed_parameters(self):
        result = list_models()
        self.assertEqual(result['schema_version'], '4.0')
        model = result['result']['model']
        self.assertEqual(model['model_id'], 'p2net-ship-set-b-base-v1')
        self.assertEqual(len(model['classes']), 42)
        self.assertEqual(model['classes'][0], 'Nimitz-class_aircraft_carrier')
        for key in ('model_id', 'include_labels', 'offset', 'limit', 'response_format'):
            self.assertEqual(list_models(**{key: 1})['error']['code'], 'INVALID_INPUT')
        for key in ('device', 'output_dir', 'preview_limit', 'batch_size', 'model_id'):
            response = classify_ships(inputs=[{'path': 'data/custom.png'}], **{key: 1})
            self.assertEqual(response['error']['code'], 'INVALID_INPUT')

    def test_relative_input_full_artifact_preview_and_private_audit(self):
        with patch.object(inference, 'ModelRunner', FakeRunner), patch.dict('os.environ', {'RS_TOOL_PREVIEW_LIMIT': '0'}):
            result = classify_ships(inputs=[{'path':'data/custom.png','object_id':'ship-a'}])
        self.assertEqual(result['status'], 'success', result['error'])
        self.assertEqual(result['result']['total_count'], 1)
        self.assertEqual(result['result']['predictions'], [])
        path = self.root / 'results' / result['artifacts'][0]['path'].removeprefix('outputs/')
        complete = json.loads(path.read_text())
        self.assertEqual(complete['result']['predictions'][0]['object_id'], 'ship-a')
        self.assertNotIn(str(self.root), json.dumps(complete))
        self.assertNotIn('model', complete)
        self.assertNotIn('runtime', complete)
        audit = json.loads((self.root / 'audit' / (result['run_id'] + '.json')).read_text())
        self.assertEqual(audit['runtime']['device_actual'], 'cpu')
        self.assertTrue(audit['model']['checkpoint_asset'].startswith('repo/'))
        self.assertEqual(json.loads((path.parent/'status.json').read_text())['status'], 'success')

    def test_non_rgb_modes_are_explicit_errors(self):
        for mode in ('L', 'RGBA', 'I;16'):
            Image.new(mode, (20,20)).save(self.root / 'data/bad.tif')
            result=classify_ships(inputs=[{'path':'data/bad.tif'}])
            self.assertEqual(result['error']['code'], 'INVALID_INPUT')

    def test_missing_and_private_assets_are_rejected_before_execution(self):
        for path, code in [('data/missing.png', 'ASSET_NOT_FOUND'), ('repo/README.md', 'INVALID_INPUT')]:
            result=classify_ships(inputs=[{'path':path}])
            self.assertEqual(result['error']['code'], code)
        self.assertFalse((self.root/'results').exists())

    def test_configuration_error_is_structured(self):
        with patch.dict('os.environ', {'RS_BENCHMARK_CONFIG': str(self.root / 'missing.toml')}):
            result = list_models()
        self.assertEqual(result['error']['code'], 'CONFIGURATION_ERROR')
        self.assertNotIn(str(self.root), json.dumps(result))

    def test_prediction_names_follow_published_vocabulary(self):
        model = list_models()['result']['model']
        with patch.object(inference, 'ModelRunner', FakeRunner):
            response = classify_ships(inputs=[{'path': 'data/custom.png'}], top_k=2)
        self.assertEqual(response['status'], 'success', response['error'])
        prediction = response['result']['predictions'][0]
        for row in [prediction, *prediction['top_k']]:
            self.assertEqual(row['class_name'], model['classes'][row['class_index']])
        serialized = json.dumps(model).lower() + ''.join(p.read_text().lower() for p in (self.root/'results').rglob('*.json'))
        for forbidden in ('fgsc', 'fair1m', 'training_source', 'ppnet_', '001.nimitz'):
            self.assertNotIn(forbidden, serialized)
