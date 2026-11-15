"""Freeze native packages without weakening identity, source, or attempt checks."""
import csv
import asyncio
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

try:
    from PIL import Image, PngImagePlugin
except ImportError:
    Image = PngImagePlugin = None

from scripts.dataset_tool_acceptance import build_manifest, latest_result, next_attempt
from scripts import dataset_tool_acceptance as acceptance
from scripts.algorithm_device_acceptance import validate_complete_result


def save_call_evidence(attempt, session, stage, tool_id, arguments, *, run_id, requested='cpu',
                       inference=True, result=None, artifacts=None):
    """Build real committed JSON/transport/audit files, without executing a model."""
    outputs = session / 'outputs'; directory = attempt / stage
    body = {'run_id': run_id, 'tool_id': tool_id, 'status': 'success', 'error': None,
            'inputs': [{key: item[key] for key in ('path', 'object_id') if key in item}
                       for item in arguments.get('inputs', [])], 'artifacts': list(artifacts or []),
            'result': result or {'kind': 'classification', 'total_count': 1, 'returned_count': 1,
                'preview_truncated': False, 'predictions': [dict(arguments['inputs'][0], class_index=0, confidence=1.)]}}
    committed = outputs / run_id
    acceptance.write_json(committed / 'predictions.json', body)
    predictions = committed / 'predictions.json'
    body['artifacts'] = [{'role': 'predictions', 'path': f'outputs/{run_id}/predictions.json',
        'sha256': acceptance.digest(predictions), 'size_bytes': predictions.stat().st_size,
        'media_type': 'application/json'}, *body['artifacts']]
    acceptance.write_json(committed / 'summary.json', body)
    acceptance.write_json(committed / 'status.json', {'status': 'success', 'run_id': run_id})
    acceptance.write_json(directory / 'request.json', {'tool_id': tool_id, 'arguments': arguments, 'device_requested': requested})
    response = {'isError': False, 'structuredContent': body}
    acceptance.write_json(directory / 'response.json', response)
    events = [{'event': 'started', 'attempt_id': run_id, 'params': {'name': tool_id, 'arguments': arguments}},
              {'event': 'returned', 'attempt_id': run_id, 'response': response}]
    acceptance.write_json(directory / 'mcp-events.json', events)
    audit_dir = session / 'mcp-audit'; audit_dir.mkdir(parents=True, exist_ok=True)
    with (audit_dir / 'events.jsonl').open('a') as stream:
        stream.writelines(json.dumps(event) + '\n' for event in events)
    runtime = {'device_requested': requested, 'device_actual': 'cpu', 'model_loads': 1 if inference else 0}
    private = {'run_id': run_id, 'runtime': runtime,
               'model': {'model_id': arguments.get('model_id', 'fixture-model'), 'available': True}}
    acceptance.write_json(session / 'tool-audit' / f'{run_id}.json', private)
    if inference: acceptance.write_json(directory / 'tool-audit.json', private)
    detail = {'tool_id': tool_id, 'run_id': run_id, 'status': 'success', 'call_seconds': 0.,
              'runtime': runtime if inference else None, 'gpu_observations': [],
              'verification': validate_complete_result(body, outputs, expected_tool=tool_id,
                                                       expected_inputs=arguments.get('inputs')),
              'response_sha256': acceptance.digest(directory / 'response.json')}
    acceptance.write_json(directory / 'verification.json', detail)
    return body, detail


class DatasetAcceptanceTests(unittest.TestCase):
    def fixture(self, root, *, method='satmae', timestamp='2020-02-03T04:05:06Z'):
        if Image is None:
            self.skipTest('Pillow unavailable in this test runtime')
        data = root / 'data'
        data.mkdir()
        info = PngImagePlugin.PngInfo()
        if timestamp:
            info.add_text('acquisition_time', timestamp)
        Image.new('RGB', (8, 8), (20, 30, 40)).save(data / '036.png', pnginfo=info)
        packages = {'schema_version': 'rs-packages/1.0', 'packages': [
            {'package_id': 'pkg-a', 'primary_asset': '036.png', 'companion_assets': []}]}
        (data / 'packages.json').write_text(json.dumps(packages))
        path = data / '036.png'
        row = dict(sample_id='036', package_id='pkg-a', primary_asset='data/036.png',
                   method_id=method, tool_id='satmae_classify_scene', source_reference='source/scene.png',
                   split='test', sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=str(path.stat().st_size))
        inventory = root / 'inventory.csv'
        with inventory.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
        registry = root / 'registry.json'
        registry.write_text(json.dumps({'tools': [{'tool_id': row['tool_id'], 'method_id': method,
                                                  'role': 'inference', 'runtime_id': method}]}))
        return inventory, registry, row

    def build(self, root, inventory, registry, count=1):
        return build_manifest(root, inventory, registry, expected_count=count, gpu_uuid='GPU-test', gpu_index=3)

    def test_freezes_package_identity_hash_and_real_timestamp_for_satmae(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); inventory, registry, row = self.fixture(root)
            result = self.build(root, inventory, registry)
            case = result['cases'][0]
            self.assertEqual(case['package_id'], 'pkg-a')
            self.assertEqual(case['arguments']['inputs'][0]['timestamp'], '2020-02-03T04')
            self.assertEqual(case['device'], 'auto')
            self.assertEqual(case['arguments']['model_id'], 'satmae-fmow-rgb-v1')
            self.assertEqual(case['assets'][0]['sha256'], row['sha256'])

    def test_declared_package_count_must_match_inventory_and_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); inventory,registry,_=self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'count'):
                self.build(root,inventory,registry,count=90)

    def test_native_hash_drift_is_rejected_before_running(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); inventory,registry,_=self.fixture(root)
            (root/'data/036.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash|size'):
                self.build(root,inventory,registry)

    def test_duplicate_package_binding_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); inventory,registry,row=self.fixture(root)
            with inventory.open('a',newline='') as stream:
                csv.DictWriter(stream,fieldnames=list(row)).writerow(row)
            with self.assertRaisesRegex(ValueError, 'duplicate|count'):
                self.build(root,inventory,registry,count=2)

    def test_missing_time_is_not_synthesized(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); inventory,registry,_=self.fixture(root,timestamp=None)
            case=self.build(root,inventory,registry)['cases'][0]
            self.assertNotIn('timestamp',case['arguments']['inputs'][0])
            self.assertEqual(case['arguments']['model_id'],'satmae-fmow-rgb-v1')

    def test_wrong_tool_mapping_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); inventory,registry,_=self.fixture(root)
            registry.write_text(json.dumps({'tools':[{'tool_id':'satmae_classify_scene','method_id':'different'}]}))
            with self.assertRaisesRegex(ValueError, 'mapping'):
                self.build(root,inventory,registry)

    def test_companion_cannot_escape_data_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); inventory,registry,_=self.fixture(root)
            p=root/'data/packages.json'; body=json.loads(p.read_text())
            body['packages'][0]['companion_assets']=['../inventory.csv'];p.write_text(json.dumps(body))
            with self.assertRaisesRegex(ValueError, 'relative|escape'):
                self.build(root,inventory,registry)

    def test_latest_interrupted_attempt_cannot_fall_back_to_old_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); a=root/'attempt-01';a.mkdir()
            (a/'result.json').write_text('{"status":"success"}')
            (root/'attempt-02').mkdir()
            self.assertEqual(latest_result(root)['status'],'interrupted')
            self.assertEqual(next_attempt(root).name,'attempt-03')

    def completed_run(self, root, count=90):
        cases = [dict(sample_id=f'{i:03d}', package_id=f'pkg-{i}', method_id='satmae',
                      tool_id='satmae_classify_scene', primary_asset=f'data/{i:03d}.png',
                      arguments={'inputs': [{'path': f'data/{i:03d}.png', 'object_id': f'observation-{i:03d}',
                                             'timestamp': '2005-11-17T05'}],
                                 'model_id': 'satmae-fmow-rgb-v1'},
                      assets=[], device='auto', timeout_seconds=1)
                 for i in range(1, count + 1)]
        manifest = dict(schema_version='rs-native-tool-acceptance/1.0', package_count=count,
                        gpu_uuid='GPU-test', gpu_index=3, cases=cases)
        acceptance.write_json(root / 'inputs.json', manifest)
        checksum = hashlib.sha256((root / 'inputs.json').read_bytes()).hexdigest()
        attempts = {case['sample_id']: f"cases/{case['sample_id']}/attempt-01" for case in cases}
        acceptance.write_json(root / 'sessions/test/session.json',
                              dict(method='satmae', device='auto', attempts=attempts))
        for case in cases:
            attempt = root / attempts[case['sample_id']]
            acceptance.write_json(attempt / 'case.json', case)
            body, detail = save_call_evidence(attempt, root / 'sessions/test', '03-target', case['tool_id'],
                case['arguments'], run_id=f"run-{case['sample_id']}", requested='auto')
            acceptance.write_json(attempt / 'result.json',
                {**{key: case[key] for key in ('sample_id', 'package_id', 'method_id', 'tool_id')},
                 'status': 'success', 'inputs_sha256': checksum, 'session': 'sessions/test',
                 'device_requested': 'auto', 'run_id': body['run_id'], 'output_root': 'sessions/test/outputs',
                 'runtime': detail['runtime'], 'full_result': detail['verification'], 'calls': [detail]})
        return manifest

    def test_saved_target_evidence_is_required_before_counting_or_skipping(self):
        for mutation in ('response', 'stage-audit', 'session-audit', 'private-audit', 'artifact-delete',
                         'artifact-corrupt', 'run-id', 'runtime', 'verification', 'call-runtime', 'output-root'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); manifest = self.completed_run(root, count=1)
                case = manifest['cases'][0]; attempt = root / 'cases/001/attempt-01'
                result_path = attempt / 'result.json'; row = json.loads(result_path.read_text())
                if mutation == 'response': (attempt / '03-target/response.json').unlink()
                elif mutation == 'stage-audit': (attempt / '03-target/mcp-events.json').unlink()
                elif mutation == 'session-audit': (root / 'sessions/test/mcp-audit/events.jsonl').unlink()
                elif mutation == 'private-audit': (root / 'sessions/test/tool-audit/run-001.json').unlink()
                elif mutation == 'artifact-delete': (root / 'sessions/test/outputs/run-001/predictions.json').unlink()
                elif mutation == 'artifact-corrupt': (root / 'sessions/test/outputs/run-001/predictions.json').write_text('{}')
                elif mutation == 'run-id': row['run_id'] = 'unrelated-run'
                elif mutation == 'runtime': row['runtime']['device_actual'] = 'cuda:0'
                elif mutation == 'verification': row['full_result']['total_count'] = 99
                elif mutation == 'call-runtime': row['calls'][0]['runtime']['model_loads'] = 0
                elif mutation == 'output-root': row['output_root'] = 'sessions/foreign/outputs'
                acceptance.write_json(result_path, row)
                for action in (lambda: acceptance.summarize(root),
                               lambda: acceptance.run_cases(root, root, root, resume=True)):
                    with self.assertRaises((ValueError, OSError)): action()
                self.assertFalse((root / 'cases/001/attempt-02').exists())

    def damage_run(self, root):
        manifest = self.completed_run(root, count=1); case = manifest['cases'][0]
        case.update(method_id='damagetriage', tool_id='damagetriage_classify_buildings', device='cpu')
        case['arguments'].pop('model_id')
        case['arguments']['inputs'][0].pop('timestamp')
        acceptance.write_json(root / 'inputs.json', manifest)
        attempt, session = root / 'cases/001/attempt-01', root / 'sessions/test'
        acceptance.write_json(attempt / 'case.json', case)
        acceptance.write_json(session / 'session.json',
            {'method': 'damagetriage', 'device': 'cpu', 'attempts': {'001': 'cases/001/attempt-01'}})
        detected, detection = save_call_evidence(attempt, session, '01-detection', 'polyworld_extract_building_polygons',
            {'inputs': case['arguments']['inputs']}, run_id='detection-run',
            result={'kind': 'building_polygons', 'total_count': 1, 'returned_count': 1,
                    'preview_truncated': False, 'instances': [{'object_id': 'building-1'}]})
        prediction = next(a['path'] for a in detected['artifacts'] if a['role'] == 'predictions')
        layer = session / 'outputs/repair-run/layer.json'
        acceptance.write_json(layer, {'schema_version': '1.0',
            'frame': {'space': 'pixel', 'reference_path': case['primary_asset']},
            'features': [{'feature_id': 'building-1', 'geometry': {'type': 'Polygon',
                          'coordinates': [[[0., 0.], [2., 0.], [2., 2.], [0., 0.]]]}}]})
        support = {'role': 'layer', 'path': 'outputs/repair-run/layer.json', 'media_type': 'application/json',
                   'sha256': acceptance.digest(layer), 'size_bytes': layer.stat().st_size}
        _, geometry = save_call_evidence(attempt, session, '02-geometry', 'shapely_validate_repair_geometries',
            {'source': {'kind': 'result', 'path': prediction, 'image_path': case['primary_asset']}, 'repair': True},
            run_id='repair-run', inference=False, artifacts=[support],
            result={'kind': 'validated_geometry', 'layer_path': support['path']})
        derived = {'path': support['path'], 'sha256': support['sha256'], 'source_tool_run_id': 'repair-run',
                   'origin': 'model-predicted geometry; no private labels used'}
        acceptance.write_json(attempt / 'derived-input.json', derived)
        arguments = {**case['arguments'], 'footprints': {'path': support['path']}}
        _, target = save_call_evidence(attempt, session, '03-target', case['tool_id'], arguments,
            run_id='damage-target', result={'kind': 'building_classifications', 'total_count': 1, 'returned_count': 1,
                'preview_truncated': False, 'scored_count': 1, 'skipped_count': 0,
                'footprints': {'total_features': 1}, 'buildings': [{'object_id': 'building-1', 'status': 'scored'}]})
        row = {key: case[key] for key in ('sample_id', 'package_id', 'method_id', 'tool_id')}
        checksum = acceptance.digest(root / 'inputs.json')
        row.update(status='success', inputs_sha256=checksum, session='sessions/test', output_root='sessions/test/outputs',
                   device_requested='cpu', run_id='damage-target', runtime=target['runtime'],
                   full_result=target['verification'], calls=[detection, geometry, target])
        acceptance.write_json(attempt / 'result.json', row)
        return case, attempt, checksum

    def test_complete_damage_producer_chain_is_reopened(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); case, _, checksum = self.damage_run(root)
            self.assertEqual(acceptance.validated_result(root, case, checksum)['status'], 'success')

    def test_damage_support_stub_or_foreign_producer_cannot_count_as_success(self):
        for mutation in ('missing-producer', 'foreign-prediction', 'support-hash', 'support-run', 'support-artifact'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); case, attempt, checksum = self.damage_run(root)
                if mutation == 'missing-producer': (attempt / '01-detection/response.json').unlink()
                elif mutation == 'foreign-prediction':
                    path = attempt / '02-geometry/request.json'; request = json.loads(path.read_text())
                    request['arguments']['source']['path'] = 'outputs/foreign/predictions.json'
                    acceptance.write_json(path, request)
                elif mutation == 'support-artifact':
                    (root / 'sessions/test/outputs/repair-run/layer.json').write_text('{}')
                else:
                    path = attempt / 'derived-input.json'; derived = json.loads(path.read_text())
                    derived['sha256' if mutation == 'support-hash' else 'source_tool_run_id'] = 'foreign'
                    acceptance.write_json(path, derived)
                with self.assertRaises((ValueError, OSError)): acceptance.validated_result(root, case, checksum)

    def test_final_audit_requires_every_changed_implementation_source(self):
        sources = [
            'scripts/dataset_tool_acceptance.py', 'scripts/algorithm_device_acceptance.py', 'scripts/mcp_auxiliary_acceptance.py',
            'tools/SpecialAnalysis/SAMRoad/samroad_tool/runtime.py',
            *[f'tools/SpecialAnalysis/DamageTriage/damagetriage_tool/{name}.py' for name in ('api', 'contracts', 'runtime')],
            *[f'tools/GeneralPerception/SatMAE/satmae_tool/{name}.py' for name in ('api', 'device', 'runtime')]]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in sources:
                path = root / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('# fixture\n')
            self.assertEqual({str(p.relative_to(root)) for p in acceptance.mandatory_implementation_paths(root)}, set(sources))
            for relative in sources:
                path = root / relative; path.unlink()
                with self.subTest(missing=relative), self.assertRaisesRegex(FileNotFoundError, 'mandatory'):
                    acceptance.mandatory_implementation_paths(root)
                path.write_text('# fixture\n')

    def test_unchanged_legacy_session_and_bound_90_results_still_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.completed_run(root)
            self.assertTrue(acceptance.summarize(root)['all_packages_passed'])
            acceptance.run_cases(root, root, root, resume=True)
            self.assertFalse((root / 'cases/001/attempt-02').exists())

    def test_summary_and_resume_reject_wrong_digest_and_copied_case(self):
        for change in ('digest', 'copied-result', 'package', 'method', 'tool', 'primary', 'case', 'request'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); self.completed_run(root)
                attempt = root / 'cases/002/attempt-01'
                result_path = attempt / 'result.json'
                result = json.loads(result_path.read_text())
                if change == 'digest': result['inputs_sha256'] = 'wrong-hash'
                elif change == 'copied-result':
                    result = json.loads((root / 'cases/001/attempt-01/result.json').read_text())
                elif change in ('package', 'method', 'tool'): result[change + '_id'] = 'wrong'
                elif change == 'primary': result['primary_asset'] = 'data/wrong.png'
                elif change == 'case':
                    case = json.loads((attempt / 'case.json').read_text()); case['arguments']['model_id'] = 'wrong'
                    acceptance.write_json(attempt / 'case.json', case)
                elif change == 'request':
                    request = json.loads((attempt / '03-target/request.json').read_text())
                    request['arguments']['inputs'][0]['path'] = 'data/001.png'
                    acceptance.write_json(attempt / '03-target/request.json', request)
                acceptance.write_json(result_path, result)
                for action in (lambda: acceptance.summarize(root),
                               lambda: acceptance.run_cases(root, root, root, resume=True)):
                    with self.assertRaisesRegex(ValueError, 'identity|digest|manifest|evidence'):
                        action()
                self.assertFalse((root / 'cases/001/attempt-02').exists())

    def test_changed_manifest_arguments_and_duplicate_case_ids_are_rejected(self):
        for change in ('arguments', 'duplicate'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); manifest = self.completed_run(root)
                if change == 'arguments': manifest['cases'][0]['arguments']['model_id'] = 'changed'
                else: manifest['cases'][1]['sample_id'] = '001'
                acceptance.write_json(root / 'inputs.json', manifest)
                with self.assertRaisesRegex(ValueError, 'manifest|duplicate|digest'):
                    acceptance.summarize(root)
                with self.assertRaisesRegex(ValueError, 'manifest|duplicate|digest'):
                    acceptance.run_cases(root, root, root, resume=True)

    def test_failed_and_newer_interrupted_rows_preserve_latest_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.completed_run(root, count=2)
            path = root / 'cases/001/attempt-01/result.json'
            row = json.loads(path.read_text()); row.update(status='failed', error='original failure')
            acceptance.write_json(path, row)
            (root / 'cases/002/attempt-02').mkdir()
            summary = acceptance.summarize(root)
            self.assertEqual(summary['status_counts'], {'failed': 1, 'interrupted': 1})
            self.assertEqual(summary['rows'][0]['error'], 'original failure')
            self.assertEqual(json.loads(path.read_text()), row)

    def test_optional_preparation_seal_rejects_manifest_drift_without_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifest = self.completed_run(root, count=1)
            acceptance.write_json(root / 'inputs.sha256.json',
                {'inputs_sha256': hashlib.sha256((root / 'inputs.json').read_bytes()).hexdigest()})
            manifest['cases'][0]['arguments']['model_id'] = 'changed'
            acceptance.write_json(root / 'inputs.json', manifest)
            (root / 'cases/001/attempt-01/result.json').unlink()
            with patch.object(acceptance.subprocess, 'Popen', side_effect=AssertionError('must reject before execution')):
                with self.assertRaisesRegex(ValueError, 'manifest|digest|seal'):
                    acceptance.run_cases(root, root, root, resume=True)

    def test_legacy_manifest_cannot_hide_binding_by_renaming_all_case_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); manifest = self.completed_run(root, count=1)
            manifest['cases'][0]['sample_id'] = 'different'
            acceptance.write_json(root / 'inputs.json', manifest)
            with self.assertRaisesRegex(ValueError, 'manifest|digest'):
                acceptance.summarize(root)

    def test_numeric_newer_attempt_never_falls_back_to_attempt_99(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            acceptance.write_json(root / 'attempt-99/result.json', {'status': 'success'})
            (root / 'attempt-100').mkdir()
            self.assertEqual(latest_result(root)['status'], 'interrupted')
            self.assertEqual(next_attempt(root).name, 'attempt-101')

    @staticmethod
    def process_alive(pid):
        try:
            return (Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
        except FileNotFoundError:
            return False

    def test_interrupt_and_sampling_error_reap_owned_child_and_record_evidence(self):
        for exception in (KeyboardInterrupt, RuntimeError):
            with self.subTest(exception=exception.__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); self.completed_run(root, count=1)
                child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
                unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
                snapshot = acceptance.process_snapshot(child.pid)
                # An observed PID must still have its recorded birth identity at signal time.
                snapshot[unrelated.pid] = {'start': 'wrong-birth', 'rss': 0}
                try:
                    with patch.object(acceptance.subprocess, 'Popen', return_value=child), \
                         patch.object(acceptance, 'process_snapshot', return_value=snapshot), \
                         patch.object(acceptance.time, 'sleep', side_effect=exception('injected interruption')):
                        with self.assertRaises(exception):
                            acceptance.run_cases(root, root, root)
                    self.assertIsNotNone(child.poll(), 'owned child must be reaped before the error escapes')
                    self.assertIsNone(unrelated.poll(), 'unrelated session must remain running')
                    row = json.loads((root / 'cases/001/attempt-02/result.json').read_text())
                    self.assertEqual(row['status'], 'interrupted')
                    completion = next((root / 'sessions').glob('satmae-*/completion.json'))
                    self.assertEqual(json.loads(completion.read_text())['cleanup']['survivors'], [])
                finally:
                    for process in (child, unrelated):
                        if process.poll() is None: process.kill()
                        process.wait(timeout=5)

    def test_cleanup_escalates_owned_descendant_after_parent_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.completed_run(root, count=1)
            pidfile = root / 'descendant.pid'
            code = ('import os,signal,time; pid=os.fork(); '
                    f'open({str(pidfile)!r},"w").write(str(pid)) if pid else None; '
                    'signal.signal(signal.SIGTERM,signal.SIG_DFL if pid else signal.SIG_IGN); time.sleep(30)')
            child = subprocess.Popen([sys.executable, '-c', code], start_new_session=True)
            descendant = None
            try:
                deadline = time.monotonic() + 5
                while not pidfile.exists() and time.monotonic() < deadline: time.sleep(.01)
                descendant = int(pidfile.read_text())
                with patch.object(acceptance.subprocess, 'Popen', return_value=child), \
                     patch.object(acceptance.time, 'sleep', side_effect=KeyboardInterrupt), \
                     patch.object(acceptance, 'CLEANUP_GRACE_SECONDS', .05, create=True):
                    with self.assertRaises(KeyboardInterrupt): acceptance.run_cases(root, root, root)
                self.assertIsNotNone(child.poll())
                self.assertFalse(self.process_alive(descendant), 'TERM-ignoring descendant must be killed too')
            finally:
                if child.poll() is None: child.kill()
                child.wait(timeout=5)
                if descendant and self.process_alive(descendant): os.kill(descendant, signal.SIGKILL)

    def test_sampler_failure_cannot_prevent_child_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.completed_run(root, count=1)
            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
            try:
                with patch.object(acceptance.subprocess, 'Popen', return_value=child), \
                     patch.object(acceptance, 'process_snapshot', side_effect=OSError('sampler unavailable')):
                    with self.assertRaises(OSError): acceptance.run_cases(root, root, root)
                self.assertIsNotNone(child.poll(), 'cleanup must not depend on the failing sampler')
                row = json.loads((root / 'cases/001/attempt-02/result.json').read_text())
                self.assertEqual(row['status'], 'interrupted')
                self.assertIn('sampler unavailable', row['error'])
            finally:
                if child.poll() is None: child.kill()
                child.wait(timeout=5)

    def test_sigterm_cli_finalizes_cleanup_before_unlocking(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.completed_run(root, count=1)
            # Run signal delivery in a disposable harness so a missing handler
            # cannot terminate the test runner. Replace only the model process.
            harness = '''import os, signal, subprocess, sys
from pathlib import Path
from scripts import dataset_tool_acceptance as acceptance
root = Path(sys.argv[1])
real_popen = subprocess.Popen
def start(*args, **kwargs):
    child = real_popen([sys.executable, '-c', 'import time; time.sleep(30)'], **kwargs)
    (root / 'child.pid').write_text(str(child.pid))
    return child
acceptance.subprocess.Popen = start
acceptance.time.sleep = lambda seconds: os.kill(os.getpid(), signal.SIGTERM)
sys.argv = ['acceptance', 'run', '--repo', str(root), '--run', str(root), '--data-root', str(root)]
acceptance.main()
'''
            child_pid = None
            try:
                result = subprocess.run([sys.executable, '-c', harness, str(root)], capture_output=True, timeout=10)
                child_pid = int((root / 'child.pid').read_text())
                self.assertTrue((root / 'cases/001/attempt-02/result.json').exists(),
                                f'SIGTERM must finalize the case: {result.stderr.decode()}')
                self.assertFalse(self.process_alive(child_pid))
                completion = next((root / 'sessions').glob('satmae-*/completion.json'))
                self.assertEqual(json.loads(completion.read_text())['cleanup']['survivors'], [])
            finally:
                if child_pid is None and (root / 'child.pid').exists(): child_pid = int((root / 'child.pid').read_text())
                if child_pid and self.process_alive(child_pid): os.kill(child_pid, signal.SIGKILL)


class RoofMaterialPreparationTests(unittest.TestCase):
    def test_largest_valid_square_handles_full_empty_irregular_and_tied_masks(self):
        select = getattr(acceptance, 'largest_valid_square', None)
        self.assertTrue(callable(select), 'runner needs deterministic native-mask square selection')
        for mask, expected in [
            ([[True] * 4 for _ in range(3)], {'x': 0, 'y': 0, 'width': 3, 'height': 3}),
            ([[False, True, True], [True, True, True], [True, True, False]],
             {'x': 1, 'y': 0, 'width': 2, 'height': 2}),
            ([[True, True, False, True, True], [True, True, False, True, True]],
             {'x': 0, 'y': 0, 'width': 2, 'height': 2}),
        ]:
            with self.subTest(mask=mask): self.assertEqual(select(mask), expected)
        with self.assertRaisesRegex(ValueError, 'valid|observed'): select([[False, False], [False, False]])

    def raster_dependencies(self):
        try:
            import numpy as np
            import rasterio
        except ImportError:
            self.skipTest('rasterio/numpy unavailable in this test runtime')
        return np, rasterio

    def fixture(self, root, *, all_valid=False):
        np, rasterio = self.raster_dependencies()
        manifest = DatasetAcceptanceTests().completed_run(root, count=1)
        case = manifest['cases'][0]
        case.update(method_id='roofmaterial', tool_id='roofmaterial_classify_materials',
                    primary_asset='data/001.tif', device='cpu')
        case['arguments'] = {'inputs': [{'path': 'data/001.tif', 'object_id': 'observation-001'}]}
        data = root / 'data'; data.mkdir()
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(data / '001.tif', 'w', driver='GTiff', width=4, height=4, count=3, dtype='uint8') as target:
                target.write(np.full((3, 4, 4), 80, dtype='uint8'))
                mask = np.full((4, 4), 255, dtype='uint8')
                if not all_valid: mask[0, 0] = 0
                target.write_mask(mask)
        source_file = data / '001.tif'
        case['assets'] = [{'path': 'data/001.tif', 'sha256': acceptance.digest(source_file),
                           'size_bytes': source_file.stat().st_size}]
        acceptance.write_json(root / 'inputs.json', manifest)
        checksum = acceptance.digest(root / 'inputs.json')
        attempt = root / 'cases/001/attempt-01'; session = root / 'sessions/test'
        acceptance.write_json(attempt / 'case.json', case)
        acceptance.write_json(session / 'session.json',
            {'method': 'roofmaterial', 'device': 'cpu', 'attempts': {'001': 'cases/001/attempt-01'}})
        outputs = session / 'outputs'; outputs.mkdir(exist_ok=True)
        source = {**case['assets'][0], 'object_id': 'observation-001', 'width': 4, 'height': 4,
                  'total_pixels': 16, 'valid_rgb_pixels': 16 if all_valid else 15}
        window = {'x': 1, 'y': 0, 'width': 3, 'height': 3}
        row = {key: case[key] for key in ('sample_id', 'package_id', 'method_id', 'tool_id')}
        row.update(status='success', inputs_sha256=checksum, session='sessions/test',
                   output_root='sessions/test/outputs', device_requested='cpu', run_id='target-run', calls=[])

        def raster(run_id, side):
            paths = [outputs / run_id / name for name in ('image.tif', 'valid.tif')]
            artifacts = []
            for index, path in enumerate(paths):
                path.parent.mkdir(exist_ok=True)
                with rasterio.open(path, 'w', driver='GTiff', width=side, height=side, count=3, dtype='uint8') as target:
                    target.write(np.full((3, side, side), 80 if index == 0 else 1, dtype='uint8'))
                artifacts.append({'path': 'outputs/' + str(path.relative_to(outputs)),
                    'sha256': acceptance.digest(path), 'size_bytes': path.stat().st_size,
                    'role': 'raster' if index == 0 else 'valid_mask', 'media_type': 'image/tiff'})
            info = {'path': artifacts[0]['path'], 'width': side, 'height': side, 'count': 3,
                    'bands': [1, 2, 3], 'dtype': 'uint8', 'object_id': 'observation-001',
                    'scales': [1.] * 3, 'offsets': [0.] * 3, 'band_names': [None] * 3, 'units': [None] * 3,
                    'valid_pixels': [side * side] * 3,
                    'valid_mask': {'path': artifacts[1]['path'], 'key': None, 'reference_path': artifacts[0]['path']}}
            descriptors = [{key: artifact[key] for key in ('path', 'sha256', 'size_bytes')} for artifact in artifacts]
            return info, artifacts, descriptors

        crop_info, crop_artifacts, crop_files = raster('crop-run', 3)
        resized_info, resized_artifacts, resized_files = raster('resize-run', 64)
        crop_transform = {'source_path': 'data/001.tif', 'target_path': crop_info['path'],
            'source_to_target': [1., 0., -1., 0., 1., 0.], 'target_to_source': [1., 0., 1., 0., 1., 0.],
            'source_size': {'width': 4, 'height': 4}, 'target_size': {'width': 3, 'height': 3},
            'convention': 'continuous_pixel_xy_top_left_corner'}
        resize_transform = {'source_path': crop_info['path'], 'target_path': resized_info['path'],
            'source_to_target': [64/3, 0., 0., 0., 64/3, 0.], 'target_to_source': [3/64, 0., 0., 0., 3/64, 0.],
            'source_size': {'width': 3, 'height': 3}, 'target_size': {'width': 64, 'height': 64},
            'convention': 'continuous_pixel_xy_top_left_corner'}
        crop_arguments = {'inputs': case['arguments']['inputs'], 'bands': [1, 2, 3],
                          'window': window, 'require_all_valid': True}
        resize_arguments = {'inputs': [{'path': crop_info['path'], 'object_id': 'observation-001'}],
                            'mask': crop_info['valid_mask'], 'output_size': {'width': 64, 'height': 64},
                            'resampling': 'nearest'}
        bodies = [
            {'tool_id': 'rasterio_clip_raster_aoi', 'run_id': 'crop-run', 'status': 'success',
             'inputs': crop_arguments['inputs'], 'artifacts': crop_artifacts,
             'result': {'raster': crop_info, 'window': window, 'transform': crop_transform,
                        'truncated': False, 'mode': 'rectangle'}},
            {'tool_id': 'rasterio_resample_raster_grid', 'run_id': 'resize-run', 'status': 'success',
             'inputs': resize_arguments['inputs'], 'artifacts': resized_artifacts,
             'result': {'raster': resized_info, 'source': crop_info, 'transform': resize_transform,
                        'resampling': 'nearest', 'spatial_detail_added': False}},
        ]
        stages = []
        for stage, arguments, body in zip(('01-valid-roi', '02-resample'), (crop_arguments, resize_arguments), bodies):
            body, detail = save_call_evidence(attempt, session, stage, body['tool_id'], arguments,
                run_id=body['run_id'], inference=False, result=body['result'], artifacts=body['artifacts'])
            row['calls'].append(detail)
            stages.append((body, detail))
        derived = {'kind': 'roofmaterial_valid_square/1.0', 'source': source, 'window': window,
                   'coverage_fraction': 9/16, 'resampling': 'nearest', 'spatial_detail_added': False,
                   'path': resized_info['path'], 'sha256': resized_files[0]['sha256'],
                   'crop': {'run_id': 'crop-run', 'raster': crop_files[0], 'valid_mask': crop_files[1],
                            'transform': crop_transform},
                   'resample': {'run_id': 'resize-run', 'raster': resized_files[0], 'valid_mask': resized_files[1],
                                'transform': resize_transform},
                   'scope': 'Classification covers only the selected fully observed native ROI; resampling adds no spatial detail.'}
        target_arguments = {'inputs': [{'path': resized_info['path'], 'object_id': 'observation-001'}]}
        acceptance.write_json(attempt / 'derived-input.json', derived)
        _, target_detail = save_call_evidence(attempt, session, '03-target', case['tool_id'], target_arguments,
                                              run_id='target-run')
        row['calls'].append(target_detail)
        row.update(runtime=target_detail['runtime'], full_result=target_detail['verification'])
        row['derived_input'] = derived
        acceptance.write_json(attempt / 'result.json', row)
        return case, data, attempt, outputs, derived, row, stages, checksum

    def test_partial_mask_preparation_uses_native_square_and_nearest_mcp_chain(self):
        prepare = getattr(acceptance, 'prepare_roofmaterial_input', None)
        self.assertTrue(callable(prepare), 'runner needs explicit audited ROI preparation')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); case, data, attempt, outputs, derived, row, stages, checksum = self.fixture(root)
            observed = []
            async def call(tool_id, arguments, destination, inference=True):
                observed.append((tool_id, arguments, destination.name, inference))
                return stages[len(observed)-1]
            before = acceptance.digest(data / '001.tif')
            arguments, record, calls = asyncio.run(prepare(case, data, attempt, outputs, call))
            self.assertEqual(record, derived)
            self.assertEqual(arguments, {'inputs': [{'path': 'outputs/resize-run/image.tif', 'object_id': 'observation-001'}]})
            self.assertEqual([item[0] for item in observed], ['rasterio_clip_raster_aoi', 'rasterio_resample_raster_grid'])
            self.assertEqual(observed[0][1]['window'], {'x': 1, 'y': 0, 'width': 3, 'height': 3})
            self.assertIs(observed[0][1]['require_all_valid'], True)
            self.assertEqual(observed[1][1]['mask'], stages[0][0]['result']['raster']['valid_mask'])
            self.assertTrue(all(item[3] is False for item in observed))
            self.assertEqual(len(calls), 2)
            self.assertEqual(acceptance.digest(data / '001.tif'), before)

    def test_fully_valid_native_inputs_stay_direct(self):
        prepare = getattr(acceptance, 'prepare_roofmaterial_input', None)
        self.assertTrue(callable(prepare), 'runner needs conditional preparation')
        with tempfile.TemporaryDirectory() as directory:
            case, data, attempt, outputs, *_ = self.fixture(Path(directory), all_valid=True)
            async def forbidden(*args, **kwargs): self.fail('fully valid source must stay direct')
            arguments, derived, calls = asyncio.run(prepare(case, data, attempt, outputs, forbidden))
            self.assertEqual(arguments, case['arguments']); self.assertIsNone(derived); self.assertEqual(calls, [])

    def test_bound_saved_roi_chain_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); case, _, _, _, _, _, _, checksum = self.fixture(root)
            try: result = acceptance.validated_result(root, case, checksum)
            except ValueError as error: self.fail('Valid audited ROI preparation rejected: ' + str(error))
            self.assertEqual(result['status'], 'success')

    def test_forged_roi_foreign_assets_masks_and_missing_audits_are_rejected(self):
        self.raster_dependencies()
        for mutation in ('source-hash', 'crop-window', 'crop-source', 'crop-object', 'resize-source',
                         'resize-mask', 'resize-method', 'target-object', 'derived-path', 'artifact', 'audit', 'transform'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); case, _, attempt, outputs, derived, row, _, checksum = self.fixture(root)
                if mutation == 'source-hash': derived['source']['sha256'] = 'wrong'
                elif mutation == 'derived-path': derived['path'] = 'outputs/foreign/image.tif'
                elif mutation == 'artifact': (outputs / 'crop-run/image.tif').write_bytes(b'changed')
                elif mutation == 'audit': (attempt / '01-valid-roi/mcp-events.json').unlink()
                elif mutation == 'transform': derived['crop']['transform']['source_path'] = 'data/foreign.tif'
                else:
                    stage = '01-valid-roi' if mutation.startswith('crop') else '03-target' if mutation.startswith('target') else '02-resample'
                    path = attempt / stage / 'request.json'; request = json.loads(path.read_text())
                    args = request['arguments']
                    if mutation == 'crop-window': args['window']['x'] = 0
                    elif mutation in ('crop-source', 'resize-source'): args['inputs'][0]['path'] = 'data/foreign.tif'
                    elif mutation in ('crop-object', 'target-object'): args['inputs'][0]['object_id'] = 'foreign'
                    elif mutation == 'resize-mask': args['mask']['path'] = 'outputs/foreign/mask.tif'
                    elif mutation == 'resize-method': args['resampling'] = 'bilinear'
                    acceptance.write_json(path, request)
                acceptance.write_json(attempt / 'derived-input.json', derived)
                row['derived_input'] = derived; acceptance.write_json(attempt / 'result.json', row)
                with self.assertRaises(ValueError): acceptance.validated_result(root, case, checksum)


if __name__ == '__main__':
    unittest.main()
