"""Acceptance evidence must fail closed; these are not model accuracy tests."""
import hashlib
import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.algorithm_device_acceptance import copy_verified, validate_success, prepare_tensorflow_links, run_units, summarize


class AcceptanceEvidenceTests(unittest.TestCase):
    def test_native_sync_uses_the_layout_containing_each_component(self):
        from scripts.algorithm_device_acceptance import sync_environments

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, source, run = root / "target", root / "source", root / "run"
            runtimes = {}
            for runtime_id, method in (("drnet", "DRNet"), ("sgg", "SGGToolkit")):
                relative = Path("tools/RemoteSensingAlgorithms") / method
                runtimes[runtime_id] = {"directory": str(relative)}
                (repo / relative).mkdir(parents=True)
                (source / relative).mkdir(parents=True)
                # Git moved the tracked projects. DRNet's ignored wheel is still in the old layout.
                wheel_root = source / ("tools/SpecialAnalysis/DRNet" if runtime_id == "drnet" else relative)
                (wheel_root / ".wheels").mkdir(parents=True)
                (wheel_root / ".wheels/native.whl").write_bytes(method.encode())
                checksum = hashlib.sha256(method.encode()).hexdigest()
                (repo / relative / "uv.lock").write_text(
                    '[[package]]\nname = "mmcv-full"\nsource = { path = ".wheels/native.whl" }\n'
                    f'wheels = [{{ hash = "sha256:{checksum}" }}]\n')
                (repo / relative / "pyproject.toml").write_text('[project]\nrequires-python = ">=3.11"\n')
            (repo / "mcp_server").mkdir()
            (repo / "mcp_server/pyproject.toml").write_text('[project]\nrequires-python = ">=3.11"\n')
            (repo / "tools/registry.json").write_text(json.dumps({"runtimes": runtimes}))
            engine = Path(runtimes["sgg"]["directory"]) / "maskrcnn_benchmark"
            old_engine = source / "tools/SpecialAnalysis/SGGToolkit/maskrcnn_benchmark"
            for location in (repo / engine, source / engine):
                (location / "csrc").mkdir(parents=True)
                (location / "csrc/kernel.cpp").write_text("matching source")
            extension = "_C.cpython-310-fixture.so"
            old_engine.mkdir(parents=True)
            (old_engine / extension).write_bytes(b"compiled fixture")
            receipt = {
                "path": str((old_engine / extension).relative_to(source)),
                "sha256": hashlib.sha256(b"compiled fixture").hexdigest(),
                "sources": [{"path": str((old_engine / "csrc/kernel.cpp").relative_to(source)),
                             "sha256": hashlib.sha256(b"matching source").hexdigest()}],
            }
            frozen = repo / engine.parent / "build-info/pre-migration-native-components.json"
            frozen.parent.mkdir()
            frozen.write_text(json.dumps([receipt]))

            with patch("scripts.algorithm_device_acceptance.subprocess.run") as uv:
                uv.return_value.returncode = 0
                sync_environments(source, run, repo)
            for runtime in runtimes.values():
                project = repo / runtime["directory"]
                self.assertEqual((project / ".wheels/native.whl").read_text(), project.name)
            self.assertEqual((repo / engine / extension).read_bytes(), b"compiled fixture")
            migrated = json.loads((run / "native-components.json").read_text())[-1]
            self.assertEqual(migrated, {**receipt, "path": str(engine / extension), "sources": [
                {**receipt["sources"][0], "path": str(engine / "csrc/kernel.cpp")}]})
            # A previously verified destination must not disguise an unverified source binary.
            (old_engine / extension).write_bytes(b"different binary")
            with self.assertRaisesRegex(ValueError, "SGG extension or source hashes"):
                sync_environments(source, run, repo)
            self.assertEqual((repo / engine / extension).read_bytes(), b"compiled fixture")
            custom = root / "previous-deployment.json"
            custom.write_text(json.dumps([{**receipt, "sha256": hashlib.sha256(b"different binary").hexdigest()}]))
            with patch("scripts.algorithm_device_acceptance.subprocess.run") as uv:
                uv.return_value.returncode = 0
                sync_environments(source, run, repo, source_native_components=custom)
                sync_environments(source, run, repo, source_native_components=run / "native-components.json")
            self.assertEqual((repo / engine / extension).read_bytes(), b"different binary")
            (old_engine / extension).write_bytes(b"compiled fixture")
            (repo / engine / "csrc/extra.cpp").write_text("extra source")
            with self.assertRaisesRegex(ValueError, "SGG extension or source hashes"):
                sync_environments(source, run, repo)
            (repo / engine / "csrc/extra.cpp").unlink()
            (old_engine / "csrc").mkdir()
            (old_engine / "csrc/kernel.cpp").write_text("different source")
            with self.assertRaisesRegex(ValueError, "Native extension source mismatch"):
                sync_environments(source, run, repo)

    def test_gateway_launch_selects_the_bundled_full_configuration(self):
        from scripts.algorithm_device_acceptance import full_gateway_args

        repo = Path(__file__).resolve().parents[2]
        args = full_gateway_args(repo, 300)
        self.assertEqual(args[:4], ["-B", "-u", "-m", "ers_mcp"])
        self.assertEqual(args[args.index("--timeout") + 1], "300")
        config = Path(args[args.index("--config") + 1])
        self.assertEqual(config, repo / "mcp_server/roots.example.toml")
        with config.open("rb") as stream:
            self.assertIsNone(tomllib.load(stream).get("gateway", {}).get("runtimes"))

    def unfinished_latest(self, root, input_status):
        config = {"key": "case", "tool_id": "case_predict", "input_status": input_status,
                  "reason": "No trustworthy georeference"}
        (root / "inputs.json").write_text(json.dumps({"configs": [config], "gpu_uuid": "test-uuid"}))
        parent = root / "units/case/cpu"
        (parent / "attempt-01").mkdir(parents=True)
        (parent / "attempt-01/result.json").write_text('{"status": "available"}')
        (parent / "attempt-02").mkdir()
        return parent

    def test_summary_never_falls_back_after_a_new_unfinished_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.unfinished_latest(root, "ready")
            result = summarize(root, root / "report/README.md", root)
            self.assertEqual(result["rows"][0]["cpu"]["status"], "pending")

    def test_report_counts_follow_the_manifest_instead_of_frozen_totals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.unfinished_latest(root, "ready")
            summarize(root, root / "report/README.md", root)
            text = (root / "report/README.md").read_text()
            for stale in ("37 工具", "18 方法", "27 配置", "20 个环境"):
                self.assertNotIn(stale, text)
            self.assertIn("1 方法全部资产", text)
            self.assertIn("1 配置的来源", text)

    def test_resume_does_not_skip_a_new_unfinished_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = self.unfinished_latest(root, "insufficient")
            rows = run_units(root, root, devices=("cpu",), resume=True)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "input_evidence_insufficient")
            self.assertTrue((parent / "attempt-03/result.json").is_file())

    def test_native_tensorflow_links_stay_in_the_method_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = Path(directory)
            site = environment / ".venv/lib/python3.11/site-packages"
            tensorflow = site / "tensorflow"
            tensorflow.mkdir(parents=True)
            library = site / "nvidia/cudnn/lib/libcudnn.so.8"
            library.parent.mkdir(parents=True)
            library.write_bytes(b"native-library")
            prepare_tensorflow_links(environment)
            self.assertEqual((tensorflow / library.name).resolve(), library.resolve())
            self.assertTrue((tensorflow / library.name).is_symlink())

    def test_native_links_never_replace_an_existing_tensorflow_library(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = Path(directory)
            site = environment / ".venv/lib/python3.11/site-packages"
            tensorflow = site / "tensorflow"
            tensorflow.mkdir(parents=True)
            library = site / "nvidia/cudnn/lib/libcudnn.so.8"
            library.parent.mkdir(parents=True)
            library.write_bytes(b"native-library")
            (tensorflow / library.name).write_bytes(b"keep")
            with self.assertRaises(ValueError):
                prepare_tensorflow_links(environment)
            self.assertEqual((tensorflow / library.name).read_bytes(), b"keep")

    def test_corrupt_source_does_not_replace_deployed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "target"
            source.write_bytes(b"bad")
            target.write_bytes(b"old")
            with self.assertRaises(ValueError):
                copy_verified(source, target, 3, hashlib.sha256(b"new").hexdigest())
            self.assertEqual(target.read_bytes(), b"old")

    def test_copy_and_skip_require_size_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "target"
            source.write_bytes(b"new")
            checksum = hashlib.sha256(b"new").hexdigest()
            self.assertEqual(copy_verified(source, target, 3, checksum), "copied")
            self.assertEqual(copy_verified(source, target, 3, checksum), "matched")
            self.assertEqual(target.read_bytes(), b"new")

    def test_outer_success_without_inner_algorithm_success_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_success({"status": "success", "artifacts": []}, "cpu", Path("/tmp"))

    def test_wrong_device_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "actual-device runtime"):
            validate_success({"status": "success", "run_id": "run",
                              "runtime": {"device_actual": "cuda:0"}, "artifacts": []}, "cpu", Path("/tmp"))

    def test_nonfinite_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            validate_success({"status": "success", "result": {"score": float("nan")},
                              "artifacts": []}, "cpu", Path("/tmp"))

    def test_skipped_model_loading_cannot_count_as_inference(self):
        with self.assertRaisesRegex(ValueError, "weights were not loaded"):
            validate_success({"status": "success", "run_id": "run",
                              "runtime": {"device_actual": "cpu", "model_loads": 0},
                              "model": {"available": True}, "artifacts": []}, "cpu", Path("/tmp"))

    def test_missing_model_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "available model metadata"):
            validate_success({"status": "success", "run_id": "run",
                              "runtime": {"device_actual": "cpu", "model_loads": 1},
                              "artifacts": []}, "cpu", Path("/tmp"))

    def test_matching_runtime_and_complete_artifact_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "predictions.json"
            artifact.write_text('{"score": 0.2}')
            response = {"run_id": "real-run", "status": "success",
                        "runtime": {"device_actual": "cpu", "model_loads": 1},
                        "model": {"available": True},
                        "artifacts": [{"path": "outputs/predictions.json",
                                       "size_bytes": artifact.stat().st_size,
                                       "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}]}
            self.assertEqual(validate_success(response, "cpu", root),
                             ["outputs/predictions.json"])


class CompleteResultTests(unittest.TestCase):
    def fixture(self, root, *, result=None, tool='case_detect'):
        import copy
        result = result or {'kind': 'detections', 'detections': [], 'total_count': 0,
                            'returned_count': 0, 'preview_truncated': False}
        full = {'schema_version': '4.0', 'tool_id': tool, 'run_id': 'run',
                'status': 'success', 'inputs': [{'path': 'data/image.jpg', 'object_id': None}],
                'result': result, 'artifacts': [], 'error': None}
        response = copy.deepcopy(full)
        self.save_prediction(root, full, response)
        return full, response

    def save_prediction(self, root, full, response):
        artifact = root / 'predictions.json'
        artifact.write_text(json.dumps(full))
        response['artifacts'] = [{'role': 'predictions', 'path': 'outputs/predictions.json',
            'size_bytes': artifact.stat().st_size, 'sha256': hashlib.sha256(artifact.read_bytes()).hexdigest()}]
        (root / 'summary.json').write_text(json.dumps(response))
        (root / 'status.json').write_text(json.dumps({'status': 'success', 'run_id': 'run'}))

    def verify(self, root, response):
        from scripts.algorithm_device_acceptance import validate_complete_result
        return validate_complete_result(response, root, expected_tool=response['tool_id'],
                expected_inputs=[{'path': 'data/image.jpg'}])

    def test_valid_empty_detection_is_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, response = self.fixture(root)
            details = self.verify(root, response)
            self.assertEqual(details['total_count'], 0)
            json.dumps(details, allow_nan=False)

    def test_prediction_identity_status_and_summary_must_match(self):
        for field, value in [('run_id', 'other'), ('tool_id', 'other'), ('status', 'failed'),
                             ('inputs', [{'path': 'data/other.jpg'}]), ('schema_version', 'old')]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                full, response = self.fixture(root)
                full[field] = value
                self.save_prediction(root, full, response)
                with self.assertRaises(ValueError):
                    self.verify(root, response)
        for filename, value in [('summary.json', {'status': 'success'}),
                                ('status.json', {'status': 'running', 'run_id': 'run'})]:
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                _, response = self.fixture(root)
                (root / filename).write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    self.verify(root, response)

    def test_full_result_cannot_be_truncated_or_missing_rows(self):
        for change in [{'total_count': 2}, {'returned_count': 1}, {'preview_truncated': True}]:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                full, response = self.fixture(root)
                full['result'].update(change)
                response['result'].update(change)
                self.save_prediction(root, full, response)
                with self.assertRaises(ValueError):
                    self.verify(root, response)

    def test_classification_must_cover_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, response = self.fixture(root, result={'kind': 'classification', 'predictions': [],
                'total_count': 0, 'returned_count': 0, 'preview_truncated': False})
            with self.assertRaisesRegex(ValueError, 'coverage'):
                self.verify(root, response)

    def test_damage_requires_scored_footprint_and_explained_skips(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, response = self.fixture(root, tool='damagetriage_classify_buildings', result={
                'kind': 'building_damage_classifications', 'buildings': [{'status': 'skipped', 'skip_reason': 'small'}],
                'footprints': {'total_features': 1}, 'scored_count': 0, 'skipped_count': 1,
                'total_count': 1, 'returned_count': 1, 'preview_truncated': False})
            with self.assertRaisesRegex(ValueError, 'scored'):
                self.verify(root, response)

    def test_unregistered_linked_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, response = self.fixture(root, result={'kind': 'detections', 'detections': [],
                'total_count': 0, 'returned_count': 0, 'preview_truncated': False,
                'classes_asset': 'outputs/missing.tif'})
            with self.assertRaisesRegex(ValueError, 'Unregistered'):
                self.verify(root, response)

    def artifact_response(self, root, name, content, *, model_loads=1, model=None):
        path = root / name
        path.write_bytes(content)
        return {'run_id': 'run', 'status': 'success',
                'runtime': {'device_actual': 'cpu', 'model_loads': model_loads},
                'model': model if model is not None else {'available': True},
                'artifacts': [{'path': 'outputs/' + name,
            'size_bytes': path.stat().st_size, 'sha256': hashlib.sha256(content).hexdigest()}]}

    def test_csv_bad_rows_nonfinite_and_bad_numeric_fields_are_rejected(self):
        for content in [b'id,confidence\na,NaN\n', b'id,confidence\na,0.2,extra\n',
                        b'id,confidence\na\n', b'id,confidence\na,nonsense\n']:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                response = self.artifact_response(root, 'predictions.csv', content)
                with self.assertRaises(ValueError):
                    validate_success(response, 'cpu', root)

    def test_csv_nullable_skipped_predictions_are_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            response = self.artifact_response(root, 'predictions.csv',
                b'footprint_id,status,confidence,skip_reason\na,skipped,,outside\n')
            self.assertEqual(validate_success(response, 'auto', root), ['outputs/predictions.csv'])

    def test_unknown_model_loads_require_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            response = self.artifact_response(root, 'value.json', b'{}', model_loads=None)
            with self.assertRaisesRegex(ValueError, 'weights were not loaded'):
                validate_success(response, 'cpu', root)
            response['tool_id'] = 'p2net_classify_ships'
            response['model'] = {'available': True, 'checkpoint_sha256': 'a' * 64,
                                 'checkpoint_asset': 'repo/RS-Weights/P2Net/model.pth'}
            self.assertEqual(validate_success(response, 'auto', root), ['outputs/value.json'])

    def test_raster_requires_valid_finite_pixels_but_respects_nodata(self):
        try:
            import numpy as np
            import rasterio
        except ImportError:
            self.skipTest('rasterio/numpy unavailable in this test runtime')
        for values, accepted in [([[1, float('nan')]], True), ([[float('nan'), float('nan')]], False),
                                 ([[1, float('inf')]], False)]:
            with self.subTest(values=values), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / 'map.tif'
                with rasterio.open(path, 'w', driver='GTiff', width=2, height=1, count=1,
                                   dtype='float32', nodata=float('nan')) as dataset:
                    dataset.write(np.array(values, dtype='float32'), 1)
                response = {'run_id': 'run', 'status': 'success',
                            'runtime': {'device_actual': 'cpu', 'model_loads': 1},
                            'model': {'available': True},
                            'artifacts': [{'path': 'outputs/map.tif',
                    'size_bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]}
                if accepted:
                    self.assertEqual(validate_success(response, 'cpu', root), ['outputs/map.tif'])
                else:
                    with self.assertRaises(ValueError):
                        validate_success(response, 'cpu', root)


class DerivedResultCompatibilityTests(unittest.TestCase):
    fixture = CompleteResultTests.fixture
    save_prediction = CompleteResultTests.save_prediction
    verify = CompleteResultTests.verify

    def test_scene_graph_triples_are_the_complete_primary_list(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, response = self.fixture(root, result={'kind': 'scene_graphs', 'triples': [],
                'total_count': 0, 'returned_count': 0, 'preview_truncated': False})
            self.assertEqual(self.verify(root, response)['total_count'], 0)

    def test_source_metadata_can_reference_prior_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, response = self.fixture(root, result={'kind': 'detections', 'detections': [],
                'total_count': 0, 'returned_count': 0, 'preview_truncated': False,
                'source': {'path': 'outputs/upstream/raster.tif', 'valid_mask': {'path': 'outputs/upstream/valid.tif'}},
                'frame': {'reference_path': 'outputs/upstream/raster.tif'},
                'footprints': {'path': 'outputs/upstream/geometry.json'}})
            self.assertEqual(self.verify(root, response)['total_count'], 0)

    def test_public_preview_matches_complete_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full, response = self.fixture(root, result={'kind': 'detections', 'detections': [{'id': 1}, {'id': 2}],
                'total_count': 2, 'returned_count': 2, 'preview_truncated': False})
            response['result'] = dict(response['result'], detections=[{'id': 1}], returned_count=1, preview_truncated=True)
            self.save_prediction(root, full, response)
            self.assertEqual(self.verify(root, response)['total_count'], 2)

    def test_geopackage_geometry_payload_is_decoded_and_finite(self):
        import sqlite3
        import struct
        for x, valid in [(2., True), (float('nan'), False)]:
            with self.subTest(x=x), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / 'features.gpkg'
                with sqlite3.connect(path) as database:
                    database.executescript('CREATE TABLE gpkg_contents(table_name TEXT, data_type TEXT);'
                        'CREATE TABLE gpkg_geometry_columns(table_name TEXT, column_name TEXT);'
                        'CREATE TABLE features(fid INTEGER, geom BLOB);'
                        "INSERT INTO gpkg_contents VALUES ('features', 'features');"
                        "INSERT INTO gpkg_geometry_columns VALUES ('features', 'geom');")
                    blob = b'GP\x00\x01' + struct.pack('<i', 0) + struct.pack('<BIdd', 1, 1, x, 3.)
                    database.execute('INSERT INTO features VALUES (?,?)', (1, blob))
                response = {'run_id': 'run', 'status': 'success',
                            'runtime': {'device_actual': 'cpu', 'model_loads': 1},
                            'model': {'available': True},
                            'artifacts': [{'path': 'outputs/features.gpkg',
                    'size_bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]}
                if valid:
                    self.assertEqual(validate_success(response, 'cpu', root), ['outputs/features.gpkg'])
                else:
                    with self.assertRaises(ValueError):
                        validate_success(response, 'cpu', root)


class ArtifactLinkageTests(unittest.TestCase):
    fixture = CompleteResultTests.fixture
    save_prediction = CompleteResultTests.save_prediction
    verify = CompleteResultTests.verify

    def add_csv(self, root, response, content):
        path = root / 'predictions.csv'
        path.write_text(content)
        response['artifacts'].append({'role': 'predictions_csv', 'path': 'outputs/predictions.csv',
            'size_bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        (root / 'summary.json').write_text(json.dumps(response))

    def test_csv_must_contain_all_complete_prediction_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, response = self.fixture(root, result={'kind': 'detections', 'detections': [{'confidence': .2}],
                'total_count': 1, 'returned_count': 1, 'preview_truncated': False})
            self.add_csv(root, response, 'confidence\n')
            with self.assertRaisesRegex(ValueError, 'CSV.*count'):
                self.verify(root, response)

    def test_csv_probability_fields_are_numeric(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, response = self.fixture(root, result={'kind': 'detections', 'detections': [{'confidence': .2}],
                'total_count': 1, 'returned_count': 1, 'preview_truncated': False})
            self.add_csv(root, response, 'p0\nbad\n')
            with self.assertRaisesRegex(ValueError, 'numeric CSV'):
                self.verify(root, response)

    def test_full_prediction_success_cannot_have_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full, response = self.fixture(root)
            full['error'] = {'code': 'INFERENCE_FAILED'}
            self.save_prediction(root, full, response)
            with self.assertRaises(ValueError):
                self.verify(root, response)

    def test_full_returned_count_is_strictly_integer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full, response = self.fixture(root, result={'kind': 'detections', 'detections': [{'confidence': .2}],
                'total_count': 1, 'returned_count': True, 'preview_truncated': False})
            with self.assertRaises(ValueError):
                self.verify(root, response)


class PredictionInputIdentityTests(unittest.TestCase):
    fixture = CompleteResultTests.fixture
    save_prediction = CompleteResultTests.save_prediction

    def classification(self, root, inputs, rows, *, warnings=None, tool='p2net_classify_ships'):
        import copy
        full, response = self.fixture(root, tool=tool, result={
            'kind': 'classification', 'predictions': rows, 'total_count': len(rows),
            'returned_count': len(rows), 'preview_truncated': False})
        full['inputs'] = copy.deepcopy(inputs)
        response['inputs'] = copy.deepcopy(inputs)
        if warnings:
            full['warnings'] = response['warnings'] = warnings
        self.save_prediction(root, full, response)
        return response

    def check(self, root, inputs, rows, *, warnings=None, tool='p2net_classify_ships'):
        from scripts.algorithm_device_acceptance import validate_complete_result
        response = self.classification(root, inputs, rows, warnings=warnings, tool=tool)
        return validate_complete_result(response, root, expected_tool=tool, expected_inputs=inputs)

    def test_correct_observation_id_cannot_hide_wrong_path(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'identity|coverage'):
                self.check(Path(directory), [{'path': 'data/036.png', 'object_id': 'observation-036'}],
                    [{'path': 'data/037.png', 'object_id': 'observation-036'}])

    def test_correct_path_cannot_hide_wrong_observation_id(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'identity|coverage'):
                self.check(Path(directory), [{'path': 'data/036.png', 'object_id': 'observation-036'}],
                    [{'path': 'data/036.png', 'object_id': 'observation-037'}])

    def test_multi_input_classifications_cover_each_observation(self):
        inputs = [{'path': 'data/a.png', 'object_id': 'a'}, {'path': 'data/b.png', 'object_id': 'b'}]
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(self.check(Path(directory), inputs, inputs)['total_count'], 2)

    def test_generated_method_object_id_is_valid_for_unidentified_input(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(self.check(Path(directory), [{'path': 'data/a.png', 'object_id': None}],
                [{'path': 'data/a.png', 'object_id': 'run:000000'}])['total_count'], 1)

    def test_temporal_warning_no_longer_extends_coverage_to_repeated_ids(self):
        inputs = [{'path': 'data/a.png', 'object_id': 'series-a'},
                  {'path': 'data/b.png', 'object_id': 'series-a'},
                  {'path': 'data/c.png', 'object_id': 'series-c'}]
        rows = [inputs[0], inputs[2]]
        temporal = ['Temporal samples group inputs sharing an object_id (max three images, caller order).']
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'coverage'):
                self.check(Path(directory), inputs, rows, warnings=temporal, tool='satmae_classify_scene')

    def test_non_temporal_repeated_id_does_not_hide_uncovered_input(self):
        inputs = [{'path': 'data/a.png', 'object_id': 'a'}, {'path': 'data/b.png', 'object_id': 'a'}]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'coverage'):
                self.check(Path(directory), inputs, [inputs[0]])

    def test_row_images_without_a_path_no_longer_count_as_coverage(self):
        inputs = [{'path': 'data/a.png', 'object_id': 'series'}, {'path': 'data/b.png', 'object_id': 'series'}]
        rows = [{'object_id': 'series', 'images': inputs}]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'coverage'):
                self.check(Path(directory), inputs, rows)

    def test_input_index_cannot_contradict_the_path(self):
        inputs = [{'path': 'data/a.png', 'object_id': 'a'}, {'path': 'data/b.png', 'object_id': 'b'}]
        rows = [dict(inputs[0], input_index=1), dict(inputs[1], input_index=0)]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'identity|coverage'):
                self.check(Path(directory), inputs, rows)


class RegistryAcceptanceTests(unittest.TestCase):
    """Acceptance scripts follow the registry instead of frozen tool totals."""

    def test_full_discovery_guard_follows_the_registry(self):
        from scripts.algorithm_device_acceptance import require_full_discovery
        registered = {tool["tool_id"] for tool in json.loads(
            (Path(__file__).resolve().parents[2] / "tools/registry.json").read_text())["tools"]}
        require_full_discovery({name: object() for name in registered}, registered)
        missing = {name: object() for name in registered if name != "p2net_list_models"}
        stale = {**{name: object() for name in registered}, "flair_list_models": object()}
        for broken in (missing, stale):
            with self.subTest(size=len(broken)), \
                    self.assertRaisesRegex(ValueError, f"Full {len(registered)}-tool discovery mismatch"):
                require_full_discovery(broken, registered)


if __name__ == "__main__":
    unittest.main()
