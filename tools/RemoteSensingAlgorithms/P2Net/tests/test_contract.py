import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from pydantic import ValidationError
import torch

from p2net_tool.inference import classify_ships
from p2net_tool.registry import list_models
from p2net_tool import inference
from p2net_tool.preprocessing import customResize
from p2net_tool.registry import get_spec, verify_checkpoint
from rs_tool_contracts.paths import method_weights_dir


class FakeRunner:
    loads = []

    def __init__(self, spec, device):
        self.spec = spec
        self.device = device
        self.loads.append((spec["model_id"], str(device)))

    def probabilities(self, images):
        result = torch.zeros((len(images), self.spec["num_classes"]))
        # Input-dependent classes make batch reordering observable.
        classes = (images[:, 0, 112, 112] > .5).long()
        result[torch.arange(len(images)), classes] = 1
        return result


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.paths = []
        for index, color in enumerate(("black", "white", "black")):
            path = Path(self.temp.name) / f"{index}.png"
            Image.new("RGB", (37, 91), color).save(path)
            self.paths.append(str(path))
        self.images = [{"image_path": p, "object_id": f"ship-{i}"} for i, p in enumerate(self.paths)]
        inference._cached_runner = None
        FakeRunner.loads = []
        self.addCleanup(setattr, inference, "_cached_runner", None)

    def test_frozen_labels_and_models(self):
        models = list_models()["models"]
        self.assertEqual(len(models), 4)
        self.assertTrue(all(m["available"] for m in models))
        labels = get_spec("p2net-ship-set-a-base-v1")["classes"]
        self.assertEqual(labels, [f"unverified_ship_category_{i+1:03d}" for i in range(23)])
        self.assertEqual(labels[2], "unverified_ship_category_003")
        self.assertEqual(get_spec("p2net-ship-set-b-alt-v1")["classes"][0], "Nimitz-class_aircraft_carrier")

    def test_batch_order_ids_and_single_predictions_agree(self):
        with patch.object(inference, "ModelRunner", FakeRunner):
            batch = classify_ships(self.images, device="cpu", batch_size=2)
            singles = [classify_ships([image], device="cpu")["predictions"][0] for image in self.images]
        self.assertEqual(batch["predictions"], singles)
        self.assertEqual([r["class_index"] for r in singles], [0, 1, 0])
        self.assertEqual(len(FakeRunner.loads), 1)
        self.assertEqual(batch["device"], "cpu")
        self.assertEqual(batch["model"]["label_set_id"], "ship-types-b-v1")
        self.assertEqual(len(singles[0]["top_k"]), 5)
        json.dumps(batch, allow_nan=False)

    def test_cache_switches_model_and_evicts_previous(self):
        with patch.object(inference, "ModelRunner", FakeRunner):
            for model_id in ["p2net-ship-set-b-base-v1", "p2net-ship-set-a-alt-v1", "p2net-ship-set-b-base-v1"]:
                result = classify_ships(self.images[:1], model_id=model_id, device="cpu")
                self.assertEqual(result["model"]["model_id"], model_id)
        self.assertEqual(len(FakeRunner.loads), 3)

    def test_missing_ids_use_request_indices(self):
        with patch.object(inference, "ModelRunner", FakeRunner):
            result = classify_ships([{"image_path": p} for p in self.paths], device="cpu")
        self.assertEqual([r["object_id"] for r in result["predictions"]], ["0", "1", "2"])

    def test_invalid_requests(self):
        for kwargs in ({"images": []}, {"model_id": "other"}, {"model_id": "p2net-fgsc-23-noaug"},
                       {"top_k": 0}, {"top_k": 43}, {"top_k": True}, {"batch_size": 0},
                       {"batch_size": 1.5}, {"images": [{"image_path": self.paths[0], "bbox": [1, 2, 3, 4]}]}):
            request = {"images": self.images, "device": "cpu", **kwargs}
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, ValidationError)):
                classify_ships(**request)

    def test_bad_file_reports_input_index(self):
        bad = Path(self.temp.name) / "bad.png"
        bad.write_text("invalid image")
        with patch.object(inference, "ModelRunner", FakeRunner):
            with self.assertRaisesRegex(ValueError, r"images\[1\].*bad.png"):
                classify_ships([self.images[0], {"image_path": str(bad)}], device="cpu", batch_size=1)
        with self.assertRaisesRegex(FileNotFoundError, r"images\[1\]"):
            classify_ships([self.images[0], {"image_path": str(bad) + '.missing'}], device="cpu")

    def test_checkpoint_integrity(self):
        spec = get_spec("p2net-ship-set-a-base-v1")
        path = Path(self.temp.name) / "wrong.pth"
        spec["checkpoint_path"] = path
        with self.assertRaises(FileNotFoundError):
            verify_checkpoint(spec)
        path.write_bytes(b"not the official checkpoint")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_checkpoint(spec)

    def test_all_model_ids_resolve_the_central_weight_manifest(self):
        root = method_weights_dir("P2Net")
        components = json.loads((root / "manifest.json").read_text())["components"]
        self.assertEqual({item["role"] for item in components}, {row["model_id"] for row in list_models()["models"]})
        for item in components:
            spec = get_spec(item["role"])
            self.assertEqual(spec["checkpoint_path"], root / item["file"])
            self.assertEqual(spec["checkpoint_sha256"], item["sha256"])
            self.assertEqual(verify_checkpoint(spec).stat().st_size, item["size_bytes"])

    def test_cache_tracks_manifest_content_and_explicit_repository(self):
        manifest = json.loads((method_weights_dir("P2Net") / "manifest.json").read_text())
        repositories = [Path(self.temp.name) / name for name in ("deployment one", "deployment two")]
        for repo in repositories:
            root = repo / "RS-Weights/P2Net"
            root.mkdir(parents=True)
            for item in manifest["components"]:
                content = item["role"].encode()
                (root / item["file"]).write_bytes(content)
                item["sha256"] = hashlib.sha256(content).hexdigest()
                item["size_bytes"] = len(content)
            (root / "manifest.json").write_text(json.dumps(manifest))
        with patch.object(inference, "ModelRunner", FakeRunner):
            for _ in range(2):
                classify_ships(self.images[:1], device="cpu", repo=repositories[0])
            self.assertEqual(len(FakeRunner.loads), 1)
            path = repositories[0] / "RS-Weights/P2Net/manifest.json"
            path.write_text(path.read_text() + "\n")
            classify_ships(self.images[:1], device="cpu", repo=repositories[0])
            self.assertEqual(len(FakeRunner.loads), 2)
            classify_ships(self.images[:1], device="cpu", repo=repositories[1])
            self.assertEqual(len(FakeRunner.loads), 3)

    def test_extreme_aspect_ratio_reports_image_index(self):
        thin = Path(self.temp.name) / "thin.png"
        Image.new("RGB", (1000, 1)).save(thin)
        with patch.object(inference, "ModelRunner", FakeRunner):
            with self.assertRaisesRegex(ValueError, r"images\[0\].*thin.png"):
                classify_ships([{"image_path": str(thin)}], device="cpu")

    def test_tied_scores_keep_first_class(self):
        def tied(runner, images):
            probabilities = torch.zeros(len(images), runner.spec["num_classes"])
            probabilities[:, :2] = .5
            return probabilities
        with patch.object(inference, "ModelRunner", FakeRunner), patch.object(FakeRunner, "probabilities", tied):
            result = classify_ships(self.images, device="cpu", top_k=2)
        self.assertTrue(all(row["class_index"] == 0 for row in result["predictions"]))

    def test_original_resize_golden_pixels(self):
        golden = json.loads((Path(__file__).parent / "resize-golden.json").read_text())
        for case in golden["cases"]:
            width, height, channels = case["width"], case["height"], case["channels"]
            shape = (height, width, channels) if channels == 3 else (height, width)
            array = np.arange(width * height * channels, dtype=np.uint8).reshape(shape)
            actual = np.asarray(customResize(Image.fromarray(array)))
            with self.subTest(case=case):
                self.assertEqual(hashlib.sha256(actual.tobytes()).hexdigest(), case["output_sha256"])

    def test_letterbox_and_tensor_scale(self):
        image = Image.new("RGB", (100, 50), (255, 127, 0))
        resized = np.asarray(customResize(image))
        self.assertEqual(resized.shape, (224, 224, 3))
        self.assertTrue((resized[:56] == 0).all())
        self.assertTrue((resized[56:168] == [255, 127, 0]).all())
        tensor = inference.image_tensor(image)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertAlmostEqual(tensor[1, 100, 100].item(), 127 / 255, places=6)
        with self.assertRaisesRegex(ValueError, "Unsupported image mode"):
            inference.image_tensor(Image.new("I", (16, 16)))


if __name__ == "__main__":
    unittest.main()
