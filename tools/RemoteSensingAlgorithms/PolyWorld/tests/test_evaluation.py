"""Regression for the historical omission of nonempty-GT zero predictions."""
import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("polyworld_maintenance_evaluation",
    Path(__file__).resolve().parents[1] / "scripts/evaluate.py")
maintenance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(maintenance)
evaluate = maintenance.evaluate


def fixture(tmp_path, records):
    ring = [2, 2, 8, 2, 8, 8, 2, 8]
    truth = {"images": [{"id": index, "width": 10, "height": 10} for index in (1, 2)],
             "annotations": [{"image_id": index, "segmentation": [ring]} for index in (1, 2)]}
    source = tmp_path / "gt.json"
    source.write_text(json.dumps(truth))
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("".join(json.dumps(row) + "\n" for row in records))
    return SimpleNamespace(ground_truth=source, expected_images=2, predictions=predictions,
                           allow_subset=False, output_dir=tmp_path / "evaluation")


def test_all_gt_images_include_completed_zero_prediction(tmp_path):
    ring = [2, 2, 8, 2, 8, 8, 2, 8]
    args = fixture(tmp_path, [{"image_id": 1, "polygons": [ring]}, {"image_id": 2, "polygons": []}])
    evaluate(args)
    summary = json.loads((args.output_dir / "evaluation-summary.json").read_text())
    assert summary["is_full_split"] and summary["n_images"] == 2
    assert summary["zero_prediction_nonempty_gt_images"] == 1
    assert summary["mean_iou"] == pytest.approx(0.5)
    assert summary["mean_c_iou"] == pytest.approx(0.5)


def test_missing_execution_record_cannot_be_scored_as_complete(tmp_path):
    args = fixture(tmp_path, [{"image_id": 1, "polygons": []}])
    with pytest.raises(ValueError, match="Every ground-truth image"):
        evaluate(args)
    assert not args.output_dir.exists()


def test_duplicate_prediction_records_are_rejected(tmp_path):
    args = fixture(tmp_path, [{"image_id": 1, "polygons": []}, {"image_id": 1, "polygons": []}])
    with pytest.raises(ValueError, match="Duplicate or unknown"):
        evaluate(args)


@pytest.mark.parametrize("closures", [0, 1, 2])
def test_closed_and_open_predictions_have_identical_complexity(tmp_path, closures):
    ring = [2, 2, 8, 2, 8, 8, 2, 8]
    predicted = ring + ring[:2] * closures
    args = fixture(tmp_path, [{"image_id": index, "polygons": [predicted]} for index in (1, 2)])
    evaluate(args)
    summary = json.loads((args.output_dir / "evaluation-summary.json").read_text())
    assert summary["mean_iou"] == pytest.approx(1)
    assert summary["mean_c_iou"] == pytest.approx(1)
    assert summary["evaluator_version"] == "2.0.0"
    assert "trailing" in summary["vertex_count_policy"]


def test_vertex_count_preserves_internal_duplicates():
    ring = [0, 0, 3, 0, 3, 3, 0, 0, 0, 3, 0, 0]
    assert maintenance.ring_vertex_count(ring) == 5
    assert maintenance.ring_vertex_count([]) == 0


def test_multi_ring_gt_closure_does_not_change_mask_or_count():
    import numpy as np
    left = [1, 1, 4, 1, 4, 4, 1, 4]
    right = [6, 6, 9, 6, 9, 9, 6, 9]
    a, count_a = maintenance.polygon_mask([[left, right]], 10, 10)
    b, count_b = maintenance.polygon_mask([[left + left[:2], right + right[:2] * 2]], 10, 10)
    assert count_a == count_b == 8
    np.testing.assert_array_equal(a, b)


def test_empty_gt_and_empty_prediction_keep_perfect_score(tmp_path):
    args = fixture(tmp_path, [{"image_id": index, "polygons": []} for index in (1, 2)])
    truth = json.loads(args.ground_truth.read_text())
    truth["annotations"] = []
    args.ground_truth.write_text(json.dumps(truth))
    evaluate(args)
    summary = json.loads((args.output_dir / "evaluation-summary.json").read_text())
    assert summary["mean_iou"] == summary["mean_c_iou"] == 1
