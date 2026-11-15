"""Exercise real graph extraction, spatial indexing and topology collation on CPU."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from samroad_tool.runtime import RoadNetworkEngine


class TinyNetwork:
    """Replace expensive learned inference; red pixels supply keypoint scores."""

    def __init__(self):
        self.topology_shapes = []
        self.valid_counts = []

    def infer_masks_and_img_features(self, batch):
        masks = torch.zeros((*batch.shape[:3], 2), dtype=torch.float32)
        masks[..., 0] = batch[..., 0] / 255.0
        return masks, torch.zeros((len(batch), 1, 1, 1))

    def infer_toponet(self, features, points, pairs, valid):
        batch_size, point_count = points.shape[:2]
        assert features.shape[0] == batch_size
        assert pairs.shape == (batch_size, point_count, 16, 2)
        assert valid.shape == (batch_size, point_count, 16)
        # The real network indexes both endpoints before applying the mask.
        for batch_index in range(batch_size):
            points[batch_index][pairs[batch_index].long()]
        assert torch.all(pairs[..., 0][valid] != pairs[..., 1][valid])
        self.topology_shapes.append(tuple(pairs.shape))
        self.valid_counts.append(valid.sum(dim=(1, 2)).tolist())
        # Invalid slots deliberately receive high scores too: no padded edge
        # may escape the runtime's mask when aggregating the returned graph.
        return torch.ones((*valid.shape, 1))


def run_graph(monkeypatch, counts, radius=100.0):
    engine = object.__new__(RoadNetworkEngine)
    engine.device = torch.device("cpu")
    engine.config = SimpleNamespace(
        PATCH_SIZE=64, SAMPLE_MARGIN=64, INFER_PATCHES_PER_EDGE=1,
        INFER_BATCH_SIZE=len(counts), MAX_NEIGHBOR_QUERIES=16,
        NEIGHBOR_RADIUS=radius, TOPO_THRESHOLD=0.5,
        ITSC_THRESHOLD=0.5, ROAD_THRESHOLD=0.5,
        ITSC_NMS_RADIUS=0.1, ROAD_NMS_RADIUS=0.1,
    )
    engine.net = TinyNetwork()
    # Exercise the normal multi-patch collation on CPU without allocating CUDA.
    monkeypatch.setattr(engine, "_batch_size", lambda: len(counts))
    image = np.zeros((64, 64 * len(counts), 3), dtype=np.uint8)
    for patch_index, count in enumerate(counts):
        image[4, patch_index * 64 + np.arange(1, count + 1), 0] = 255
    return engine.predict(image), engine.net


def edge_coordinates(result):
    points = result["nodes_xy"]
    return {
        (tuple(points[source]), tuple(points[target]))
        for source, target in result["edges"]
    }


@pytest.mark.parametrize("count,edge_count", [(2, 2), (6, 30), (16, 240), (17, 272), (18, 288)])
def test_sparse_and_dense_patches_only_return_real_neighbour_edges(monkeypatch, count, edge_count):
    result, network = run_graph(monkeypatch, [count])
    assert result["nodes_xy"].shape == (count, 2)
    edges = edge_coordinates(result)
    assert len(edges) == edge_count
    if count <= 17:
        expected = {
            ((float(source), 4.0), (float(target), 4.0))
            for source in range(1, count + 1)
            for target in range(1, count + 1)
            if source != target
        }
        assert edges == expected
    else:
        assert ((1.0, 4.0), (2.0, 4.0)) in edges
        assert ((1.0, 4.0), (18.0, 4.0)) not in edges
        assert ((18.0, 4.0), (1.0, 4.0)) not in edges
    assert network.valid_counts == [[edge_count]]


@pytest.mark.parametrize("count", [0, 1])
def test_empty_and_singleton_graphs_have_no_edges(monkeypatch, count):
    result, network = run_graph(monkeypatch, [count])
    assert result["nodes_xy"].shape == (count, 2)
    assert result["edges"].shape == (0, 2)
    assert network.valid_counts == ([] if count == 0 else [[0]])


@pytest.mark.parametrize("count", [6, 18])
def test_points_without_neighbours_inside_radius_have_no_edges(monkeypatch, count):
    result, network = run_graph(monkeypatch, [count], radius=0.5)
    assert result["nodes_xy"].shape == (count, 2)
    assert result["edges"].shape == (0, 2)
    assert network.valid_counts == [[0]]


def test_radius_masks_only_missing_neighbours(monkeypatch):
    result, network = run_graph(monkeypatch, [6], radius=1.1)
    expected = {
        ((float(source), 4.0), (float(target), 4.0))
        for source in range(1, 7)
        for target in range(1, 7)
        if abs(source - target) == 1
    }
    assert edge_coordinates(result) == expected
    assert network.valid_counts == [[10]]


def test_mixed_sparse_empty_singleton_dense_patches_collate_in_one_batch(monkeypatch):
    result, network = run_graph(monkeypatch, [6, 0, 1, 18])
    assert result["nodes_xy"].shape == (25, 2)
    assert result["edges"].shape == (318, 2)
    assert network.topology_shapes == [(4, 18, 16, 2)]
    assert network.valid_counts == [[30, 0, 0, 288]]
    for source, target in edge_coordinates(result):
        assert int(source[0]) // 64 == int(target[0]) // 64
