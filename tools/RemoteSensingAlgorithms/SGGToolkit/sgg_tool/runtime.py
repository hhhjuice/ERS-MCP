"""RPCM HBB SGDet scene-graph inference over the vendored SGG-ToolKit engine.

The engine stack is the vendored ``maskrcnn_benchmark`` (torch 2.0 port with
compiled ``_C`` ops), the vendored ``lib_mmdet`` replacement of mmdet and the
locally built mmcv-full 1.7.2 wheel; see SOURCE.md and scripts/build_mmcv.py
for the exact recipe. The model is the frozen ``LHBB_RPCM_SGDet`` checkpoint
driven in SGDet mode: object boxes come from the Swin-L detector over sliding
1024 px patches, and the RPCM relation head produces subject-predicate-object
triples. The upstream engine hard-codes CUDA in its forward path, so this
predictor refuses CPU devices with a structured error.

The vendored data pipeline normally requires the STAR HDF5 ground truth; this
runtime fabricates the minimal driver inputs instead (one full-image dummy
annotation per pipeline branch, mirroring VGDataset.RS_get_groundtruth), which
also yields the exact resize factors the upstream batch() computes from real
ground-truth boxes. Object and relation vocabularies stay opaque positional
placeholders pending acceptance review.
"""
from __future__ import annotations

import copy
import sys
import tempfile
import threading
from pathlib import Path

TOOL_DIR = Path(__file__).resolve().parents[1]
_LOCK = threading.Lock()

# sgdet profile options mirroring scripts/LHBB_RPCM_sgdet_train.sh
_BASE_OPTS = (
    "Type", "Large_RS_HBB",
    "filter_method", "PPG",
    "Sema_F", False,
    "MODEL.ROI_RELATION_HEAD.USE_GT_BOX", False,
    "MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL", False,
    "MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS", False,
    "MODEL.ROI_RELATION_HEAD.PREDICTOR", "RPCM",
    "DTYPE", "float32",
)

# test-time pipelines copied from the vendored VGDataset HBB branch; both are
# MultiScaleFlipAug-shaped because the engine's batch() unwraps img_metas[0]
_NORMALIZE = {"mean": [123.675, 116.28, 103.53], "std": [58.395, 57.12, 57.375], "to_rgb": True}
PIPELINE_DETECT = [
    {"type": "LoadImageFromFile"},
    {"type": "LoadAnnotations", "with_bbox": True},
    {"type": "MultiScaleFlipAug", "img_scale": (1024, 1024), "flip": False, "transforms": [
        {"type": "Resize", "keep_ratio": True},
        {"type": "RandomFlip"},
        {"type": "Normalize", **_NORMALIZE},
        {"type": "Pad", "size_divisor": 32},
        {"type": "DefaultFormatBundle"},
        {"type": "Collect", "keys": ["img", "gt_bboxes", "gt_labels"]},
    ]},
]
PIPELINE_FULL = [
    {"type": "LoadImageFromFile"},
    {"type": "LoadAnnotations", "with_bbox": True},
    {"type": "MultiScaleFlipAug", "scale_factor": 1.0, "flip": False, "transforms": [
        {"type": "Normalize", **_NORMALIZE},
        {"type": "Pad", "size_divisor": 32},
        {"type": "DefaultFormatBundle"},
        {"type": "Collect", "keys": ["img", "gt_bboxes", "gt_labels"]},
    ]},
]

ENGINE_PENDING_MESSAGE = (
    "The SGG engine environment is not built in this package version; the vendored "
    "maskrcnn_benchmark sources require a compiled extension stack (see SOURCE.md, "
    "'pending engine build'). Deploy the engine environment before calling inference."
)


def _bootstrap_engine_path():
    """Make the vendored engine importable ahead of any venv-installed copies."""
    for entry in (str(TOOL_DIR / "lib_mmdet"), str(TOOL_DIR)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import torch  # noqa: F401  loads libc10 ahead of the compiled _C extension


def require_local_word_vectors(root, dimension):
    """Block the upstream network fallback before constructing the model."""
    from rs_tool_contracts.execution import ToolFailure

    stem = Path(root) / f"glove.6B.{int(dimension)}d"
    if not any(Path(str(stem) + suffix).is_file() for suffix in (".pt", ".txt")):
        raise ToolFailure("MODEL_ASSET_ERROR", "Required local word vectors are missing",
                          "Prepare all verified deployment assets before retrying.")


class RpcmSceneGraphPredictor:
    """Loads the vendored SGDet engine lazily and maps one RGB scene to triples."""

    def __init__(self, components, device):
        import torch
        from rs_tool_contracts.execution import ToolFailure

        if device.type != "cuda":
            raise ToolFailure(
                "DEVICE_UNAVAILABLE",
                "The compiled STAR engine runs on CUDA only; CPU execution is not implemented",
                "Deploy the tool with RS_TOOL_DEVICE set to an available cuda:N device.")
        # The vendored forward path pins tensors to the default CUDA device, so
        # the requested GPU is exposed as cuda:0 for this whole process (set
        # before any CUDA context is created; one GPU per backend process).
        import os

        index = device.index if device.index is not None else 0
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(index))
        device = torch.device("cuda:0")

        with _LOCK:
            _bootstrap_engine_path()
            import torch
            from rs_tool_contracts.execution import ToolFailure

            # Import mmdet ahead of the detector module: the vendored mmdet's
            # faster_rcnn subclasses TwoStageDetector_RS_HBB, so the registry
            # cycle only resolves in this order.
            from mmdet.models import build_detector  # noqa: F401
            import maskrcnn_benchmark.modeling.detector.two_stage_RS_HBB  # noqa: F401 registers the detector
            from maskrcnn_benchmark.config import cfg
            from mmcv import Config


            weights_dir = components["checkpoint-sgg-hbb"].parent
            # The vendored engine shares one global yacs config (modules import
            # the singleton directly), so the profile is merged in place like
            # the upstream scripts do rather than into a private clone.
            cfg.merge_from_file(str(TOOL_DIR / "configs" / "e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml"))
            cfg.merge_from_list(list(_BASE_OPTS) + [
                "GLOVE_DIR", str(weights_dir / "glove"),
                "MODEL.DEVICE", f"cuda:{device.index or 0}",
                "OUTPUT_DIR", str(weights_dir),
            ])
            require_local_word_vectors(cfg.GLOVE_DIR, cfg.MODEL.ROI_RELATION_HEAD.EMBED_DIM)
            cfg.freeze()

            mm_config = Config.fromfile(str(TOOL_DIR / "configs" / "RSHBB" / "STAR_hbb_sgdet.py"))
            mm_config.model["ori_cfg"] = cfg
            model = build_detector(mm_config.model, train_cfg=mm_config.get("train_cfg"),
                                   test_cfg=mm_config.get("test_cfg"))
            # The released checkpoint predates the vendored rename of the two
            # autoencoder filters (CF -> PPG); remap so the trained weights load.
            raw = torch.load(str(components["checkpoint-sgg-hbb"]), map_location="cpu")
            state = {key.replace("roi_heads.relation.CF_HBB.", "roi_heads.relation.PPG_HBB.")
                        .replace("roi_heads.relation.CF.", "roi_heads.relation.PPG."): value
                     for key, value in raw["state_dict"].items()}
            report = model.load_state_dict(state, strict=False)
            if report.unexpected_keys:
                raise RuntimeError(f"checkpoint carries unexpected keys: {report.unexpected_keys[:5]}")
            self._classes = list(raw.get("meta", {}).get("CLASSES", ()))
            self._scene_dir = Path(tempfile.mkdtemp(prefix="sgg-scenes-"))
            model.to(device).eval()
            self._cfg = cfg
            self._model = model
            self._device = device

    def _pipeline_inputs(self, image_rgb):
        """Fabricate the driver dictionaries the vendored pipelines expect.

        The engine loader always reads pixels from disk, so the decoded RGB
        scene is staged as a temporary PNG next to a one-box annotation whose
        full-image box reproduces the resize factors upstream derives from the
        first ground-truth box.
        """
        import numpy as np

        width, height = image_rgb.size
        self._scene_path = self._scene_dir / f"scene-{threading.get_ident()}.png"
        image_rgb.save(self._scene_path, format="PNG")
        # Inset by an eighth of each side: the engine derives its resize
        # factors from the ratio target1.box/target.box, and a box anchored at
        # the origin would make that ratio 0/0.
        inset_x, inset_y = max(width // 8, 1), max(height // 8, 1)
        dummy = np.array([[float(inset_x), float(inset_y),
                           float(width - inset_x - 1), float(height - inset_y - 1)]], dtype=np.float32)
        annotation = {
            "bboxes": dummy,
            "labels": np.array([0], dtype=np.int64),
            "bboxes_ignore": np.zeros((0, 4), dtype=np.float32),
            "labels_ignore": np.array([], dtype=np.int64),
        }
        return {"img_info": {"filename": self._scene_path.name, "height": height, "width": width},
                "ann_info": annotation, "img_prefix": str(self._scene_dir), "bbox_fields": [],
                "mask_fields": [], "seg_fields": []}

    @staticmethod
    def _unwrap(field):
        """Collect yields DataContainer directly, MultiScaleFlipAug wraps a list."""
        return field[0].data if isinstance(field, list) else field.data

    @staticmethod
    def _groundtruth(data, evaluation=False):
        """Mirror VGDataset.RS_get_groundtruth for the fabricated annotation."""
        import torch
        from maskrcnn_benchmark.structures.bounding_box import BoxList

        boxes = RpcmSceneGraphPredictor._unwrap(data["gt_bboxes"])
        height, width = RpcmSceneGraphPredictor._unwrap(data["img"]).shape[1:]
        target = BoxList(boxes, (width, height), "xyxy")
        target.add_field("labels", RpcmSceneGraphPredictor._unwrap(data["gt_labels"]).long().cpu())
        target.add_field("data", data)
        relation = torch.zeros((len(target), len(target)), dtype=torch.int64)
        target.add_field("relation", relation, is_triplet=True)
        if evaluation:
            target.add_field("relation_tuple", torch.zeros((0, 3), dtype=torch.long))
        return target

    def _forward(self, image_rgb):
        import torch
        from maskrcnn_benchmark.structures.image_list import to_image_list

        from mmdet.datasets.pipelines import Compose

        results = self._pipeline_inputs(image_rgb)
        data = Compose(PIPELINE_DETECT)(copy.deepcopy(results))
        data1 = Compose(PIPELINE_FULL)(copy.deepcopy(results))
        detect_image = self._unwrap(data["img"])
        full_image = self._unwrap(data1["img"])
        if detect_image.ndim != 3 or full_image.ndim != 3:
            raise RuntimeError("the engine pipeline did not produce a single-image batch")
        target = self._groundtruth(data)
        target1 = self._groundtruth(data1, evaluation=True)
        target.add_field("target1", target1)
        target.add_field("data1", data1)
        images = to_image_list(detect_image, 0)
        full_images = to_image_list(full_image, 0)
        with torch.no_grad():
            output = self._model(images.to(self._device), [target.to(self._device)],
                                 logger=None, sgd_data=[full_images, [target1.to(self._device)]])
        return output[0].to("cpu"), data1

    def predict(self, image_rgb, score_threshold):
        from rs_tool_contracts.execution import ToolFailure

        try:
            result, _ = self._forward(image_rgb)
        except ToolFailure:
            raise
        except Exception as error:
            raise ToolFailure("INFERENCE_FAILED",
                              f"The SGDet engine failed on this scene: {type(error).__name__}: {error}",
                              "Check that the input is a decodable RGB scene within the supported size range.") from error

        if not result.has_field("rel_pair_idxs") or len(result) == 0:
            return []
        pairs = result.get_field("rel_pair_idxs")
        rel_probs = result.get_field("pred_rel_scores")
        boxes = result.bbox
        width, height = image_rgb.size
        labels = result.get_field("pred_labels")
        scores = result.get_field("pred_scores")
        triplets = []
        for index, (subject, obj) in enumerate(pairs.tolist()):
            relation_scores = rel_probs[index, 1:]
            relation_index = int(relation_scores.argmax())
            subject_score = float(scores[subject])
            object_score = float(scores[obj])
            score = float(relation_scores[relation_index]) * subject_score * object_score
            if score < score_threshold:
                continue
            clip = lambda low, high, value: min(max(float(value), low), high)  # noqa: E731
            triplets.append({
                "subject_class": f"class-{int(labels[subject]):02d}",
                "object_class": f"class-{int(labels[obj]):02d}",
                "predicate": f"predicate-{relation_index + 1:02d}",
                "score": score,
                "subject_box_xyxy": [clip(0, width - 1, boxes[subject][0]), clip(0, height - 1, boxes[subject][1]),
                                     clip(0, width - 1, boxes[subject][2]), clip(0, height - 1, boxes[subject][3])],
                "object_box_xyxy": [clip(0, width - 1, boxes[obj][0]), clip(0, height - 1, boxes[obj][1]),
                                    clip(0, width - 1, boxes[obj][2]), clip(0, height - 1, boxes[obj][3])],
            })
        triplets.sort(key=lambda row: row["score"], reverse=True)
        return triplets
