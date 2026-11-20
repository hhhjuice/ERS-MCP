"""Native Pix2Poly single-image prediction, parameterized for device and profile.

Replicates methods/Pix2Poly/predict_*_coco_val_set.py for one image: the native
albumentations val transform (resize to 224x224, /255, tensor), argmax token
decoding via utils.test_generate with the native generation length, vertex
postprocess, permutation-to-polygon conversion, xy flip, pad-row removal and
the upstream area>50 polygon filter in the 224 domain. Polygons are then mapped
back to the input's continuous pixel grid. The missing upstream test_config.py
is restored by constructing the profile configuration in-process (see NOTICE).
"""
import numpy as np
import torch

IMG_SIZE = 224
NUM_BINS = 224
PATCH_SIZE = 8
NUM_PATCHES = int((IMG_SIZE // PATCH_SIZE) ** 2)
PROFILES = {
    "pix2poly-inria-v1": {"dataset": "inria_coco_224_negAug", "n_vertices": 192},
    "pix2poly-spacenet-v1": {"dataset": "spacenet_coco", "n_vertices": 192},
    "pix2poly-whu-v1": {"dataset": "whu_buildings_224_coco", "n_vertices": 144},
}
MODEL_NAME = "vit_small_patch8_224_dino"
MIN_POLYGON_AREA_224 = 50.0


class Pix2PolyExtractor:
    def __init__(self, model_id, checkpoint_path, device):
        from types import SimpleNamespace

        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        from pix2poly.config import CFG
        from pix2poly.tokenizer import Tokenizer
        from pix2poly.models.model import Decoder, Encoder, EncoderDecoder
        from pix2poly.utils import seed_everything

        seed_everything(42)
        n_vertices = PROFILES[model_id]["n_vertices"]
        self.model_id = model_id
        self.n_vertices = n_vertices
        self.device = torch.device(device)
        CFG.DEVICE = self.device  # upstream test_generate reads the module-level device
        self.tokenizer = Tokenizer(num_classes=1, num_bins=NUM_BINS, width=IMG_SIZE, height=IMG_SIZE,
                                   max_len=n_vertices * 2 + 2)
        self.cfg = SimpleNamespace(
            N_VERTICES=n_vertices, MAX_LEN=n_vertices * 2 + 2, NUM_PATCHES=NUM_PATCHES,
            SINKHORN_ITERATIONS=100, PAD_IDX=self.tokenizer.PAD_code, DEVICE=self.device,
            generation_steps=n_vertices * 2 + 1)
        encoder = Encoder(model_name=MODEL_NAME, pretrained=False, out_dim=256)
        decoder = Decoder(cfg=self.cfg, vocab_size=self.tokenizer.vocab_size, encoder_len=NUM_PATCHES,
                          dim=256, num_heads=8, num_layers=6)
        model = EncoderDecoder(cfg=self.cfg, encoder=encoder, decoder=decoder)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model
        self.transform = A.Compose([
            A.Resize(height=IMG_SIZE, width=IMG_SIZE),
            A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0], max_pixel_value=255.0),
            ToTensorV2(),
        ])

    def predict(self, image):
        """image: HxWx3 uint8 RGB array; returns native-filtered xy polygons in the 224 domain."""
        from pix2poly.utils import permutations_to_polygons, postprocess, test_generate

        transformed = self.transform(image=np.ascontiguousarray(image))["image"]
        if not transformed.dtype.is_floating_point:
            transformed = transformed.float()
        batch = transformed.unsqueeze(0)
        batch_preds, batch_confs, perm_preds = test_generate(
            self.model, batch, self.tokenizer, max_len=self.cfg.generation_steps, top_k=0, top_p=1)
        vertex_coords, _confs = postprocess(batch_preds, batch_confs, self.tokenizer)
        coords = []
        for entry in vertex_coords:
            coord = torch.from_numpy(entry) if entry is not None else torch.tensor([])
            padding = torch.ones((self.n_vertices - len(coord), 2)).fill_(self.tokenizer.PAD_code)
            coords.append(torch.cat([coord, padding], dim=0))
        batch_polygons = permutations_to_polygons(perm_preds, coords, out="torch")
        polygons = []
        for polygon in batch_polygons[0]:
            polygon = torch.fliplr(polygon)
            polygon = polygon[polygon[:, 0] != self.tokenizer.PAD_code]
            flat = polygon.view(-1).tolist()
            if len(flat) > 0:
                polygons.append([(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)])
        kept = []
        for polygon in polygons:
            if len(polygon) > 2 and _polygon_area(polygon) > MIN_POLYGON_AREA_224:
                kept.append(polygon)
        return kept


def _polygon_area(points):
    from shapely.geometry import Polygon as ShapelyPolygon

    return ShapelyPolygon(points).area
