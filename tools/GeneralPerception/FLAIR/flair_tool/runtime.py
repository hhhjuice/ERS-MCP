"""Native FLAIR aerial land-cover prediction for the LC aerial profile.

Replicates the upstream flair_hub LC aerial path (methods/FLAIR with the
config_modalities default where only AERIAL_RGBI is enabled): rasterio reads
bands [4, 1, 2] (NIR, R, G of the four-band aerial patch, native read_patch),
custom normalization with the published means/stds, the FLAIR_HUB_Model
monotemporal swin-base UPerNet forward at the native 512 patch size and argmax
over the 19-class LC head. The model reads the image size from the label slot
of its batch, so a same-shaped dummy label tensor is supplied exactly like the
native predict dataloader does; label values never influence outputs.
"""
import numpy as np
import torch

PATCH_SIZE = 512
AERIAL_CHANNELS = [4, 1, 2]
AERIAL_MEANS = [106.59, 105.66, 111.35]
AERIAL_STDS = [39.78, 52.23, 45.62]
NUM_CLASSES = 19

MULTITEMP_DEFAULTS = {
    "ref_date": "05-15",
    "encoder_widths": [64, 64, 64, 128],
    "decoder_widths": [32, 32, 64, 128],
    "out_conv": [32, 19],
    "str_conv_k": 3,
    "str_conv_s": 1,
    "str_conv_p": 1,
    "agg_mode": "att_group",
    "encoder_norm": "group",
    "n_head": 16,
    "d_model": 256,
    "d_k": 4,
    "pad_value": 0,
    "padding_mode": "reflect",
}


def build_config():
    modalities = ["AERIAL_RGBI", "AERIAL-RLT_PAN", "DEM_ELEV", "SPOT_RGBI", "SENTINEL2_TS", "SENTINEL1-ASC_TS",
                  "SENTINEL1-DESC_TS"]
    return {
        "modalities": {
            "inputs": {key: key == "AERIAL_RGBI" for key in modalities},
            "inputs_channels": {
                "AERIAL_RGBI": AERIAL_CHANNELS,
                "SPOT_RGBI": [4, 1, 2],
                "SENTINEL2_TS": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                "SENTINEL1-ASC_TS": [1, 2],
                "SENTINEL1-DESC_TS": [1, 2],
            },
            "aux_loss": {key: False for key in modalities},
            "modality_dropout": {key: 0 for key in modalities},
            "pre_processings": {
                "filter_sentinel2": True, "filter_sentinel2_max_cloud": 1, "filter_sentinel2_max_snow": 1,
                "filter_sentinel2_max_frac_cover": 0.05, "temporal_average_sentinel2": False,
                "temporal_average_sentinel1": False, "calc_elevation": True, "calc_elevation_stack_dsm": True,
                "use_augmentation": False,
            },
            "normalization": {
                "norm_type": "custom",
                "AERIAL_RGBI_means": AERIAL_MEANS, "AERIAL_RGBI_stds": AERIAL_STDS,
                "AERIAL-RLT_PAN_means": [125.92], "AERIAL-RLT_PAN_stds": [38.45],
                "SPOT_RGBI_means": [433.26, 508.75, 467.77, 1137.03], "SPOT_RGBI_stds": [312.76, 284.61, 226.02, 543.11],
                "DEM_ELEV_means": [311.06, 311.06], "DEM_ELEV_stds": [537.55, 537.55],
            },
        },
        "models": {
            "monotemp_model": {"arch": "swin_base_patch4_window12_384-upernet", "new_channels_init_mode": "random"},
            "multitemp_model": dict(MULTITEMP_DEFAULTS),
        },
        "labels": ["AERIAL_LABEL-COSIA"],
        "labels_configs": {"AERIAL_LABEL-COSIA": {"value_name": [f"class-{index:02d}" for index in range(NUM_CLASSES)]}},
    }


class FlairAerialPredictor:
    def __init__(self, checkpoint_path, device):
        from flair_hub.models.flair_model import FLAIR_HUB_Model

        self.device = torch.device(device)
        self.config = build_config()
        model = FLAIR_HUB_Model(self.config, {"AERIAL_RGBI": PATCH_SIZE})
        state = self._load_state(checkpoint_path)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or [key for key in missing if "multitemp" not in key and "SENTINEL" not in key]:
            raise ValueError(f"Checkpoint does not match the aerial profile: missing={missing[:4]} unexpected={unexpected[:4]}")
        model.to(self.device)
        model.eval()
        self.model = model

    @staticmethod
    def _load_state(checkpoint_path):
        from safetensors.torch import load_file

        state = dict(load_file(str(checkpoint_path)))
        if any(key.startswith("model.") for key in state):
            state = {key[len("model."):]: value for key, value in state.items() if key.startswith("model.")}
        return state

    @staticmethod
    def read_aerial(path):
        """Native read_patch + custom normalization for one four-band patch."""
        import rasterio

        with rasterio.open(path) as source:
            array = source.read(AERIAL_CHANNELS)
        normalized = array.astype(np.float64)
        for channel in range(normalized.shape[0]):
            normalized[channel] -= AERIAL_MEANS[channel]
            normalized[channel] /= AERIAL_STDS[channel]
        return normalized

    def predict(self, normalized):
        """normalized: (3, 512, 512) float array -> 19-class argmax map (512, 512)."""
        if normalized.shape != (3, PATCH_SIZE, PATCH_SIZE):
            raise ValueError(f"Aerial patches must decode to 3x{PATCH_SIZE}x{PATCH_SIZE}")
        tensor = torch.from_numpy(normalized).float().unsqueeze(0).to(self.device)
        label = torch.zeros(1, 1, PATCH_SIZE, PATCH_SIZE, device=self.device)
        with torch.no_grad():
            outputs, _aux = self.model({"AERIAL_RGBI": tensor, self.config["labels"][0]: label})
            logits = outputs[self.config["labels"][0]]
        if logits.shape != (1, NUM_CLASSES, PATCH_SIZE, PATCH_SIZE):
            raise ValueError("Unexpected model output shape")
        return torch.argmax(logits, dim=1)[0].cpu().numpy().astype("int64")
