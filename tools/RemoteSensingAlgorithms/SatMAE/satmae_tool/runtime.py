"""Native SatMAE finetuned-model forward pass, parameterized for device and profile.

Replicates the upstream evaluation path of methods/SatMAE main_finetune.py
(--eval --resume) for one sample at a time.

RGB profile (CustomDatasetFromImages): ToTensor, per-channel Normalize with
the upstream fMoW statistics, bicubic Resize to 256, CenterCrop 224, then the
finetuned ViT-L forward and softmax scores over the 62 trained outputs.

Temporal profile (CustomDatasetFromImagesTemporal): per image ToTensor and
Scale(224) (shorter edge), the native three-image alignment crop, then a
deterministic center 224x224 crop in place of the upstream eval-time
RandomCrop (identity when already 224x224), per-image Normalize and stacking;
timestamps follow the native encoding [year-2002, month-1, hour]. A single
image is replicated across all three slots (native fallback); two images map
to [first, second, second] (native single-companion pattern).
"""
import torch

FMOW_MEAN = [0.4182007312774658, 0.4214799106121063, 0.3991275727748871]
FMOW_STD = [0.28774282336235046, 0.27541765570640564, 0.2764017581939697]
INPUT_SIZE = 224
NUM_CLASSES = 62
MIN_YEAR = 2002


def _eval_transform():
    from torchvision import transforms

    # verbatim eval branch of util/datasets.py SatelliteDataset.build_transform
    interpolation = transforms.InterpolationMode.BICUBIC
    size = int(INPUT_SIZE / (224 / 256))
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(FMOW_MEAN, FMOW_STD),
        transforms.Resize(size, interpolation=interpolation),
        transforms.CenterCrop(INPUT_SIZE),
    ])


def parse_timestamp(text):
    """Native parse_timestamp: 'YYYY-MM-DDTHH' -> (year-2002, month-1, hour)."""
    year, month, hour = int(text[0:4]), int(text[5:7]), int(text[11:13])
    return (year - MIN_YEAR, month - 1, hour)


class SatmaeClassifier:
    def __init__(self, model_id, checkpoint_path, device):
        self.model_id = model_id
        self.device = torch.device(device)
        self.transform = _eval_transform()
        head_classes = 1000  # upstream README: released checkpoints need --nb_classes 1000 (legacy)
        if model_id == "satmae-fmow-rgb-v1":
            from satmae.models_vit import vit_large_patch16

            model = vit_large_patch16(patch_size=16, img_size=INPUT_SIZE, in_chans=3,
                                      num_classes=head_classes, drop_path_rate=0.1, global_pool=True)
        elif model_id == "satmae-fmow-temporal-v1":
            from satmae.models_vit_temporal import vit_large_patch16

            model = vit_large_patch16(num_classes=head_classes, drop_path_rate=0.1, global_pool=True)
        else:
            raise ValueError("Unknown SatMAE model profile")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        state_dict = checkpoint.get("model", checkpoint.get("state_dict"))
        if state_dict is None:
            raise ValueError("Checkpoint contains neither 'model' nor 'state_dict'")
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        self.model = model

    def predict_rgb(self, image):
        """One PIL image -> 62 softmax scores (first 62 trained head outputs)."""
        with torch.no_grad():
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            logits = self.model(tensor)[:, :NUM_CLASSES]
            return torch.softmax(logits, dim=-1)[0].cpu().numpy()

    def _temporal_tensor(self, series):
        from torchvision import transforms

        scale = transforms.Resize(INPUT_SIZE)
        to_tensor = transforms.ToTensor()
        normalize = transforms.Normalize(FMOW_MEAN, FMOW_STD)
        images = [entry[0] for entry in series]
        if len(images) == 1:
            images = [images[0], images[0], images[0]]
            timestamps = [series[0][1]] * 3
        elif len(images) == 2:
            images = [images[0], images[1], images[1]]
            timestamps = [series[0][1], series[1][1], series[1][1]]
        else:
            timestamps = [entry[1] for entry in series]
        scaled = [scale(to_tensor(image)) for image in images]
        widths = [tensor.shape[2] for tensor in scaled]
        heights = [tensor.shape[1] for tensor in scaled]
        if all(value > INPUT_SIZE for value in widths):
            bound = min(widths)
            stacked = [tensor[..., :bound] for tensor in scaled]
        elif all(value > INPUT_SIZE for value in heights):
            bound = min(heights)
            stacked = [tensor[..., :bound, :] for tensor in scaled]
        else:
            single = scaled[0]
            stacked = [single, single, single]
            timestamps = [timestamps[0]] * 3
        prepared = []
        for tensor in stacked:
            top = max((tensor.shape[1] - INPUT_SIZE) // 2, 0)
            left = max((tensor.shape[2] - INPUT_SIZE) // 2, 0)
            tensor = tensor[:, top:top + INPUT_SIZE, left:left + INPUT_SIZE]
            prepared.append(normalize(tensor))
        sample = torch.stack(prepared, dim=0)  # (3, 3, 224, 224)
        stamps = torch.tensor([list(stamp) for stamp in timestamps], dtype=torch.long)  # (3, 3)
        return sample, stamps

    def predict_temporal(self, series):
        """One to three (PIL image, timestamp) pairs of one AOI -> 62 softmax scores."""
        if not 1 <= len(series) <= 3:
            raise ValueError("A temporal series needs one to three images")
        sample, stamps = self._temporal_tensor(series)
        with torch.no_grad():
            logits = self.model(sample.unsqueeze(0).to(self.device), stamps.unsqueeze(0).to(self.device))[:, :NUM_CLASSES]
            return torch.softmax(logits, dim=-1)[0].cpu().numpy()
