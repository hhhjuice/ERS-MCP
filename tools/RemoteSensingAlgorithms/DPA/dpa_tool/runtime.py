"""Native DPA prediction pipeline, parameterized only for device and weight path.

Replicates methods/DPA/predict.py exactly for one image: PIL open +
convert('CMYK'), optional three-quarters nearest resize for the chengdu and
shanghai checkpoints, ToTensor scaling, upstream zero padding, 512 tiles with
stride 256, per-city normalization and argmax over classes 1: (24 classes,
class 0 excluded). Deployment adapters (device selection, checkpoint path) are
recorded in SOURCE.md; class indices are unchanged by them.
"""
from PIL import Image
import torch

PCH = 512
SRD = 256
GAP = int((PCH - SRD) / 2)
CITY_NORMALIZATION = {
    "wuhan": ([0.537, 0.375, 0.374, 0.370], [0.239, 0.237, 0.230, 0.229]),
    "chengdu": ([0.582, 0.359, 0.411, 0.372], [0.233, 0.244, 0.229, 0.229]),
    "shanghai": ([0.527, 0.430, 0.432, 0.406], [0.284, 0.269, 0.263, 0.260]),
    "beijing": ([0.520, 0.391, 0.416, 0.385], [0.247, 0.255, 0.241, 0.236]),
    "guangzhou": ([0.590, 0.286, 0.323, 0.308], [0.238, 0.238, 0.226, 0.225]),
}


class DpaPredictor:
    def __init__(self, city, checkpoint_path, device):
        from unet import UNet

        if city not in CITY_NORMALIZATION:
            raise ValueError("Unknown DPA city profile")
        mean, std = (torch.tensor(values, dtype=torch.float32).view(4, 1, 1) for values in CITY_NORMALIZATION[city])
        self.city = city
        self.device = torch.device(device)
        self.mean, self.std = mean.to(self.device), std.to(self.device)
        model = UNet(n_channels=4, n_classes=25, bilinear=True)
        import numpy as np
        import numpy.core.multiarray
        import numpy.dtypes
        torch.serialization.add_safe_globals(
            [np.dtype, numpy.dtypes.Float64DType, numpy.core.multiarray.scalar])
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model

    def predict(self, image):
        """image: PIL image already converted to CMYK at native decode size."""
        import numpy as np
        import torch.nn as nn
        from torchvision import transforms

        resized = self.city in {"chengdu", "shanghai"}
        width, height = image.size
        if resized:
            image = image.resize((int(width * 3 / 4), int(height * 3 / 4)), resample=Image.Resampling.NEAREST)
        array = transforms.ToTensor()(image)
        w, h = array.shape[2], array.shape[1]
        pad2 = int(((w - SRD) // SRD + 1) * SRD + PCH - w - (PCH - SRD) / 2)
        pad4 = int(((h - SRD) // SRD + 1) * SRD + PCH - h - (PCH - SRD) / 2)
        padded = nn.ZeroPad2d(padding=(GAP, pad2, GAP, pad4))(array)
        h_num, w_num = int((padded.shape[1] - PCH) / SRD + 1), int((padded.shape[2] - PCH) / SRD + 1)
        class_map = np.zeros((padded.shape[1], padded.shape[2]))
        for i in range(h_num):
            for j in range(w_num):
                patch = padded[:, i * SRD:i * SRD + PCH, j * SRD:j * SRD + PCH]
                patch = ((patch.to(self.device) - self.mean) / self.std).unsqueeze_(dim=0)
                with torch.no_grad():
                    output = self.model(patch)
                    output = torch.max(output[:, 1:, :, :], 1)[1].detach().cpu().numpy().squeeze(0)
                    output = output[GAP:GAP + SRD, GAP:GAP + SRD]
                class_map[GAP + i * SRD:GAP + SRD + i * SRD, GAP + j * SRD:GAP + SRD + j * SRD] = output
        class_map = class_map[GAP:GAP + h, GAP:GAP + w]
        if resized:
            preview = torch.from_numpy(class_map).unsqueeze(0).unsqueeze(0).float()
            class_map = torch.nn.functional.interpolate(
                preview, size=(height, width), mode="nearest").squeeze().long().numpy()
        return class_map.astype("int64")
