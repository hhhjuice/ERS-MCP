"""SCA-CoNet architecture and deterministic single-chip preprocessing."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

CLASS_NAMES = (
    "2S1", "BMP2", "BRDM_2", "BTR70", "BTR_60",
    "D7", "T62", "T72", "ZIL131", "ZSU_23_4",
)


class SCABlock(nn.Module):
    def __init__(self, in_channels, alpha_init=1.0, beta_init=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1, in_channels, 1, 1), alpha_init))
        self.beta = nn.Parameter(torch.full((1, in_channels, 1, 1), beta_init))
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // 4, in_channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True) + 1e-6
        threshold = mean + self.alpha * std
        mask = self.sigmoid((x - threshold) / (self.beta * std + 1e-6))
        filtered = x * mask
        batch, channels, _, _ = filtered.size()
        avg = filtered.mean(dim=(2, 3)).view(batch, channels)
        maximum = filtered.view(batch, channels, -1).max(dim=2)[0].view(batch, channels)
        channel_weights = self.sigmoid(self.fc(avg) + self.fc(maximum)).view(batch, channels, 1, 1)
        attended = filtered * channel_weights
        spatial = torch.cat([
            torch.max(attended, dim=1, keepdim=True)[0],
            torch.mean(attended, dim=1, keepdim=True),
        ], dim=1)
        return x + attended * self.sigmoid(self.spatial_conv(spatial))


class PositionalEncoding2D(nn.Module):
    def __init__(self, channels, height, width):
        super().__init__()
        pe = torch.zeros(channels, height, width)
        d_model = channels // 2
        pe_x = torch.zeros(d_model, height, width)
        pe_y = torch.zeros(d_model, height, width)
        div_term = torch.exp(torch.arange(0.0, d_model, 2.0) * -(math.log(10000.0) / d_model))
        pos_w = torch.arange(0.0, width).unsqueeze(1)
        pe_x[0::2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
        pe_x[1::2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
        pos_h = torch.arange(0.0, height).unsqueeze(1)
        pe_y[0::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
        pe_y[1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
        pe[0:d_model, :, :] = pe_x
        pe[d_model:2 * d_model, :, :] = pe_y
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe


class SCACoNet(nn.Module):
    def __init__(self, num_classes=10, embed_dim=128, num_heads=4, num_layers=2):
        super().__init__()
        self.conv_stage = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), SCABlock(32),
            nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), SCABlock(64),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True), SCABlock(128),
            nn.Conv2d(128, embed_dim, 3, 2, 1, bias=False), nn.BatchNorm2d(embed_dim), nn.ReLU(inplace=True), SCABlock(embed_dim),
        )
        self.pos_encoding = PositionalEncoding2D(embed_dim, 8, 8)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2,
            dropout=0.1, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.projection_head = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(inplace=True), nn.Linear(embed_dim, 64))
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x, mode="classify"):
        features = self.pos_encoding(self.conv_stage(x))
        batch, channels, _, _ = features.size()
        tokens = features.view(batch, channels, -1).transpose(1, 2)
        representation = self.transformer(tokens).mean(dim=1)
        if mode == "features":
            return representation
        if mode == "project":
            return nn.functional.normalize(self.projection_head(representation), p=2, dim=1)
        return self.classifier(representation)


class MSTAREngine:
    def __init__(self, device, checkpoint):
        self.device = device
        self.model = SCACoNet(num_classes=10).to(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @staticmethod
    def read_image(path):
        with Image.open(path) as image:
            source_mode = image.mode
            source_format = image.format
            width, height = image.size
            dtype = np.asarray(image).dtype.name
            grayscale = image.convert("L")
            resized = grayscale.resize((128, 128), Image.Resampling.BILINEAR)
            array = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).unsqueeze(0).unsqueeze(0)
        return tensor, {"width": width, "height": height, "source_mode": source_mode,
                        "stored_dtype": dtype, "source_format": source_format}

    @torch.inference_mode()
    def predict(self, tensor):
        return torch.softmax(self.model(tensor.to(self.device), mode="classify"), dim=1)[0].float().cpu().numpy()
