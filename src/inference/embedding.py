"""Load a trained model (or the frozen-backbone baseline) and embed images."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.config import resolve_path
from src.data.dataset import ProductImageDataset
from src.data.datamodule import loader_kwargs
from src.data.transforms import eval_transform
from src.models.backbone import ViTBackbone
from src.models.network import ProductClusteringNet
from src.training.checkpoints import resolve_checkpoint


class FrozenBackboneBaseline(nn.Module):
    """Pretrained backbone with no training. ``z_inv`` is the normalised pooled feature; no energy head."""

    def __init__(self, backbone_cfg: dict, image_size: int):
        super().__init__()
        self.backbone = ViTBackbone({**backbone_cfg, "trainable_blocks": 0}, image_size)
        self.discrimination_head = None

    def forward(self, images):
        pooled = self.backbone(images)
        return {"pooled": pooled, "z_inv": F.normalize(pooled.float(), dim=-1), "z_dis": None}


@dataclass
class LoadedModel:
    name: str
    net: nn.Module
    data_cfg: dict
    checkpoint: Path | None
    calibration: dict | None
    train_config: dict | None

    @property
    def has_energy(self) -> bool:
        return getattr(self.net, "discrimination_head", None) is not None


def load_model(entry: dict, checkpoint_root: str, device: torch.device) -> LoadedModel:
    """``entry`` = {name, checkpoint: best | last | <path> | null, [backbone, data] for the baseline}."""
    name = entry["name"]
    path = resolve_checkpoint(entry.get("checkpoint"), resolve_path(checkpoint_root) / name)
    if path is None:
        data_cfg = entry["data"]
        net = FrozenBackboneBaseline(entry["backbone"], int(data_cfg["image_size"]))
        return LoadedModel(name, net.to(device).eval(), data_cfg, None, None, None)
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"]
    model_cfg = copy.deepcopy(config["model"])
    model_cfg["backbone"]["pretrained"] = False
    model_cfg["ijepa"]["enabled"] = False
    net = ProductClusteringNet(model_cfg, int(config["data"]["image_size"]))
    weights = {k[len("net."):]: v for k, v in state["state_dict"].items() if k.startswith("net.") and not k.startswith("net.ijepa.")}
    net.load_state_dict(weights, strict=True)
    return LoadedModel(name, net.to(device).eval(), config["data"], path, state.get("calibration"), config)


TTA_CROPS = ("center", "tl", "tr", "bl", "br")


def tta_views(images: torch.Tensor, tta: dict | None) -> list[torch.Tensor]:
    """Deterministic test-time views: the full image, plus crops of ``scale`` x the side resized back.

    ``tta = {scale: 0.85, crops: [center, tl, tr, bl, br]}``. The crops lie inside the training
    augmentation range (RandomResizedCrop scale 0.6-1.0), so every view is in distribution.
    """
    views = [images]
    if not tta:
        return views
    height, width = images.shape[-2:]
    scale = float(tta.get("scale", 0.85))
    ch, cw = int(round(height * scale)), int(round(width * scale))
    offsets = {"center": ((height - ch) // 2, (width - cw) // 2), "tl": (0, 0), "tr": (0, width - cw),
               "bl": (height - ch, 0), "br": (height - ch, width - cw)}
    for name in tta.get("crops", TTA_CROPS):
        top, left = offsets[name]
        crop = images[..., top : top + ch, left : left + cw]
        views.append(F.interpolate(crop, size=(height, width), mode="bicubic", align_corners=False))
    return views


@torch.inference_mode()
def extract_embeddings(model: LoadedModel, paths: list[Path], batch_size: int, num_workers: int,
                       device: torch.device, tta: dict | None = None) -> dict[str, np.ndarray]:
    """Embeddings of ``paths``. With ``tta`` every output is averaged over the views of ``tta_views``
    (``z_inv`` and ``z_dis`` are re-normalised after averaging); without it the result is unchanged."""
    dataset = ProductImageDataset(paths, None, eval_transform(model.data_cfg))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, **loader_kwargs(num_workers))
    outputs: dict[str, list] = {"pooled": [], "z_inv": [], "z_dis": []}
    use_amp = device.type == "cuda"
    for batch in loader:
        views = tta_views(batch["image"].to(device, non_blocking=True), tta)
        total: dict[str, torch.Tensor] = {}
        for view in views:
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model.net(view)
            for key in outputs:
                if out.get(key) is not None:
                    value = out[key].float()
                    total[key] = value if key not in total else total[key] + value
        for key, value in total.items():
            if len(views) > 1:
                value = value / len(views)
                if key in ("z_inv", "z_dis"):
                    value = F.normalize(value, dim=-1)
            outputs[key].append(value.cpu().numpy())
    return {k: np.concatenate(v) for k, v in outputs.items() if v}


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
