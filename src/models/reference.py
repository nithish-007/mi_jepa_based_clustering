"""Frozen original-DINOv2 reference used to measure and limit representation drift.

This is NOT the I-JEPA EMA target encoder:

    reference teacher   original pretrained weights, immutable, never updated by gradients or EMA
    I-JEPA EMA target   starts as a copy of the student and follows it by momentum updates

The reference is kept outside the ``nn.Module`` tree of the trained network, so it is not in
``state_dict()``, checkpoints, optimizer groups or Lightning's ``train()``/``eval()`` switching.

Two ways to obtain reference features:

    online  run the frozen teacher on the same augmented view as the student (exact, one extra
            no-grad forward of ViT-S per batch; levels: cls, intermediate, patch)
    cache   read features of the *un-augmented* image from a disk cache built once, in chunks
            (cheapest; the student's augmented view is pulled toward the canonical view's
            feature, so it also encourages augmentation invariance; levels: cls, intermediate)
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.config import resolve_path
from src.data.dataset import ProductImageDataset
from src.data.transforms import eval_transform
from src.models.backbone import ViTBackbone

CACHE_VERSION = 1
LEVELS = ("cls", "intermediate", "patch")


def preservation_settings(model_cfg: dict) -> dict | None:
    """Validated ``model.preservation`` section, or None when preservation is off."""
    cfg = model_cfg.get("preservation") or {}
    if not cfg.get("enabled", False):
        return None
    levels = list(cfg.get("levels") or ["cls"])
    unknown = set(levels) - set(LEVELS)
    if unknown:
        raise ValueError(f"model.preservation.levels has unknown entries {sorted(unknown)}; choose from {LEVELS}")
    source = cfg.get("source", "online")
    if source not in ("online", "cache"):
        raise ValueError("model.preservation.source must be online or cache")
    if source == "cache" and "patch" in levels:
        raise ValueError("Patch-level reference features are 196 x 384 per image and are not cached; use source: online")
    blocks = sorted({int(b) for b in cfg.get("intermediate_blocks") or []})
    if "intermediate" in levels:
        depth = int((model_cfg["backbone"].get("kwargs") or {}).get("depth", 12))
        n_trainable = int(model_cfg["backbone"]["trainable_blocks"])
        first_trainable = depth - n_trainable
        bad = [b for b in blocks if b < first_trainable]
        if not blocks or bad:
            raise ValueError(
                "model.preservation.intermediate_blocks must list block indices of trainable blocks "
                f"(>= {first_trainable} for trainable_blocks={first}); frozen blocks equal the reference by construction. Got {blocks}"
            )
    return {**cfg, "levels": levels, "source": source, "intermediate_blocks": blocks if "intermediate" in levels else []}


class FrozenReference:
    """The original pretrained backbone: eval mode, no gradients, no optimizer."""

    def __init__(self, backbone_cfg: dict, image_size: int, block_ids=()):
        cfg = copy.deepcopy(backbone_cfg)
        cfg.update({"trainable_blocks": 0, "grad_checkpointing": False, "pretrained": True})
        self.model = ViTBackbone(cfg, image_size).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.block_ids = tuple(sorted(int(b) for b in block_ids))
        self.checksum = self.weight_checksum()

    def to(self, device) -> "FrozenReference":
        self.model.to(device)
        return self

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def weight_checksum(self) -> float:
        """Sum of |w| in float64. Compared against the value at construction to prove immutability."""
        return float(sum(p.detach().double().abs().sum() for p in self.model.parameters()))

    def assert_unchanged(self) -> float:
        now = self.weight_checksum()
        if now != self.checksum:
            raise RuntimeError("The frozen reference teacher's weights changed during training. This must never happen.")
        return now

    @torch.no_grad()
    def features(self, images: torch.Tensor, patch: bool = False) -> dict[str, torch.Tensor]:
        self.model.eval()
        tokens, blocks = self.model.forward_with_blocks(images.to(self.device), block_ids=self.block_ids)
        out = {"cls": self.model.pool(tokens).float()}
        if self.block_ids:
            out["blocks"] = torch.stack([blocks[i][:, 0] for i in self.block_ids], dim=1).float()
        if patch:
            out["patch"] = tokens[:, self.model.num_prefix :].float()
        return out


def _sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def weights_identity(backbone_cfg: dict) -> str:
    path = resolve_path(backbone_cfg.get("checkpoint"))
    return f"file:{_sha256_file(path)}" if path is not None else f"hub:{backbone_cfg['name']}"


def cache_fingerprint(frame, backbone_cfg: dict, data_cfg: dict, block_ids) -> dict:
    """Everything the cached values depend on. Any change gives a new cache directory."""
    return {
        "version": CACHE_VERSION,
        "images_sha256": hashlib.sha256("\n".join(frame["image_path"].astype(str)).encode("utf-8")).hexdigest(),
        "n_images": int(len(frame)),
        "weights": weights_identity(backbone_cfg),
        "backbone": backbone_cfg["name"],
        "pooling": backbone_cfg.get("pooling", "cls"),
        "backbone_kwargs": backbone_cfg.get("kwargs") or {},
        "image_size": int(data_cfg["image_size"]),
        "resize": data_cfg.get("resize", "pad"),
        "block_ids": [int(b) for b in block_ids],
        "dtype": "float16",
    }


class ReferenceCache:
    """Memory-mapped ``(N, 1 + len(blocks), D)`` float16 table of canonical-view reference features."""

    def __init__(self, directory: Path, fingerprint: dict, n_blocks: int, dim: int):
        self.directory, self.fingerprint = directory, fingerprint
        self.shape = (fingerprint["n_images"], 1 + n_blocks, dim)
        self.table_path, self.meta_path = directory / "features.npy", directory / "meta.json"
        self._table = None

    @classmethod
    def path_for(cls, root: Path, split: str, fingerprint: dict) -> Path:
        digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:16]
        return root / f"{split}_{digest}"

    def _meta(self) -> dict:
        if self.meta_path.is_file():
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        return {"fingerprint": self.fingerprint, "done": 0}

    def is_complete(self) -> bool:
        if not (self.meta_path.is_file() and self.table_path.is_file()):
            return False
        meta = self._meta()
        return meta["fingerprint"] == self.fingerprint and meta["done"] == self.shape[0]

    def build(self, reference: FrozenReference, frame, root: Path, data_cfg: dict, batch_size: int,
              num_workers: int, chunk_images: int = 8192) -> None:
        """Fill the table chunk by chunk. Interrupted builds resume from ``done``; memory stays bounded."""
        self.directory.mkdir(parents=True, exist_ok=True)
        meta = self._meta()
        if meta["fingerprint"] != self.fingerprint:
            raise RuntimeError(f"{self.directory} holds a cache with a different fingerprint; refusing to reuse it")
        mode = "r+" if self.table_path.is_file() else "w+"
        table = np.lib.format.open_memmap(self.table_path, mode=mode, dtype=np.float16, shape=self.shape)
        dataset = ProductImageDataset.from_manifest(frame, root, eval_transform(data_cfg))
        start, started = int(meta["done"]), time.perf_counter()
        for chunk_start in range(start, self.shape[0], chunk_images):
            chunk = range(chunk_start, min(chunk_start + chunk_images, self.shape[0]))
            loader = DataLoader(Subset(dataset, list(chunk)), batch_size=batch_size, shuffle=False, num_workers=num_workers)
            row = chunk_start
            for batch in loader:
                feats = reference.features(batch["image"])
                parts = [feats["cls"].unsqueeze(1)] + ([feats["blocks"]] if "blocks" in feats else [])
                values = torch.cat(parts, dim=1).half().cpu().numpy()
                table[row : row + len(values)] = values
                row += len(values)
            table.flush()
            meta["done"] = row
            self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            rate = (row - start) / max(time.perf_counter() - started, 1e-9)
            print(f"reference cache {self.directory.name}: {row}/{self.shape[0]} ({rate:.0f} img/s)", flush=True)
        del table

    def load(self) -> "ReferenceCache":
        self._table = np.load(self.table_path, mmap_mode="r")
        return self

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        rows = np.sort(np.unique(indices.cpu().numpy()))
        position = {int(r): k for k, r in enumerate(rows)}
        block = torch.from_numpy(np.asarray(self._table[rows])).float()
        return block[[position[int(i)] for i in indices.cpu().numpy()]]


class ReferenceSource:
    """Gives the preservation loss and the drift metrics their reference features."""

    def __init__(self, settings: dict, reference: FrozenReference | None, caches: dict[str, ReferenceCache] | None,
                 fingerprints: dict):
        self.settings, self.reference, self.caches = settings, reference, caches or {}
        self.fingerprints = fingerprints
        self.levels = settings["levels"]
        self.block_ids = tuple(settings["intermediate_blocks"])

    @property
    def mode(self) -> str:
        return self.settings["source"]

    def wants_blocks(self) -> bool:
        return "intermediate" in self.levels

    def wants_patch(self) -> bool:
        return "patch" in self.levels

    def targets(self, images: torch.Tensor, indices: torch.Tensor, split: str, need_patch: bool | None = None) -> dict:
        need_patch = self.wants_patch() if need_patch is None else need_patch
        if self.mode == "online":
            if self.reference.device != images.device:
                self.reference.to(images.device)
            return self.reference.features(images, patch=need_patch)
        table = self.caches[split].lookup(indices).to(images.device)
        out = {"cls": table[:, 0]}
        if table.shape[1] > 1:
            out["blocks"] = table[:, 1:]
        return out

    def assert_unchanged(self) -> float | None:
        return self.reference.assert_unchanged() if self.reference is not None else None


def build_reference_source(config: dict, datamodule, device: torch.device) -> ReferenceSource | None:
    """Create the reference for ``train.yaml``; build or verify caches when ``source: cache``.

    ``datamodule`` must already be set up so the exact train/val image lists are known.
    """
    settings = preservation_settings(config["model"])
    if settings is None:
        return None
    backbone_cfg, data_cfg = config["model"]["backbone"], config["data"]
    reference = FrozenReference(backbone_cfg, data_cfg["image_size"], settings["intermediate_blocks"])
    caches, fingerprints = {}, {"reference_weights": weights_identity(backbone_cfg)}
    if settings["source"] == "cache":
        reference.to(device)
        root = resolve_path(settings.get("cache_dir", "data/cache/reference"))
        for split, frame in (("train", datamodule.train_frame), ("val", datamodule.val_frame)):
            fp = cache_fingerprint(frame, backbone_cfg, data_cfg, settings["intermediate_blocks"])
            cache = ReferenceCache(ReferenceCache.path_for(root, split, fp), fp, len(settings["intermediate_blocks"]), reference.model.embed_dim)
            if cache.is_complete():
                print(f"reference cache {split}: valid, reusing {cache.directory}", flush=True)
            else:
                print(f"reference cache {split}: building {len(frame)} images into {cache.directory}", flush=True)
                cache.build(reference, frame, datamodule.root, data_cfg, int(data_cfg["validation"]["batch_size"]),
                            int(data_cfg["validation"].get("num_workers", 0)))
            caches[split] = cache.load()
            fingerprints[f"reference_cache_{split}"] = cache.directory.name
        reference.to("cpu")
        torch.cuda.empty_cache()
        reference_kept = reference  # still needed for assert_unchanged only
    else:
        reference.to(device)
        reference_kept = reference
    return ReferenceSource(settings, reference_kept, caches, fingerprints)
