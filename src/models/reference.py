"""Frozen original-DINOv2 reference used to measure and limit representation drift.

This is NOT the I-JEPA EMA target encoder:

    reference teacher   original pretrained weights, immutable, never updated by gradients or EMA
    I-JEPA EMA target   starts as a copy of the student and follows it by momentum updates

The reference is kept outside the ``nn.Module`` tree of the trained network, so it is not in
``state_dict()``, checkpoints, optimizer groups, EMA updates or Lightning's ``train()``/``eval()``.

Cheap exact reference ("suffix" reference)
------------------------------------------
The student is initialised from the same pretrained weights and its first ``12 - n`` blocks (plus
patch/position embeddings) are frozen, so the tokens entering block ``first_trainable`` are
bit-identical for student and original model. The reference therefore only needs its own frozen
copy of the last ``n`` blocks and the final norm: it continues from the student's (no-grad) prefix
tokens and produces exactly the original DINOv2 output for the same augmented view. With 2 trainable
blocks that is ~3.5M frozen parameters and two extra no-grad block evaluations per batch, instead
of a second full encoder in VRAM. A SHA-256 digest of the prefix weights is taken at construction
and re-checked against the student, so the shortcut can never silently become inexact.

Sources
-------
    online  suffix reference on the same augmented view as the student (exact; levels cls,
            intermediate, patch). Default.
    cache   features of the *un-augmented* image from a disk cache built once, in bounded chunks.
            Cheapest at train time, but the student's augmented view is pulled toward the canonical
            view's feature, which mixes preservation with augmentation invariance (levels cls,
            intermediate only). Kept as an option; not the default.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.config import resolve_path
from src.data.dataset import ProductImageDataset
from src.data.transforms import eval_transform
from src.models.backbone import ViTBackbone

CACHE_VERSION = 2
LEVELS = ("cls", "intermediate", "patch")


def preservation_settings(config: dict, num_blocks: int) -> dict | None:
    """Validated top-level ``preservation`` section, or None when there is nothing to preserve.

    ``num_blocks`` is the student's depth. With ``trainable_blocks: 0`` the backbone cannot drift,
    so no reference is built.
    """
    cfg = config.get("preservation") or {}
    if not cfg.get("enabled", False):
        return None
    n_trainable = int(config["model"]["backbone"]["trainable_blocks"])
    if n_trainable == 0:
        return None
    levels = list(cfg.get("levels") or ["cls"])
    unknown = set(levels) - set(LEVELS)
    if unknown:
        raise ValueError(f"preservation.levels has unknown entries {sorted(unknown)}; choose from {LEVELS}")
    source = cfg.get("source", "online")
    if source not in ("online", "cache"):
        raise ValueError("preservation.source must be online or cache")
    if source == "cache" and "patch" in levels:
        raise ValueError("Patch-level reference features are not cached (196 x 384 per image); use source: online")
    loss_type = cfg.get("loss_type", "cosine")
    if loss_type not in ("cosine", "mse"):
        raise ValueError("preservation.loss_type must be cosine or mse")
    first_trainable = num_blocks - n_trainable
    blocks = sorted({int(b) for b in cfg.get("intermediate_blocks") or []})
    if "intermediate" in levels:
        bad = [b for b in blocks if not first_trainable <= b < num_blocks - 1]
        if not blocks or bad:
            raise ValueError(
                "preservation.intermediate_blocks must list trainable blocks other than the last one "
                f"(indices {first_trainable}..{num_blocks - 2} for trainable_blocks={n_trainable}); frozen blocks equal "
                f"the reference by construction and the last block is the 'cls' level. Got {blocks}"
            )
    return {**cfg, "levels": levels, "source": source, "loss_type": loss_type,
            "intermediate_blocks": blocks if "intermediate" in levels else []}


def tensor_digest(named: list[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in named:
        digest.update(name.encode())
        digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class FrozenReference:
    """Immutable copy of the student's *initial* (pretrained) weights. Not an ``nn.Module`` attribute."""

    def __init__(self, student: ViTBackbone, block_ids=(), keep_full: bool = False):
        snapshot = copy.deepcopy(student).cpu().eval()
        for parameter in snapshot.parameters():
            parameter.requires_grad = False
        self.first_trainable = snapshot.first_trainable
        self.num_prefix = snapshot.num_prefix
        self.pooling = snapshot.pooling
        self.block_ids = tuple(sorted(int(b) for b in block_ids))
        self.prefix_digest = tensor_digest(snapshot.prefix_parameters())
        self.weights_digest = tensor_digest(list(snapshot.state_dict().items()))
        self.suffix = nn.ModuleList(list(snapshot.vit.blocks[self.first_trainable :])).eval()
        self.norm = snapshot.vit.norm
        self.full = snapshot if keep_full else None  # only needed to build a feature cache
        self._checksum = self.weight_checksum()
        self._prefix_checked: str | None = None

    # -- immutability ----------------------------------------------------------------------------
    def modules(self) -> list[nn.Module]:
        """The modules used during training (``full`` exists only while a cache is being built)."""
        return [self.suffix, self.norm]

    def parameters(self):
        for module in self.modules():
            yield from module.parameters()

    def weight_checksum(self) -> float:
        return float(sum(p.detach().double().abs().sum() for p in self.parameters()))

    def assert_unchanged(self) -> float:
        now = self.weight_checksum()
        if now != self._checksum or any(p.requires_grad or p.grad is not None for p in self.parameters()):
            raise RuntimeError("The frozen reference teacher changed or received gradients. This must never happen.")
        return now

    def verify_student_prefix(self, student: ViTBackbone) -> None:
        """The suffix shortcut is exact only while the student's prefix equals the original weights."""
        if student.first_trainable != self.first_trainable:
            raise RuntimeError("Student trainable_blocks changed after the reference was built")
        digest = tensor_digest(student.prefix_parameters())
        if digest != self.prefix_digest:
            raise RuntimeError(
                "The student's frozen prefix differs from the original weights, so the suffix reference would be "
                "wrong. Was the student resumed from a checkpoint trained with more trainable blocks?"
            )
        self._prefix_checked = digest

    # -- features ----------------------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return next(self.suffix.parameters()).device

    def to(self, device) -> "FrozenReference":
        for module in (self.suffix, self.norm):
            module.to(device)
        return self

    def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens[:, 0] if self.pooling == "cls" else tokens[:, self.num_prefix :].mean(dim=1)

    @torch.no_grad()
    def features_from_prefix(self, prefix_tokens: torch.Tensor, patch: bool = False) -> dict[str, torch.Tensor]:
        """Original-model features for the student's input, continuing from the shared frozen prefix."""
        if prefix_tokens.device != self.device:
            self.to(prefix_tokens.device)
        x, captured = prefix_tokens.detach(), {}
        for offset, block in enumerate(self.suffix):
            x = block(x)
            if self.first_trainable + offset in self.block_ids:
                captured[self.first_trainable + offset] = x
        tokens = self.norm(x)
        out = {"cls": self._pool(tokens).float()}
        if self.block_ids:
            out["blocks"] = torch.stack([captured[i][:, 0] for i in self.block_ids], dim=1).float()
        if patch:
            out["patch"] = tokens[:, self.num_prefix :].float()
        return out

    @torch.no_grad()
    def features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Full forward of the original model (used to build the disk cache)."""
        if self.full is None:
            raise RuntimeError("Build FrozenReference(keep_full=True) to run the full original model")
        self.full.eval()
        tokens, blocks = self.full.forward_with_blocks(images.to(next(self.full.parameters()).device), block_ids=self.block_ids)
        out = {"cls": self.full.pool(tokens).float()}
        if self.block_ids:
            out["blocks"] = torch.stack([blocks[i][:, 0] for i in self.block_ids], dim=1).float()
        return out


def cache_fingerprint(frame, reference: FrozenReference, backbone_cfg: dict, data_cfg: dict) -> dict:
    """Everything the cached values depend on. Any change gives a new cache directory."""
    return {
        "version": CACHE_VERSION,
        "images_sha256": hashlib.sha256("\n".join(frame["image_path"].astype(str)).encode("utf-8")).hexdigest(),
        "n_images": int(len(frame)),
        "reference_weights": reference.weights_digest,
        "backbone": backbone_cfg["name"],
        "pooling": reference.pooling,
        "image_size": int(data_cfg["image_size"]),
        "resize": data_cfg.get("resize", "pad"),
        "transform": "eval_transform",
        "block_ids": list(reference.block_ids),
        "dtype": "float16",
    }


class ReferenceCache:
    """Memory-mapped ``(N, 1 + len(blocks), D)`` float16 table of canonical-view reference features."""

    def __init__(self, directory: Path, fingerprint: dict, n_blocks: int, dim: int):
        self.directory, self.fingerprint = Path(directory), fingerprint
        self.shape = (fingerprint["n_images"], 1 + n_blocks, dim)
        self.table_path, self.meta_path = self.directory / "features.npy", self.directory / "meta.json"
        self._table = None

    @classmethod
    def path_for(cls, root: Path, split: str, fingerprint: dict) -> Path:
        digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:16]
        return Path(root) / f"{split}_{digest}"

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
              num_workers: int, chunk_images: int = 8192, device="cpu") -> None:
        """Fill the table chunk by chunk. Interrupted builds resume from ``done``; memory stays bounded."""
        self.directory.mkdir(parents=True, exist_ok=True)
        meta = self._meta()
        if meta["fingerprint"] != self.fingerprint:
            raise RuntimeError(f"{self.directory} holds a cache with a different fingerprint; refusing to reuse it")
        reference.full.to(device)
        mode = "r+" if self.table_path.is_file() else "w+"
        table = np.lib.format.open_memmap(self.table_path, mode=mode, dtype=np.float16, shape=self.shape)
        dataset = ProductImageDataset.from_manifest(frame, root, eval_transform(data_cfg))
        start, started = int(meta["done"]), time.perf_counter()
        for chunk_start in range(start, self.shape[0], chunk_images):
            chunk = range(chunk_start, min(chunk_start + chunk_images, self.shape[0]))
            loader = DataLoader(Subset(dataset, list(chunk)), batch_size=batch_size, shuffle=False, num_workers=num_workers)
            row = chunk_start
            for batch in loader:
                with torch.autocast(torch.device(device).type, dtype=torch.float16, enabled=torch.device(device).type == "cuda"):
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
        reference.full.to("cpu")
        del table

    def load(self) -> "ReferenceCache":
        if not self.is_complete():
            raise RuntimeError(f"Reference cache {self.directory} is incomplete or stale")
        self._table = np.load(self.table_path, mmap_mode="r")
        return self

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        rows = np.asarray(indices.cpu().numpy(), dtype=np.int64)
        order = np.argsort(rows, kind="stable")
        values = np.asarray(self._table[rows[order]])  # sorted reads are friendlier to the memmap
        out = np.empty_like(values)
        out[order] = values
        return torch.from_numpy(out.astype(np.float32))


class ReferenceSource:
    """Gives the preservation loss and the drift metrics their reference features."""

    def __init__(self, settings: dict, reference: FrozenReference, caches: dict[str, ReferenceCache] | None = None):
        self.settings, self.reference, self.caches = settings, reference, caches or {}
        self.levels = settings["levels"]
        self.block_ids = tuple(settings["intermediate_blocks"])

    @property
    def mode(self) -> str:
        return self.settings["source"]

    def wants_blocks(self) -> bool:
        return "intermediate" in self.levels

    def wants_patch(self) -> bool:
        return "patch" in self.levels

    def fingerprints(self) -> dict:
        out = {"reference_weights_sha256": self.reference.weights_digest[:16],
               "reference_prefix_sha256": self.reference.prefix_digest[:16]}
        out.update({f"reference_cache_{split}": cache.directory.name for split, cache in self.caches.items()})
        return out

    def targets(self, student_out: dict, indices: torch.Tensor | None, split: str) -> dict:
        if self.mode == "online":
            return self.reference.features_from_prefix(student_out["prefix_tokens"], patch=self.wants_patch())
        device = student_out["pooled"].device
        table = self.caches[split].lookup(indices).to(device)
        out = {"cls": table[:, 0]}
        if table.shape[1] > 1:
            out["blocks"] = table[:, 1:]
        return out

    def monitor(self, student_out: dict) -> dict:
        """Exact same-view reference CLS for drift metrics, whatever the loss source is."""
        return self.reference.features_from_prefix(student_out["prefix_tokens"])


def build_reference_source(config: dict, student: ViTBackbone) -> ReferenceSource | None:
    """Snapshot the student's initial weights as the frozen reference. Call before any training step."""
    settings = preservation_settings(config, student.num_blocks)
    if settings is None:
        return None
    reference = FrozenReference(student, settings["intermediate_blocks"], keep_full=settings["source"] == "cache")
    return ReferenceSource(settings, reference)


def attach_caches(source: ReferenceSource, config: dict, datamodule, device) -> None:
    """Build (or verify and reuse) the train/val reference caches for ``source: cache``."""
    if source.mode != "cache":
        return
    backbone_cfg, data_cfg = config["model"]["backbone"], config["data"]
    root = resolve_path(source.settings.get("cache_dir", "data/cache/reference"))
    for split, frame in (("train", datamodule.train_frame), ("val", datamodule.val_frame)):
        fp = cache_fingerprint(frame, source.reference, backbone_cfg, data_cfg)
        cache = ReferenceCache(ReferenceCache.path_for(root, split, fp), fp, len(source.block_ids),
                               source.reference.norm.normalized_shape[0])
        if cache.is_complete():
            print(f"reference cache {split}: valid, reusing {cache.directory}", flush=True)
        else:
            print(f"reference cache {split}: building {len(frame)} images into {cache.directory}", flush=True)
            cache.build(source.reference, frame, datamodule.root, data_cfg, int(data_cfg["validation"]["batch_size"]),
                        int(data_cfg["validation"].get("num_workers", 0)), device=device)
        source.caches[split] = cache.load()
    source.reference.full = None  # the suffix is all that training needs from here on
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
