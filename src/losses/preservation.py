"""Feature preservation against the frozen original DINOv2 reference.

L_preserve = mean over selected levels of  d(student_feature, reference_feature)

    cosine   1 - cos(normalize(s), normalize(r))          default; scale-free, in [0, 2]
    mse      mean squared error between unit-normalised vectors (= 2 - 2 cos, so a rescaled cosine)

levels
    cls            pooled CLS feature of the final block
    intermediate   CLS token after chosen *trainable* blocks (frozen blocks equal the reference already)
    patch          every final-block patch token (online reference only)

Limits: it constrains direction only, not norm; it anchors the student to the *reference's*
geometry, so a coefficient that is too large prevents the SKU-specific adaptation that
SupCon/EBM need. Tune the weight on validation, never assume 1.0.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_preservation_loss(student: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Works for (B, D), (B, L, D) and (B, N, D): normalises the last dimension, averages the rest."""
    s = F.normalize(student.float(), dim=-1)
    r = F.normalize(reference.float().detach(), dim=-1)
    return (1.0 - (s * r).sum(dim=-1)).mean()


def mse_preservation_loss(student: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    s = F.normalize(student.float(), dim=-1)
    r = F.normalize(reference.float().detach(), dim=-1)
    return ((s - r) ** 2).sum(dim=-1).mean() / 2.0


PRESERVATION_LOSSES = {"cosine": cosine_preservation_loss, "mse": mse_preservation_loss}


def preservation_loss(student: dict, reference: dict, levels: list[str], loss_type: str) -> tuple[torch.Tensor, dict]:
    """``student`` keys: pooled, block_cls, patch_tokens. ``reference`` keys: cls, blocks, patch."""
    fn = PRESERVATION_LOSSES[loss_type]
    pairs = {"cls": ("pooled", "cls"), "intermediate": ("block_cls", "blocks"), "patch": ("patch_tokens", "patch")}
    parts = {}
    for level in levels:
        s_key, r_key = pairs[level]
        parts[level] = fn(student[s_key], reference[r_key])
    total = torch.stack(list(parts.values())).mean()
    return total, parts
