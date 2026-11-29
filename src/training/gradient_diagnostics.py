"""Gradient-conflict diagnostics and optional PCGrad for the shared backbone.

Each objective (I-JEPA, SupCon, EBM, preservation) is differentiated separately with
respect to the *shared trainable backbone parameters* using ``torch.autograd.grad``.
That never touches ``.grad``, so the ordinary summed-loss backward that follows in
Lightning is unchanged. Measuring costs one extra backward per objective, so it runs only
every ``gradient_diagnostics.every_n_steps`` steps.

Mixed precision: the loss is multiplied by the GradScaler's current scale before
differentiation (so small fp16 gradients do not underflow) and divided out in float32.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

EPS = 1e-12
MAX_HISTORY = 50_000


def group_name(param_name: str) -> str:
    """``vit.blocks.9.attn.qkv.weight`` -> ``block_09``; final norm -> ``norm``."""
    parts = param_name.split(".")
    if "blocks" in parts:
        return f"block_{int(parts[parts.index('blocks') + 1]):02d}"
    return "norm" if "norm" in parts else "other"


def shared_parameters(backbone: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(n, p) for n, p in backbone.named_parameters() if p.requires_grad]


@dataclass
class PerLossGradients:
    """Flat float32 gradient of each objective on the shared parameters, or the reason it is missing."""

    params: list[tuple[str, nn.Parameter]]
    vectors: dict[str, torch.Tensor] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)

    def slices(self) -> dict[str, list[tuple[int, int]]]:
        out, start = {}, 0
        for name, p in self.params:
            out.setdefault(group_name(name), []).append((start, start + p.numel()))
            start += p.numel()
        return out

    def unflatten(self, flat: torch.Tensor) -> list[torch.Tensor]:
        out, start = [], 0
        for _name, p in self.params:
            out.append(flat[start : start + p.numel()].view_as(p))
            start += p.numel()
        return out


def compute_per_loss_gradients(losses: dict[str, torch.Tensor], params: list[tuple[str, nn.Parameter]],
                               scale: float = 1.0) -> PerLossGradients:
    """Gradient of every loss on ``params``. ``retain_graph=True`` keeps the graph for the real backward."""
    result = PerLossGradients(params)
    tensors = [p for _n, p in params]
    for name, loss in losses.items():
        if loss is None or not loss.requires_grad:
            result.skipped[name] = "not connected to the graph"
            continue
        grads = torch.autograd.grad(loss * scale, tensors, retain_graph=True, allow_unused=True)
        if all(g is None for g in grads):
            result.skipped[name] = "no gradient reaches the shared parameters"
            continue
        flat = torch.cat([
            torch.zeros(p.numel(), device=p.device, dtype=torch.float32) if g is None else g.detach().float().flatten()
            for g, p in zip(grads, tensors)
        ]) / scale
        if not torch.isfinite(flat).all():
            result.skipped[name] = "non-finite gradient"
            continue
        result.vectors[name] = flat
    return result


def safe_cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    """None when either vector has (near) zero norm, so zero gradients are not reported as orthogonality."""
    na, nb = float(a.norm()), float(b.norm())
    if na < EPS or nb < EPS:
        return None
    return float((a * b).sum() / (na * nb))


class GradientDiagnostics:
    """Per-objective gradient geometry on the shared trainable backbone parameters.

    ``measure`` is read-only with respect to ``.grad`` (it uses ``torch.autograd.grad`` with
    ``retain_graph=True``), so the ordinary weighted-sum backward that follows is unchanged.
    """

    def __init__(self, backbone: nn.Module, every_n_steps: int = 0):
        self.every = int(every_n_steps)
        self.params = shared_parameters(backbone)
        self.history: list[dict] = []
        self.norm_history: list[dict] = []

    def should_measure(self, global_step: int) -> bool:
        return self.every > 0 and bool(self.params) and global_step % self.every == 0

    def measure(self, losses: dict[str, torch.Tensor], scale: float, step: int, epoch: int) -> tuple[dict, PerLossGradients]:
        grads = compute_per_loss_gradients(losses, self.params, scale=scale)
        metrics = self.summarize(grads, step, epoch)
        for name, vector in grads.vectors.items():
            if len(self.norm_history) < MAX_HISTORY:
                self.norm_history.append({"step": step, "epoch": epoch, "loss": name, "norm": float(vector.norm())})
        for name, reason in grads.skipped.items():
            metrics[f"grad_diag/skipped_{name}"] = 1.0
        return metrics, grads

    def epoch_summary(self, epoch: int) -> dict[str, float]:
        """Distribution of the pairwise cosines measured during ``epoch`` (whole shared parameter set)."""
        out = {}
        rows = [r for r in self.history if r["epoch"] == epoch and r["scope"] == "all"]
        for pair in sorted({r["pair"] for r in rows}):
            values = torch.tensor([r["cosine"] for r in rows if r["pair"] == pair], dtype=torch.float64)
            out.update({
                f"grad_diag_epoch/cos_{pair}_mean": float(values.mean()),
                f"grad_diag_epoch/cos_{pair}_p10": float(torch.quantile(values, 0.1)),
                f"grad_diag_epoch/cos_{pair}_p50": float(torch.quantile(values, 0.5)),
                f"grad_diag_epoch/cos_{pair}_p90": float(torch.quantile(values, 0.9)),
                f"grad_diag_epoch/cos_{pair}_frac_negative": float((values < 0).double().mean()),
                f"grad_diag_epoch/cos_{pair}_n": float(len(values)),
            })
        return out

    def summarize(self, grads: PerLossGradients, step: int, epoch: int) -> dict[str, float]:
        """Scalar metrics for MLflow; per-block and per-pair records are appended to ``history``."""
        metrics: dict[str, float] = {}
        names = sorted(grads.vectors)
        slices = grads.slices()
        for name in names:
            vector = grads.vectors[name]
            metrics[f"grad_diag/norm_{name}"] = float(vector.norm())
            for group, spans in slices.items():
                part = torch.cat([vector[a:b] for a, b in spans])
                metrics[f"grad_diag/norm_{name}/{group}"] = float(part.norm())
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                pair = f"{a}_vs_{b}"
                overall = safe_cosine(grads.vectors[a], grads.vectors[b])
                per_group = {}
                for group, spans in slices.items():
                    va = torch.cat([grads.vectors[a][s:e] for s, e in spans])
                    vb = torch.cat([grads.vectors[b][s:e] for s, e in spans])
                    cos = safe_cosine(va, vb)
                    if cos is not None:
                        per_group[group] = cos
                        metrics[f"grad_diag/cos_{pair}/{group}"] = cos
                        self._record(step, epoch, pair, group, cos)
                if overall is not None:
                    metrics[f"grad_diag/cos_{pair}"] = overall
                    self._record(step, epoch, pair, "all", overall)
                if per_group:
                    values = list(per_group.values())
                    metrics[f"grad_diag/conflict_block_fraction_{pair}"] = sum(v < 0 for v in values) / len(values)
                    metrics[f"grad_diag/cos_min_block_{pair}"] = min(values)
        metrics["grad_diag/skipped_losses"] = float(len(grads.skipped))
        return metrics

    def _record(self, step: int, epoch: int, pair: str, scope: str, cosine: float) -> None:
        if len(self.history) < MAX_HISTORY:
            self.history.append({"step": step, "epoch": epoch, "pair": pair, "scope": scope, "cosine": cosine})


def pcgrad(vectors: dict[str, torch.Tensor], generator: torch.Generator | None = None) -> torch.Tensor:
    """PCGrad (Yu et al., 2020): project each gradient off the others it conflicts with, then sum.

    For every objective i, visiting the others in random order, if g_i . g_j < 0 then
    g_i <- g_i - (g_i . g_j / |g_j|^2) g_j. The result is the sum of the projected gradients.
    """
    names = list(vectors)
    if len(names) == 1:
        return vectors[names[0]].clone()
    projected = {n: v.clone() for n, v in vectors.items()}
    for i in names:
        others = [n for n in names if n != i]
        order = torch.randperm(len(others), generator=generator).tolist() if generator is not None else range(len(others))
        for k in order:
            j = vectors[others[k]]
            dot = (projected[i] * j).sum()
            if dot < 0:
                projected[i] -= dot / (j.norm() ** 2 + EPS) * j
    return torch.stack(list(projected.values())).sum(dim=0)


def compute_representation_drift(student: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    """Cosine and L2 distance between unit-normalised student and reference features, per image."""
    s = F.normalize(student.float().detach(), dim=-1)
    r = F.normalize(reference.float().detach(), dim=-1)
    cosine = (s * r).sum(dim=-1)
    return {
        "drift/cosine_mean": float(cosine.mean()),
        "drift/cosine_min": float(cosine.min()),
        "drift/cosine_p05": float(torch.quantile(cosine, 0.05)),
        "drift/l2_mean": float((s - r).norm(dim=-1).mean()),
    }


def correlate_with_validation(history: list[dict], val_by_epoch: dict[str, dict[int, float]], pair: str, scope: str = "all"):
    """Spearman correlation across epochs between a pair's mean cosine and each validation series."""
    from scipy.stats import spearmanr

    per_epoch: dict[int, list[float]] = {}
    for row in history:
        if row["pair"] == pair and row["scope"] == scope:
            per_epoch.setdefault(row["epoch"], []).append(row["cosine"])
    out = {}
    for key, series in val_by_epoch.items():
        epochs = sorted(set(per_epoch) & set(series))
        if len(epochs) >= 4:
            x = [sum(per_epoch[e]) / len(per_epoch[e]) for e in epochs]
            y = [series[e] for e in epochs]
            if len(set(x)) > 1 and len(set(y)) > 1:
                rho = spearmanr(x, y).statistic
                if not math.isnan(rho):
                    out[key] = float(rho)
    return out
