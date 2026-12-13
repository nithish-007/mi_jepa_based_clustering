from __future__ import annotations

import math
import random
import time

import lightning as L
import numpy as np
import torch

from src.config import fingerprint
from src.evaluation.metrics import recall_at_k
from src.inference.clustering import knn
from src.inference.scoring import PairScorer, fit_calibration
from src.losses.discrimination import discrimination_loss
from src.losses.invariance import supervised_contrastive_loss
from src.losses.preservation import preservation_loss
from src.models.network import ProductClusteringNet
from src.models.reference import attach_caches, build_reference_source
from src.training.gradient_diagnostics import GradientDiagnostics, compute_per_loss_gradients, compute_representation_drift, pcgrad

LOSS_NAMES = ("ijepa", "invariance", "discrimination", "preservation")


def model_fingerprint(config: dict) -> str:
    return fingerprint({"model": config["model"], "image_size": config["data"]["image_size"]})


class ProductClusteringModule(L.LightningModule):
    """Joint training of the I-JEPA branch, the invariance head and the discrimination head.

    - every objective has its own weight / start_epoch (/ optional linear ``end_weight``), so the
      stages in ``configs/train_stage*.yaml`` are just different weights and trainable blocks;
    - optional feature preservation against a frozen original-DINOv2 reference
      (``self.reference``, deliberately not a submodule: never in state_dict, optimizer or EMA);
    - representation drift vs. that reference is logged whenever the reference exists, even at
      preservation weight 0, so un-protected fine-tuning is measured the same way;
    - gradient-conflict diagnostics on the shared trainable backbone parameters, and an optional
      PCGrad mode (off by default) for the conflict ablation.

    Every validation epoch clusters the validation split exactly as evaluation does
    (kNN candidates, calibrated pair probability, union-find) and logs B-cubed F1,
    which is what early stopping and checkpoint selection monitor.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.cfg = config
        self.loss_cfg = config["loss"]
        self.net = ProductClusteringNet(config["model"], config["data"]["image_size"])
        # Snapshot of the *initial* (pretrained) weights, taken before any checkpoint is loaded.
        self.reference = build_reference_source(config, self.net.backbone)
        self.calibration: dict | None = None
        self.validation_diagnostics: dict | None = None
        self._val_batches: list[dict] = []
        diag_cfg = config.get("gradient_diagnostics") or {}
        self.surgery = diag_cfg.get("surgery", "none")
        if self.surgery not in ("none", "pcgrad"):
            raise ValueError("gradient_diagnostics.surgery must be none or pcgrad")
        self._grad_diag = GradientDiagnostics(self.net.backbone, every_n_steps=int(diag_cfg.get("every_n_steps", 0)))
        self._pcgrad_flat: torch.Tensor | None = None
        self._pcgrad_rng = torch.Generator().manual_seed(int(config["seed"]))
        self._epoch_clock: dict = {}
        self.run_fingerprints: dict = {}

    # ------------------------------------------------------------------ setup
    def setup(self, stage: str) -> None:
        if stage != "fit":
            return
        if self.surgery == "pcgrad" and int(self.cfg["trainer"].get("accumulate_grad_batches", 1)) != 1:
            raise ValueError("gradient_diagnostics.surgery: pcgrad requires trainer.accumulate_grad_batches: 1")
        datamodule = getattr(self.trainer, "datamodule", None)
        if self.reference is not None and self.reference.mode == "cache":
            attach_caches(self.reference, self.cfg, datamodule, self.device if self.device.type != "meta" else "cpu")
        self.run_fingerprints = {"model_fingerprint": model_fingerprint(self.cfg)}
        if self.reference is not None:
            self.run_fingerprints.update(self.reference.fingerprints())

    # ----------------------------------------------------------------- training
    def _weight(self, name: str) -> float:
        part = self.loss_cfg.get(name) or {}
        if self.current_epoch < int(part.get("start_epoch", 0)):
            return 0.0
        weight = float(part.get("weight", 0.0))
        end = part.get("end_weight")
        if end is not None and self._trainer is not None:
            progress = min(1.0, self.global_step / max(1, int(self.trainer.estimated_stepping_batches)))
            weight += (float(end) - weight) * progress
        return weight

    def _amp_scale(self) -> float:
        plugin = getattr(self.trainer, "precision_plugin", None)
        scaler = getattr(plugin, "scaler", None)
        return float(scaler.get_scale()) if scaler is not None and scaler.is_enabled() else 1.0

    def compute_losses(self, batch) -> tuple[dict[str, torch.Tensor], dict]:
        """Weighted active objectives ``{name: weight * loss}`` and the values to log.

        Shared by ``training_step``, ``scripts/diagnose_gradients.py`` and ``scripts/benchmark_memory.py``
        so that diagnostics always measure the exact training objective.
        """
        data, masks_context, masks_target = batch
        images, labels = data["image"], data["label"]
        ref = self.reference
        block_ids = ref.block_ids if ref is not None and ref.wants_blocks() else ()
        out = self.net(images, block_ids=block_ids, return_tokens=ref is not None and ref.wants_patch(),
                       return_prefix=ref is not None)
        logs: dict[str, torch.Tensor | float] = {}
        losses: dict[str, torch.Tensor] = {}  # weighted, one entry per active objective

        weight = self._weight("invariance")
        if weight:
            loss = supervised_contrastive_loss(out["z_inv"], labels, float(self.loss_cfg["invariance"]["temperature"]))
            losses["invariance"] = weight * loss
            logs["train/invariance_loss"] = loss

        weight = self._weight("discrimination")
        if weight:
            cfg = self.loss_cfg["discrimination"]
            energy = self.net.discrimination_head.energy_matrix(out["z_dis"])
            parts = discrimination_loss(energy, labels, float(cfg["margin"]), float(cfg["ranking_weight"]), float(cfg["bce_weight"]))
            losses["discrimination"] = weight * parts["loss"]
            logs.update({f"train/discrimination_{k}": v for k, v in parts.items()})

        weight = self._weight("ijepa")
        if weight and self.net.ijepa is not None:
            parts = self.net.ijepa(self.net.backbone, images, masks_context, masks_target)
            losses["ijepa"] = weight * parts["loss"]
            logs.update({f"train/ijepa_{k}": v for k, v in parts.items()})

        if ref is not None:
            if ref.reference._prefix_checked is None:
                ref.reference.verify_student_prefix(self.net.backbone)
            exact = ref.targets(out, data["index"], "train") if ref.mode == "online" else ref.monitor(out)
            logs.update({f"train/{k}": v for k, v in compute_representation_drift(out["pooled"], exact["cls"]).items()})
            weight = self._weight("preservation")
            if weight:
                targets = exact if ref.mode == "online" else ref.targets(out, data["index"], "train")
                loss, parts = preservation_loss(out, targets, ref.levels, ref.settings["loss_type"])
                losses["preservation"] = weight * loss
                logs["train/preservation_loss"] = loss
                logs.update({f"train/preservation_{k}": v for k, v in parts.items()})
                logs["train/preservation_weight"] = weight

        if not losses:
            raise RuntimeError(f"No loss is active at epoch {self.current_epoch}. Check loss.*.weight and start_epoch.")
        for name in LOSS_NAMES:
            logs[f"train/weight_{name}"] = float(self._weight(name)) if name in losses else 0.0
        return losses, logs

    def training_step(self, batch, batch_idx):
        labels = batch[0]["label"]
        losses, logs = self.compute_losses(batch)
        total = torch.stack(list(losses.values())).sum()
        logs["train/loss"] = total
        self.log_dict(logs, on_step=True, on_epoch=True, batch_size=len(labels))

        measure = self._grad_diag.should_measure(self.global_step) and len(losses) > 1
        if measure or (self.surgery == "pcgrad" and len(losses) > 1):
            scale = self._amp_scale()
            if measure:
                metrics, grads = self._grad_diag.measure(losses, scale, int(self.global_step), int(self.current_epoch))
                self.log_dict(metrics, on_step=True, on_epoch=False, batch_size=len(labels))
            else:
                grads = compute_per_loss_gradients(losses, self._grad_diag.params, scale=scale)
            if self.surgery == "pcgrad" and len(grads.vectors) > 1:
                self._pcgrad_flat = pcgrad(grads.vectors, self._pcgrad_rng)
        self._epoch_clock["images"] = self._epoch_clock.get("images", 0) + len(labels)
        return total

    def on_after_backward(self):
        """PCGrad mode: replace the shared-backbone gradient by the projected sum (heads untouched)."""
        if self._pcgrad_flat is None:
            return
        scale = self._amp_scale()  # .grad is still scaled here; the optimizer step unscales it
        params = self._grad_diag.params
        start = 0
        for _name, p in params:
            g = self._pcgrad_flat[start : start + p.numel()].view_as(p)
            start += p.numel()
            p.grad = (g * scale).to(p.dtype)
        self._pcgrad_flat = None

    def on_train_batch_end(self, outputs, batch, batch_idx):
        now = time.perf_counter()
        self._epoch_clock["busy"] = self._epoch_clock.get("busy", 0.0) + now - self._epoch_clock.get("mark", now)
        self._epoch_clock["mark"] = now

    def ema_momentum(self) -> float:
        ema = self.cfg["model"]["ijepa"]["ema"]
        total = max(1, int(self.trainer.estimated_stepping_batches))
        progress = min(1.0, self.global_step / total)
        if ema.get("schedule", "linear") == "cosine":
            progress = 0.5 * (1 - math.cos(math.pi * progress))
        return float(ema["start"]) + (float(ema["end"]) - float(ema["start"])) * progress

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        if self.net.ijepa is not None:
            momentum = self.ema_momentum()
            self.net.ijepa.update_target(self.net.backbone, momentum)
            self.log("train/ema_momentum", momentum, on_step=True, on_epoch=False)

    def on_before_optimizer_step(self, optimizer):
        every = int(self.cfg["mlflow"].get("log_grad_norm_every_n_steps", 0) or 0)
        if not every or self.global_step % every:
            return
        norms = {}
        blocks = self.net.backbone.vit.blocks
        for index in range(self.net.backbone.first_trainable, len(blocks)):
            norms[f"grad_norm/backbone_block_{index:02d}"] = _grad_norm(blocks[index])
        norms["grad_norm/invariance_head"] = _grad_norm(self.net.invariance_head)
        norms["grad_norm/discrimination_head"] = _grad_norm(self.net.discrimination_head)
        if self.net.ijepa is not None:
            norms["grad_norm/ijepa_predictor"] = _grad_norm(self.net.ijepa.predictor)
        self.log_dict(norms, on_step=True, on_epoch=False)

    def on_train_epoch_start(self):
        # busy = time spent fetching + running training batches; validation (run inside the epoch) is excluded
        self._epoch_clock = {"mark": time.perf_counter(), "busy": 0.0, "images": 0}
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def on_train_epoch_end(self):
        metrics = {}
        seconds = self._epoch_clock.get("busy", 0.0)
        if seconds > 0:
            metrics["perf/train_seconds"] = seconds
            metrics["perf/train_images_per_second"] = self._epoch_clock.get("images", 0) / seconds
        if torch.cuda.is_available() and self.device.type == "cuda":
            metrics["perf/peak_allocated_mb"] = torch.cuda.max_memory_allocated(self.device) / 2**20
            metrics["perf/peak_reserved_mb"] = torch.cuda.max_memory_reserved(self.device) / 2**20
        metrics.update(self._grad_diag.epoch_summary(int(self.current_epoch)))
        if self.reference is not None:
            metrics["reference/weight_checksum"] = self.reference.reference.assert_unchanged()
        if metrics:
            self.log_dict(metrics, on_step=False, on_epoch=True)
        self._log_grad_history()

    def _log_grad_history(self) -> None:
        logger = self.logger
        if logger is None or not hasattr(logger, "run_id") or not self._grad_diag.history:
            return
        import pandas as pd

        logger.experiment.log_text(logger.run_id, pd.DataFrame(self._grad_diag.history).to_csv(index=False),
                                   "gradient_diagnostics/cosine_history.csv")
        logger.experiment.log_text(logger.run_id, pd.DataFrame(self._grad_diag.norm_history).to_csv(index=False),
                                   "gradient_diagnostics/norm_history.csv")

    def configure_optimizers(self):
        cfg = self.cfg["optimizer"]
        groups = {}
        for name, parameter in self.net.named_parameters():
            if not parameter.requires_grad:
                continue
            part = "backbone" if name.startswith("backbone.") else "heads"
            decay = "no_decay" if parameter.ndim <= 1 or name.endswith(".bias") else "decay"
            groups.setdefault((part, decay), []).append(parameter)
        param_groups = [
            {
                "params": params,
                "lr": float(cfg["backbone_lr"] if part == "backbone" else cfg["head_lr"]),
                "weight_decay": float(cfg["weight_decay"]) if decay == "decay" else 0.0,
                "name": f"{part}_{decay}",
            }
            for (part, decay), params in groups.items()
        ]
        optimizer = torch.optim.AdamW(param_groups, betas=tuple(cfg.get("betas", (0.9, 0.999))))
        total = max(1, int(self.trainer.estimated_stepping_batches))
        warmup = int(round(float(cfg["warmup_epochs"]) * total / max(1, int(self.trainer.max_epochs))))
        floor = float(cfg.get("min_lr_ratio", 0.01))

        def schedule(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    # --------------------------------------------------------------- validation
    def _val_prefix(self) -> str:
        """``val`` during fit; ``val_init`` for the before-training validation run by the trainer."""
        fn = getattr(getattr(self._trainer, "state", None), "fn", None)
        return "val" if fn is None or str(getattr(fn, "value", fn)) == "fit" else "val_init"

    def validation_step(self, batch, batch_idx):
        out = self.net(batch["image"], return_prefix=self.reference is not None)
        entry = {
            "z_inv": out["z_inv"].float().cpu(),
            "z_dis": out["z_dis"].float().cpu(),
            "pooled": out["pooled"].float().cpu(),
            "label": batch["label"].cpu(),
        }
        if self.reference is not None:
            if self.reference.reference._prefix_checked is None:
                self.reference.reference.verify_student_prefix(self.net.backbone)
            entry["ref_pooled"] = self.reference.monitor(out)["cls"].float().cpu()
        self._val_batches.append(entry)

    def on_validation_epoch_end(self):
        batches, self._val_batches = self._val_batches, []
        if self.trainer.sanity_checking or not batches:
            return
        prefix = self._val_prefix()
        z_inv = torch.cat([b["z_inv"] for b in batches]).numpy()
        z_dis = torch.cat([b["z_dis"] for b in batches]).numpy()
        pooled = torch.cat([b["pooled"] for b in batches])
        labels = torch.cat([b["label"] for b in batches]).numpy()
        cluster_cfg = self.cfg["validation"]["clustering"]
        candidates = {"z_inv": z_inv, "pooled": pooled.numpy()}[cluster_cfg.get("candidate_embedding", "z_inv")]
        scorer = PairScorer(candidates, z_dis, self.net.discrimination_head, features=cluster_cfg.get("features", "cosine+energy"))
        calibration, diag = fit_calibration(scorer, labels, cluster_cfg, seed=int(self.cfg["seed"]))
        best = diag["best"]
        same = diag["edge_same"].astype(bool)
        feats = diag["edge_features"]
        metrics = {
            "bcubed_f1": best["bcubed_f1"],
            "bcubed_precision": best["bcubed_precision"],
            "bcubed_recall": best["bcubed_recall"],
            "pairwise_f1": best["pairwise_f1"],
            "pairwise_precision": best["pairwise_precision"],
            "pairwise_recall": best["pairwise_recall"],
            "nmi": best["nmi"],
            "ari": best["ari"],
            "cluster_count_ratio": best["cluster_count_ratio"],
            "false_merge_rate": best["false_merge_rate"],
            "false_split_rate": best["false_split_rate"],
            "unassigned_fraction": best["unassigned_fraction"],
            "oracle_bcubed_recall": best["oracle_bcubed_recall"],
            "threshold": calibration["threshold"],
            "threshold_at_grid_edge": float(calibration["threshold_at_grid_edge"]),
            "cal_bias": calibration["bias"],
            "pair_auc": diag["pair_auc"],
            "pair_auc_cosine_only": diag["pair_auc_cosine_only"],
            "candidate_recall": diag["candidate_recall_of_positives"],
            **{f"cal_weight_{n}": w for n, w in zip(calibration["features"], calibration["weights"])},
            **{f"{k}": v for k, v in recall_at_k(diag["neighbors"], labels).items()},
        }
        if calibration.get("linkage_threshold") is not None:
            metrics["linkage_threshold"] = calibration["linkage_threshold"]
        for col, name in enumerate(calibration["features"]):
            if same.any() and (~same).any():
                metrics[f"{name}_pos_mean"] = float(feats[same, col].mean())
                metrics[f"{name}_neg_mean"] = float(feats[~same, col].mean())
        if best["cluster_accuracy"] is not None:
            metrics["cluster_accuracy"] = best["cluster_accuracy"]
        metrics["pooled_recall_at_1"] = _recall_at_1(pooled, labels)
        if all("ref_pooled" in b for b in batches):
            reference = torch.cat([b["ref_pooled"] for b in batches])
            metrics.update(compute_representation_drift(pooled, reference))
            metrics["reference_recall_at_1"] = _recall_at_1(reference, labels)
            self.reference.reference.assert_unchanged()
        self.log_dict({f"{prefix}/{k}": float(v) for k, v in metrics.items()}, on_epoch=True)
        self.calibration = calibration
        self.validation_diagnostics = {**diag, "labels": labels, "epoch": int(self.current_epoch), "init": prefix == "val_init"}

    # -------------------------------------------------------------- checkpoints
    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["config"] = self.cfg
        checkpoint["model_fingerprint"] = model_fingerprint(self.cfg)
        checkpoint["calibration"] = self.calibration
        checkpoint["run_fingerprints"] = self.run_fingerprints
        logger = self.logger
        checkpoint["mlflow_run_id"] = getattr(logger, "run_id", None) if logger is not None else None
        np_state = np.random.get_state()  # plain types only: Lightning resumes with weights_only=True
        checkpoint["rng_states"] = {
            "python": random.getstate(),
            "numpy": [np_state[0], np_state[1].tolist(), int(np_state[2]), int(np_state[3]), float(np_state[4])],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "pcgrad": self._pcgrad_rng.get_state(),
        }
        checkpoint["gradient_diagnostics_history"] = self._grad_diag.history[-5000:]

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        saved = checkpoint.get("model_fingerprint")
        if saved and saved != model_fingerprint(self.cfg):
            raise RuntimeError(
                "The checkpoint was trained with a different model section or image_size in train.yaml. "
                "Restore those settings, or set checkpoint.resume: never to start a new run."
            )
        self.calibration = checkpoint.get("calibration")
        self._grad_diag.history = list(checkpoint.get("gradient_diagnostics_history") or [])
        states = checkpoint.get("rng_states")
        if states:
            random.setstate(states["python"])
            kind, key, pos, has_gauss, cached = states["numpy"]
            np.random.set_state((kind, np.asarray(key, dtype=np.uint32), pos, has_gauss, cached))
            torch.set_rng_state(states["torch"])
            if states.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(states["cuda"])
            self._pcgrad_rng.set_state(states["pcgrad"])


def _recall_at_1(features: torch.Tensor, labels: np.ndarray) -> float:
    z = torch.nn.functional.normalize(features.float(), dim=-1).numpy()
    neighbors, _ = knn(z, 1)
    return recall_at_k(neighbors, labels, ks=(1,))["recall_at_1"]


def _grad_norm(module: torch.nn.Module) -> float:
    squares = [p.grad.detach().float().norm() ** 2 for p in module.parameters() if p.grad is not None]
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.0
