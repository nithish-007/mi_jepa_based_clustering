"""Per-objective gradient conflict on the shared trainable backbone, measured on real training batches.

    python scripts/diagnose_gradients.py                                   # pretrained init, configs/train.yaml (final design, no I-JEPA)
    python scripts/diagnose_gradients.py model.ijepa.enabled=true loss.ijepa.weight=1.0 diagnose.checkpoint=checkpoints/ijepa_ebm_vits14/epoch_000-bcubed_f1_0.8486.ckpt
    (the model is built from the config, so an I-JEPA checkpoint needs I-JEPA switched on)
    python scripts/diagnose_gradients.py configs/train_stage3_jepa.yaml diagnose.batches=40 loss.preservation.weight=1.0

Uses ProductClusteringModule.compute_losses (the exact training objective) and torch.autograd.grad,
so nothing is trained. Writes results/gradient_diagnostics/<tag>.csv and prints a summary.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _to(batch, device):
    data, context, target = batch
    data = {k: v.to(device, non_blocking=True) for k, v in data.items()}
    return data, [m.to(device) for m in context], [m.to(device) for m in target]


def diagnose(config: dict):
    import time

    import pandas as pd
    import torch

    from src.config import resolve_path
    from src.data.datamodule import ProductDataModule
    from src.training.gradient_diagnostics import compute_representation_drift
    from src.training.module import ProductClusteringModule

    opts = config.get("diagnose") or {}
    n_batches, scale = int(opts.get("batches", 30)), float(opts.get("amp_scale", 2.0**14))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(config["seed"]))
    module = ProductClusteringModule(config)  # the reference snapshot is taken here, from the pretrained weights
    checkpoint = opts.get("checkpoint")
    tag = opts.get("tag") or (Path(checkpoint).stem if checkpoint else f"init_{config['experiment']['name']}")
    if checkpoint:
        state = torch.load(resolve_path(checkpoint), map_location="cpu", weights_only=False)
        weights = {k[len("net."):]: v for k, v in state["state_dict"].items() if k.startswith("net.")}
        missing, unexpected = module.net.load_state_dict(weights, strict=False)
        if unexpected or [m for m in missing if not m.startswith("ijepa.")]:
            raise RuntimeError(f"checkpoint does not match the config: missing={missing[:5]} unexpected={unexpected[:5]}")
    module.to(device).train()
    if module.reference is not None:
        module.reference.reference.verify_student_prefix(module.net.backbone)
    datamodule = ProductDataModule(config, patch_size=module.net.backbone.patch_size)
    datamodule.setup("fit")
    loader = datamodule.train_dataloader()
    loader.batch_sampler.set_epoch(int(opts.get("sampler_epoch", 0)))
    diag = module._grad_diag
    rows, started = [], time.perf_counter()
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    for step, batch in enumerate(loader):
        if step >= n_batches:
            break
        batch = _to(batch, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            losses, logs = module.compute_losses(batch)
        metrics, grads = diag.measure(losses, scale if device.type == "cuda" else 1.0, step, 0)
        row = {"step": step, **{f"loss/{k}": float(v.detach()) for k, v in losses.items()}, **metrics}
        row.update({k: float(v) for k, v in logs.items() if "drift" in k})
        rows.append(row)
        module.net.zero_grad(set_to_none=True)
        del losses, grads
    table = pd.DataFrame(rows)
    out = resolve_path("results/gradient_diagnostics")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{tag}.csv", index=False)
    pd.DataFrame(diag.history).to_csv(out / f"{tag}_cosine_history.csv", index=False)

    print(f"\n{tag}: {len(rows)} batches of {len(batch[0]['label'])} images, {time.perf_counter() - started:.0f}s, "
          f"shared params={sum(p.numel() for _n, p in diag.params):,}")
    if device.type == "cuda":
        print(f"peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MB, reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MB")
    history = pd.DataFrame(diag.history)
    if history.empty:
        print("no pair of objectives with non-zero gradients")
        return table
    summary = history.groupby(["pair", "scope"])["cosine"].agg(
        mean="mean", p10=lambda s: s.quantile(0.1), median="median", p90=lambda s: s.quantile(0.9),
        frac_negative=lambda s: (s < 0).mean(), n="size")
    print(summary.round(3).to_string())
    norms = pd.DataFrame(diag.norm_history).groupby("loss")["norm"].agg(["mean", "median", "min", "max"])
    print("\nweighted gradient norm on the shared parameters\n" + norms.round(5).to_string())
    summary.to_csv(out / f"{tag}_summary.csv")
    return table


if __name__ == "__main__":
    from src.config import load_config

    diagnose(load_config("configs/train.yaml", sys.argv[1:]))
