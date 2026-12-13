"""Peak VRAM and step time of one training configuration, on synthetic P x K batches.

    python scripts/benchmark_memory.py configs/train_stage2_protected.yaml bench.steps=8
    python scripts/benchmark_memory.py data.sampler.products_per_batch=8      # any train.yaml override
    python scripts/benchmark_memory.py model.ijepa.enabled=true loss.ijepa.weight=1.0   # original design, with I-JEPA

Runs the exact training objective (ProductClusteringModule.compute_losses) with AdamW, a GradScaler,
fp16 autocast and the I-JEPA EMA update, i.e. everything the Lightning step does except data loading.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def benchmark(config: dict) -> dict:
    import json
    import time

    import torch

    from src.data.datamodule import build_mask_collator
    from src.training.module import ProductClusteringModule

    opts = config.get("bench") or {}
    steps, warmup = int(opts.get("steps", 8)), int(opts.get("warmup", 2))
    device = torch.device("cuda")
    torch.manual_seed(0)
    module = ProductClusteringModule(config).to(device).train()
    params = [p for p in module.net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-6)
    scaler = torch.amp.GradScaler("cuda")
    sampler = config["data"]["sampler"]
    P, K = int(sampler["products_per_batch"]), int(sampler["images_per_product"])
    size = int(config["data"]["image_size"])
    collate = build_mask_collator(config["data"], config["model"]["ijepa"]["mask"], module.net.backbone.patch_size)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    times = []
    for step in range(steps + warmup):
        _, context, target = collate([torch.zeros(1)] * (P * K))
        batch = ({"image": torch.randn(P * K, 3, size, size, device=device),
                  "label": torch.arange(P, device=device).repeat_interleave(K),
                  "index": torch.arange(P * K, device=device)},
                 [m.to(device) for m in context], [m.to(device) for m in target])
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            losses, _ = module.compute_losses(batch)
        scaler.scale(torch.stack(list(losses.values())).sum()).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if module.net.ijepa is not None:
            module.net.ijepa.update_target(module.net.backbone, 0.996)
        torch.cuda.synchronize()
        if step >= warmup:
            times.append(time.perf_counter() - start)
    result = {
        "config": config["experiment"]["name"],
        "batch": f"{P}x{K}={P * K}",
        "trainable_blocks": int(config["model"]["backbone"]["trainable_blocks"]),
        "ijepa": module.net.ijepa is not None,
        "preservation_weight": float(config["loss"]["preservation"]["weight"]),
        "reference": None if module.reference is None else f"{module.reference.mode}, {sum(p.numel() for p in module.reference.reference.parameters()):,} frozen params",
        "losses": sorted(losses),
        "trainable_params": sum(p.numel() for p in params),
        "weights_mb_before_optimizer_state": round(base / 2**20, 1),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "seconds_per_step": round(sum(times) / len(times), 3),
        "images_per_second_compute_only": round(P * K * len(times) / sum(times), 1),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20),
    }
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    from src.config import load_config

    benchmark(load_config("configs/train.yaml", sys.argv[1:]))
