"""Frozen reference teacher, I-JEPA EMA target, gradient routing and gradient diagnostics."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightly.data.collate import IJEPAMaskCollator

from src.losses.discrimination import discrimination_loss
from src.losses.invariance import supervised_contrastive_loss
from src.losses.preservation import cosine_preservation_loss, mse_preservation_loss, preservation_loss
from src.models.reference import FrozenReference, ReferenceCache, cache_fingerprint, preservation_settings
from src.training.gradient_diagnostics import compute_per_loss_gradients, pcgrad, safe_cosine
from src.training.module import ProductClusteringModule
from tests.fixtures import make_image_tree, train_config


def _batch(n_products=3, k=2, size=64, patch=8):
    labels = torch.arange(n_products).repeat_interleave(k)
    collator = IJEPAMaskCollator(input_size=(size, size), patch_size=patch, pred_mask_scale=(0.15, 0.2),
                                 aspect_ratio=(0.75, 1.5), npred=4, enc_mask_scale=(0.85, 1.0), min_keep=2)
    _, context, targets = collator([torch.zeros(1)] * len(labels))
    torch.manual_seed(0)
    images = torch.randn(len(labels), 3, size, size)
    return {"image": images, "label": labels, "index": torch.arange(len(labels))}, context, targets


def _module(**preservation):
    config = train_config(Path(tempfile.gettempdir()))
    config["preservation"].update({"enabled": True, **preservation})
    config["loss"]["preservation"]["weight"] = 0.5
    torch.manual_seed(0)
    return ProductClusteringModule(config), config


class ReferenceTeacherTests(unittest.TestCase):
    def test_reference_is_outside_the_module_tree_and_optimizer(self):
        module, _ = _module()
        reference_params = {id(p) for p in module.reference.reference.parameters()}
        self.assertTrue(reference_params)
        self.assertFalse(reference_params & {id(p) for p in module.parameters()})
        self.assertFalse(any("reference" in k or "suffix" in k for k in module.state_dict()))
        self.assertTrue(all(not p.requires_grad for p in module.reference.reference.parameters()))

    def test_suffix_reference_equals_full_original_model(self):
        module, _ = _module()
        original = copy.deepcopy(module.net.backbone).eval()
        data, _, _ = _batch()
        with torch.no_grad():
            out = module.net(data["image"], return_prefix=True)
            expected = original(data["image"])
        got = module.reference.reference.features_from_prefix(out["prefix_tokens"])["cls"]
        self.assertTrue(torch.allclose(got, expected, atol=1e-5))

    def test_reference_never_changes_while_student_and_ema_target_move(self):
        module, _ = _module()
        module.reference.reference.verify_student_prefix(module.net.backbone)
        checksum = module.reference.reference.weight_checksum()
        ref_before = [p.clone() for p in module.reference.reference.parameters()]
        target_before = module.net.ijepa.target_encoder.vit.blocks[-1].attn.qkv.weight.clone()
        student_before = module.net.backbone.vit.blocks[-1].attn.qkv.weight.clone()
        optimizer = torch.optim.SGD([p for p in module.net.parameters() if p.requires_grad], lr=0.5)
        for _ in range(3):
            losses, _logs = module.compute_losses(_batch())
            optimizer.zero_grad()
            torch.stack(list(losses.values())).sum().backward()
            optimizer.step()
            module.net.ijepa.update_target(module.net.backbone, 0.5)
        self.assertEqual(module.reference.reference.assert_unchanged(), checksum)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(ref_before, module.reference.reference.parameters())))
        self.assertFalse(torch.equal(module.net.backbone.vit.blocks[-1].attn.qkv.weight, student_before))
        target = module.net.ijepa.target_encoder.vit.blocks[-1].attn.qkv.weight
        self.assertFalse(torch.equal(target, target_before))  # EMA follows the student ...
        reference = module.reference.reference.suffix[-1].attn.qkv.weight
        self.assertFalse(torch.equal(target, reference))  # ... and is a different network from the reference
        self.assertIsNot(module.net.ijepa.target_encoder, module.reference.reference.full)
        module.reference.reference.verify_student_prefix(module.net.backbone)  # prefix still original

    def test_prefix_mismatch_is_detected(self):
        module, _ = _module()
        with torch.no_grad():
            module.net.backbone.vit.blocks[0].attn.qkv.weight.add_(1e-3)
        with self.assertRaises(RuntimeError):
            module.reference.reference.verify_student_prefix(module.net.backbone)

    def test_no_reference_when_backbone_is_frozen(self):
        config = train_config(Path(tempfile.gettempdir()))
        config["model"]["backbone"]["trainable_blocks"] = 0
        self.assertIsNone(preservation_settings(config, 4))

    def test_intermediate_blocks_must_be_trainable(self):
        config = train_config(Path(tempfile.gettempdir()))
        config["preservation"].update({"enabled": True, "levels": ["intermediate"], "intermediate_blocks": [0]})
        with self.assertRaises(ValueError):
            preservation_settings(config, 4)
        config["preservation"]["intermediate_blocks"] = [2]
        self.assertEqual(preservation_settings(config, 4)["intermediate_blocks"], [2])


class GradientRoutingTests(unittest.TestCase):
    def _grads(self, module, name):
        losses, _ = module.compute_losses(_batch())
        module.net.zero_grad(set_to_none=True)
        losses[name].backward()
        net = module.net

        def has(m):
            return any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())

        return {"backbone": has(net.backbone), "invariance": has(net.invariance_head),
                "discrimination": has(net.discrimination_head), "predictor": has(net.ijepa.predictor),
                "target": any(p.grad is not None for p in net.ijepa.target_encoder.parameters()),
                "frozen_block": net.backbone.vit.blocks[0].attn.qkv.weight.grad is not None}

    def test_each_objective_reaches_only_its_intended_parameters(self):
        module, _ = _module()
        expected = {
            "invariance": {"backbone", "invariance"},
            "discrimination": {"backbone", "discrimination"},
            "ijepa": {"backbone", "predictor"},
            "preservation": {"backbone"},
        }
        for name, reached in expected.items():
            got = self._grads(module, name)
            self.assertEqual({k for k, v in got.items() if v}, reached, name)

    def test_ijepa_targets_have_stopped_gradients(self):
        module, _ = _module()
        data, context, targets = _batch()
        module.net.ijepa.target_encoder.requires_grad_(False)
        with torch.no_grad():
            target = module.net.ijepa.target_encoder.forward_tokens(data["image"])
        self.assertFalse(target.requires_grad)
        parts = module.net.ijepa(module.net.backbone, data["image"], context, targets)
        parts["loss"].backward()
        self.assertTrue(all(p.grad is None for p in module.net.ijepa.target_encoder.parameters()))


class GradientDiagnosticsTests(unittest.TestCase):
    def test_measuring_does_not_change_training_gradients(self):
        module, _ = _module()
        params = module._grad_diag.params

        def run(measure: bool):
            module.net.zero_grad(set_to_none=True)
            torch.manual_seed(1)
            losses, _ = module.compute_losses(_batch())
            if measure:
                grads = compute_per_loss_gradients(losses, params, scale=1024.0)
                self.assertEqual(set(grads.vectors), {"invariance", "discrimination", "ijepa", "preservation"})
                self.assertTrue(all(p.grad is None for _n, p in params))
            torch.stack(list(losses.values())).sum().backward()
            return [p.grad.clone() for _n, p in params]

        plain, measured = run(False), run(True)
        self.assertTrue(all(torch.allclose(a, b, atol=1e-6) for a, b in zip(plain, measured)))

    def test_per_loss_gradients_sum_to_total_gradient(self):
        module, _ = _module()
        params = module._grad_diag.params
        losses, _ = module.compute_losses(_batch())
        grads = compute_per_loss_gradients(losses, params)
        module.net.zero_grad(set_to_none=True)
        torch.stack(list(losses.values())).sum().backward()
        total = torch.cat([p.grad.flatten() for _n, p in params])
        self.assertTrue(torch.allclose(sum(grads.vectors.values()), total, atol=1e-5))

    def test_safe_cosine_and_pcgrad(self):
        self.assertIsNone(safe_cosine(torch.zeros(3), torch.ones(3)))
        a, b = torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 1.0])
        self.assertLess(safe_cosine(a, b), 0)
        combined = pcgrad({"a": a, "b": b})
        # each projected gradient is orthogonal to the other original one, so the conflict is removed
        self.assertTrue(torch.allclose(combined, torch.tensor([0.5, 1.5])))
        same = pcgrad({"a": a, "c": a.clone()})
        self.assertTrue(torch.allclose(same, 2 * a))  # no conflict -> plain sum


class PreservationLossTests(unittest.TestCase):
    def test_losses(self):
        s = torch.randn(4, 8)
        self.assertAlmostEqual(cosine_preservation_loss(s, 3 * s).item(), 0.0, places=6)
        self.assertAlmostEqual(cosine_preservation_loss(s, -s).item(), 2.0, places=5)
        self.assertAlmostEqual(mse_preservation_loss(s, -s).item(), 2.0, places=5)
        r = torch.randn(4, 8, requires_grad=True)
        loss = cosine_preservation_loss(s.requires_grad_(), r)
        loss.backward()
        self.assertIsNone(r.grad)  # the reference side is detached
        total, parts = preservation_loss({"pooled": s, "patch_tokens": s[:, None]}, {"cls": s, "patch": -s[:, None]},
                                         ["cls", "patch"], "cosine")
        self.assertAlmostEqual(parts["cls"].item(), 0.0, places=5)
        self.assertAlmostEqual(total.item(), 1.0, places=5)


class ReferenceCacheTests(unittest.TestCase):
    def test_cache_fingerprint_build_resume_and_lookup(self):
        module, config = _module(source="cache")
        reference = FrozenReference(module.net.backbone, keep_full=True)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp = Path(tmp)
            make_image_tree(tmp / "raw", n_skus=3, images_per_sku=3)
            paths = sorted((tmp / "raw").rglob("*.jpg"))
            frame = pd.DataFrame({"image_path": [p.relative_to(tmp / "raw").as_posix() for p in paths],
                                  "sku_id": [p.parent.name for p in paths]})
            data_cfg = {**config["data"], "image_size": 64}
            fp = cache_fingerprint(frame, reference, config["model"]["backbone"], data_cfg)
            for changed in ({**data_cfg, "image_size": 56}, {**data_cfg, "resize": "stretch"}):
                self.assertNotEqual(ReferenceCache.path_for(tmp, "train", fp),
                                    ReferenceCache.path_for(tmp, "train", cache_fingerprint(frame, reference, config["model"]["backbone"], changed)))
            self.assertNotEqual(fp, cache_fingerprint(frame.iloc[:-1], reference, config["model"]["backbone"], data_cfg))
            other = copy.deepcopy(module.net.backbone)
            with torch.no_grad():
                other.vit.blocks[-1].mlp.fc1.weight.add_(0.1)
            self.assertNotEqual(fp["reference_weights"], FrozenReference(other).weights_digest)

            cache = ReferenceCache(ReferenceCache.path_for(tmp / "cache", "train", fp), fp, 0, 64)
            self.assertFalse(cache.is_complete())
            cache.build(reference, frame, tmp / "raw", data_cfg, batch_size=4, num_workers=0, chunk_images=4)
            self.assertTrue(cache.is_complete())
            cache.load()
            rows = cache.lookup(torch.tensor([5, 0, 5]))
            self.assertTrue(torch.equal(rows[0], rows[2]))
            stale = ReferenceCache(cache.directory, {**fp, "image_size": 32}, 0, 64)
            with self.assertRaises(RuntimeError):
                stale.build(reference, frame, tmp / "raw", data_cfg, 4, 0)


if __name__ == "__main__":
    unittest.main()
