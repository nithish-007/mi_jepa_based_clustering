import unittest

import torch
import torch.nn.functional as F

from src.losses.discrimination import discrimination_loss
from src.losses.invariance import supervised_contrastive_loss


class LossTests(unittest.TestCase):
    def test_supcon_prefers_grouped_embeddings(self):
        torch.manual_seed(0)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        grouped = F.normalize(torch.eye(3)[labels] + 0.01 * torch.randn(6, 3), dim=1)
        shuffled = F.normalize(torch.randn(6, 3), dim=1)
        self.assertLess(supervised_contrastive_loss(grouped, labels, 0.1), supervised_contrastive_loss(shuffled, labels, 0.1))

    def test_supcon_matches_brute_force_definition(self):
        torch.manual_seed(1)
        labels = torch.tensor([0, 0, 1, 2, 2, 2, 3])  # label 1 and 3 have no positive -> skipped anchors
        z = F.normalize(torch.randn(7, 5), dim=1)
        t = 0.2
        anchors = []
        for i in range(7):
            positives = [p for p in range(7) if p != i and labels[p] == labels[i]]
            if not positives:
                continue
            denominator = sum(torch.exp(z[i] @ z[a] / t) for a in range(7) if a != i)
            anchors.append(-sum(torch.log(torch.exp(z[i] @ z[p] / t) / denominator) for p in positives) / len(positives))
        expected = torch.stack(anchors).mean()
        self.assertAlmostEqual(supervised_contrastive_loss(z, labels, t).item(), expected.item(), places=5)

    def test_discrimination_ranking_uses_hardest_pairs(self):
        labels = torch.tensor([0, 0, 1, 1])
        energy = torch.tensor([[0.0, 2.0, 2.5, 9.0],
                               [2.0, 0.0, 9.0, 9.0],
                               [2.5, 9.0, 0.0, 1.0],
                               [9.0, 9.0, 1.0, 0.0]])
        out = discrimination_loss(energy, labels, margin=1.0, ranking_weight=1.0, bce_weight=0.0)
        # anchor 0: hardest positive 2.0, hardest negative 2.5 -> relu(1 + 2 - 2.5) = 0.5; anchors 1..3 satisfied
        expected = (0.5 + 0.0 + 0.0 + 0.0) / 4
        self.assertAlmostEqual(out["ranking"].item(), expected, places=6)
        self.assertAlmostEqual(out["loss"].item(), expected, places=6)

    def test_supcon_without_positives_is_zero(self):
        z = F.normalize(torch.randn(4, 8), dim=1)
        self.assertEqual(supervised_contrastive_loss(z, torch.arange(4), 0.1).item(), 0.0)

    def test_discrimination_loss_rewards_separated_energies(self):
        labels = torch.tensor([0, 0, 1, 1])
        same = labels[:, None] == labels[None, :]
        good = torch.where(same, torch.tensor(-5.0), torch.tensor(5.0))
        good_out = discrimination_loss(good, labels, 1.0, 1.0, 1.0)
        bad_out = discrimination_loss(-good, labels, 1.0, 1.0, 1.0)
        self.assertEqual(good_out["ranking"].item(), 0.0)
        self.assertEqual(good_out["pair_accuracy"].item(), 1.0)
        self.assertGreater(bad_out["loss"], good_out["loss"])


if __name__ == "__main__":
    unittest.main()
