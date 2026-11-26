"""Review regressions: proposal alignment and edge cases missed by the first smoke."""

from pathlib import Path
from sklearn.metrics import f1_score
from tempfile import TemporaryDirectory
from test_contracts import taxonomy, config
import numpy as np
import sys
import torch
import unittest
from plant_health.config import write_json
from plant_health.evaluation.analyze import summarize
from plant_health.evaluation.metrics import choose_threshold, disease_metrics
from plant_health.evaluation.occlusion import select_case_indices
from plant_health.models.model import PlantHealthModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class ReviewRegressions(unittest.TestCase):

    def test_threshold_tie_prefers_half_when_it_is_optimal(self):
        tau = choose_threshold([0, 1], np.array([0.1, 0.9], dtype=np.float32))
        self.assertEqual(tau, 0.5)

    def test_threshold_tie_uses_nearest_representable_boundary(self):
        q = np.array([0.6, 0.8], dtype=np.float32)
        tau = choose_threshold([0, 1], q)
        expected = float(np.nextafter(q[0], np.float32(np.inf)))
        self.assertEqual(tau, expected)
        self.assertEqual((torch.tensor(q) >= tau).tolist(), [False, True])

    def test_threshold_attains_best_binary_f1_with_ties(self):
        q = np.array([0.2, 0.2, 0.51, 0.7, 0.7], dtype=np.float32)
        y = np.array([0, 1, 1, 1, 0])
        tau = choose_threshold(y, q)
        achieved = f1_score(
            y, torch.tensor(q).ge(tau).numpy(), labels=[0, 1], average="macro", zero_division=0
        )
        reference = max(
            (
                f1_score(y, q >= t, labels=[0, 1], average="macro", zero_division=0)
                for t in (0.0, 0.21, 0.6, 0.71, 1.0)
            )
        )
        self.assertAlmostEqual(achieved, reference)

    def test_unmatched_healthy_image_is_not_in_formal_classification(self):
        rows = [
            {"class_id": 0, "health": 0, "host": "a", "label_quality": "verified"},
            {"class_id": 1, "health": 1, "host": "a", "label_quality": "verified"},
            {"class_id": -1, "health": 0, "host": "unseen", "label_quality": "verified"},
        ]
        decoded = {
            "q": np.array([0.1, 0.9, 0.9]),
            "prediction": np.array([0, 1, 1]),
            "flat_prediction": np.array([0, 1, 1]),
        }
        metrics = disease_metrics(rows, decoded, taxonomy())
        self.assertEqual(metrics["n_classification"], 2)
        self.assertEqual(metrics["n_health"], 2)
        self.assertEqual(metrics["fpr"], 0.0)

    def test_species_inference_before_merge_keeps_plant_lora(self):
        model = PlantHealthModel(config(stage="species")).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(std=0.1)
            images = torch.randn(2, 3, 28, 28)
            torch.testing.assert_close(model(images)["logits"], model.forward_species(images))

    def test_one_epoch_warmup_actually_ramps_per_update(self):
        from plant_health.training.train import make_scheduler

        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scheduler = make_scheduler(optimizer, epochs=3, steps_per_epoch=4, warmup_epochs=1)
        used = []
        for _ in range(12):
            used.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertLess(used[0], used[1])
        self.assertLess(used[1], used[2])
        self.assertAlmostEqual(used[3], 0.1)
        self.assertGreater(used[5], used[-1])
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.0)

    def test_case_selection_does_not_take_only_first_folder(self):
        rows = [{"class_id": 0, "health": 0, "label_quality": "verified"}] * 20 + [
            {"class_id": 1, "health": 1, "label_quality": "verified"}
        ] * 20
        selected = select_case_indices(rows, 4, 7)
        self.assertEqual(len(set(selected)), 4)
        self.assertEqual([rows[i]["health"] for i in selected].count(0), 2)
        self.assertEqual(selected, select_case_indices(rows, 4, 7))

    def test_summary_separates_test_from_validation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = {
                "condition_id": "same",
                "purpose": "fixture",
                "loss_kind": "hierarchical",
                "evaluation_scope": "verified_matched_categories",
                "stage": "disease",
                "experiment": "full",
                "seed": 0,
                "checkpoint": "runs/full_seed0/best.pt",
                "manifest": "plantwild.csv",
                "evaluation_manifest": "same",
                "disease_weight": 1.0,
                "macro_f1": 0.5,
            }
            files = []
            for split in ("val", "test"):
                path = root / (split + ".json")
                write_json(path, {**base, "split": split})
                files.append(path)
            result = summarize(files, root / "summary")
            self.assertEqual(len(result), 2)

    def test_summary_separates_different_test_manifests(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            base = {
                "condition_id": "same",
                "purpose": "fixture",
                "loss_kind": "hierarchical",
                "evaluation_scope": "verified_matched_categories",
                "stage": "disease",
                "experiment": "full",
                "split": "test",
                "manifest": "plantwild.csv",
                "disease_weight": 1.0,
                "macro_f1": 0.5,
            }
            files = []
            for seed in (0, 1):
                path = root / f"seed{seed}.json"
                write_json(
                    path,
                    {
                        **base,
                        "seed": seed,
                        "checkpoint": f"runs/full_seed{seed}/best.pt",
                        "evaluation_manifest": f"different-{seed}",
                    },
                )
                files.append(path)
            result = summarize(files, root / "summary")
            self.assertEqual(len(result), 2)


if __name__ == "__main__":
    unittest.main()
