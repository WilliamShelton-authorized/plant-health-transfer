"""D checks on the actual 89-category label map and validation-only decisions."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import unittest
import yaml
from plant_health.config import write_json
from plant_health.datasets.manifest import Taxonomy
from plant_health.datasets.prepare import taxonomy_from_csv
from plant_health.datasets.sampling import host_status_weights
from plant_health.evaluation.metrics import decode, disease_metrics
from plant_health.experiments.objectives import select_weight, lock_variants
from plant_health.paths import ROOT, relative
from plant_health.training.losses import coarse_logits, health_logit, DiseaseLoss


def actual_taxonomy():
    return Taxonomy.load(ROOT / "data/metadata/plantwild_taxonomy.json")


def candidate_fixture(root):
    cfg = {
        "stage": "disease",
        "seed": 0,
        "experiment": "full",
        "init_species": "parent",
        "protocol": {"id": "dda4220-v2", "purpose": "fixture"},
        "data": {"image_size": 28},
        "model": {"backbone": {"name": "dinov2"}, "fusion": "guided", "adaptation": "lora"},
        "loss": {"kind": "hierarchical", "disease_weight": 1},
        "train": {"sampling": "host_balanced", "epochs": 1, "batch_size": 16},
    }
    paths = []
    for weight, score in zip((0.25, 0.5, 1.0, 2.0), (0.1, 0.2, 0.3, 0.2)):
        path = root / str(weight)
        path.mkdir()
        sample = deepcopy(cfg)
        sample["loss"]["disease_weight"] = weight
        selected = {
            "config": sample,
            "provenance": {
                "environment": {"source_version": "same"},
                "species_base": "parent",
                "manifest": "manifest",
            },
            "selection_metric": "flat_macro_f1",
            "selection_score": score,
            "epoch": 1,
        }
        torch.save(selected, path / "best.pt")
        write_json(
            path / "summary.json",
            {
                "best_metrics": {"flat_macro_f1": score},
                "best_score": score,
                "best_epoch": 1,
                "epochs_completed": 1,
            },
        )
        write_json(path / "test_metrics.json", {"macro_f1": 1.0 - score})
        paths.append(path)
    return (cfg, paths)


class DObjectiveContracts(unittest.TestCase):

    def test_real_archive_is_89_and_coarse_is_60(self):
        tax = actual_taxonomy()
        self.assertEqual((len(tax.classes), len(tax.healthy), len(tax.diseased)), (89, 30, 59))
        logits = torch.randn(89, 89, requires_grad=True)
        grouped = coarse_logits(logits, tax.healthy, tax.diseased)
        self.assertEqual(grouped.shape, (89, 60))
        torch.testing.assert_close(
            grouped.softmax(1)[:, 0], logits.softmax(1)[:, tax.healthy].sum(1)
        )
        torch.testing.assert_close(
            health_logit(logits, tax.healthy, tax.diseased).sigmoid(),
            logits.softmax(1)[:, tax.diseased].sum(1),
        )

    def test_real_89_ce_decomposition_and_gradients(self):
        tax = actual_taxonomy()
        logits = torch.randn(89, 89, requires_grad=True)
        labels = torch.arange(89)
        ce = DiseaseLoss(tax, "ce")(logits, labels)[0]
        equivalent = DiseaseLoss(tax, "hierarchical", "ce_equivalent")(logits, labels)[0]
        torch.testing.assert_close(ce, equivalent)
        torch.testing.assert_close(
            torch.autograd.grad(ce, logits, retain_graph=True)[0],
            torch.autograd.grad(equivalent, logits)[0],
        )

    def test_taxonomy_import_accepts_reviewed_30_without_hardcoded_33(self):
        with TemporaryDirectory() as tmp:
            result = taxonomy_from_csv(
                ROOT / "data/metadata/plantwild_taxonomy.csv", Path(tmp) / "tax.json"
            )
            self.assertEqual(len(result.healthy), 30)

    def test_actual_hosts_get_equal_total_sampler_mass(self):
        rows = [{"host": c["host"], "health": c["health"]} for c in actual_taxonomy().classes]
        probabilities = host_status_weights(rows)
        probabilities /= probabilities.sum()
        hosts = {x["host"] for x in rows}
        for host in hosts:
            self.assertAlmostEqual(
                float(sum((p for r, p in zip(rows, probabilities) if r["host"] == host))),
                1 / len(hosts),
            )

    def test_missed_disease_stays_in_all_positive_denominator(self):
        tax = actual_taxonomy()
        labels = [tax.healthy[0], tax.diseased[0], tax.diseased[1]]
        rows = [
            {
                "class_id": k,
                "health": tax.state(k),
                "host": tax.host(k),
                "label_quality": "verified",
            }
            for k in labels
        ]
        logits = torch.full((3, 89), -20.0)
        logits[0, tax.healthy[0]] = 20
        logits[1, tax.healthy[0]] = 20
        logits[2, tax.diseased[1]] = 20
        metrics = disease_metrics(rows, decode(logits, tax), tax)
        self.assertEqual(metrics["coarse_class_count"], 60)
        self.assertEqual(metrics["disease_accuracy_all_positive"], 0.5)
        self.assertEqual(metrics["conditional_disease_macro_f1"], 1.0)
        self.assertEqual(metrics["health_confusion_matrix"], [[1, 0], [1, 1]])

    def test_lambda_selection_ignores_test_scores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, runs = candidate_fixture(root)
            choice = select_weight(runs, root / "choice.json")
            self.assertEqual(choice["disease_weight"], 1.0)
            self.assertFalse(choice["test_data_used"])
            for run in runs:
                write_json(run / "test_metrics.json", {"macro_f1": 999999})
            self.assertEqual(select_weight(runs, root / "choice2.json")["disease_weight"], 1.0)

    def test_locked_objective_and_sampling_groups_share_all_other_choices(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, runs = candidate_fixture(root)
            decision = root / "choice.json"
            select_weight(runs, decision)
            plan = lock_variants(decision, root / "locked", root / "runs")
            self.assertEqual(len(plan["jobs"]), 12)
            import yaml

            variants = {
                x["experiment"]: yaml.safe_load(Path(x["config"]).read_text())
                for x in plan["jobs"]
                if x["seed"] == 0
            }
            self.assertEqual(variants["standard_ce"]["loss"]["kind"], "ce")
            self.assertEqual(variants["random_sampling"]["train"]["sampling"], "random")
            for method in variants:
                self.assertEqual(variants[method]["loss"]["disease_weight"], 1.0)
                self.assertEqual(variants[method]["train"]["epochs"], 1)
            self.assertEqual(variants["full"]["model"], variants["standard_ce"]["model"])

    def test_no_species_plan_relocates_raw_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, runs = candidate_fixture(root)
            decision = root / "choice.json"
            select_weight(runs, decision)
            raw = root / "local_weights.pth"
            raw.write_bytes(b"planning fixture; not a model checkpoint")
            plan = lock_variants(decision, root / "locked", root / "runs", raw_weights=raw)
            row = next((x for x in plan["jobs"] if x["experiment"] == "no_species"))
            cfg = yaml.safe_load(Path(row["config"]).read_text())
            self.assertIsNone(cfg["init_species"])
            self.assertEqual(cfg["model"]["backbone"]["weights"], str(relative(raw)))

    def test_species_reexport_preserves_release_binding(self):
        from contextlib import redirect_stdout
        import io
        import sys
        from unittest.mock import patch
        from plant_health.models.artifacts import read_species_package
        from plant_health.experiments.bootstrap import bootstrap
        from plant_health.config import read_config
        from plant_health.models.export import main as export_main
        from plant_health.datasets.release import read_release
        from plant_health.training.train import train

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap(root)
            cfg = read_config(root / "configs/species_dino.yaml")
            cfg["train"]["epochs"] = 1
            run = train(cfg)
            output = root / "reexported.pt"
            argv = ["plant-export", "--checkpoint", str(run / "best.pt"), "--out", str(output)]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                export_main()
            package = read_species_package(output)
            original = read_species_package(run / "species_base.pt")
            release = read_release(root / "metadata/data_release.json")
            self.assertEqual(package["metadata"].get("data_release_id"), release["release_id"])
            self.assertEqual(
                package["metadata"].get("source_version"), original["metadata"]["source_version"]
            )


if __name__ == "__main__":
    unittest.main()
