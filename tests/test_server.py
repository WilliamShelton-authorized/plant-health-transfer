from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import yaml


class ServerPlan(unittest.TestCase):

    def test_local_controls_preserve_selected_lambda_seed_and_shared_factors(self):
        from plant_health.experiments.baselines import local_controls as controls

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for seed in (0, 1, 2):
                cfg = {
                    "experiment": "full",
                    "seed": seed,
                    "run_root": "runs",
                    "model": {"fusion": "guided", "adaptation": "lora"},
                    "loss": {"kind": "hierarchical", "disease_weight": 0.5},
                    "train": {"epochs": 20, "sampling": "host_balanced"},
                    "lambda_decision": {"path": "decision.json"},
                }
                (directory / f"full_seed{seed}.yaml").write_text(yaml.safe_dump(cfg))
            paths = controls(directory)
            self.assertEqual(len(paths), 6)
            for path in paths:
                cfg = yaml.safe_load(Path(path).read_text())
                self.assertEqual(cfg["loss"]["disease_weight"], 0.5)
                self.assertEqual(cfg["train"], {"epochs": 20, "sampling": "host_balanced"})
                self.assertEqual(cfg["lambda_decision"]["path"], "decision.json")
                self.assertEqual(
                    cfg["model"]["fusion"],
                    "global" if cfg["experiment"] == "global_only" else "mean",
                )
                self.assertIn(cfg["seed"], (0, 1, 2))


if __name__ == "__main__":
    unittest.main()
