"""Regression checks for the merged Member-1 engineering and team handoff."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from torch import nn
from unittest.mock import patch
import json
import torch
import unittest
from plant_health.config import read_config, write_json
from plant_health.datasets.manifest import Taxonomy
from plant_health.datasets.prepare import plantnet
from plant_health.evaluation.metrics import species_metrics
from plant_health.experiments.bootstrap import bootstrap
from plant_health.experiments.handoff import pack
from plant_health.models.artifacts import load_species_encoder
from plant_health.models.model import PlantHealthModel
from plant_health.training.engine import train_epoch
from plant_health.training.losses import DiseaseLoss
from plant_health.training.train import train

torch.set_num_threads(2)


class IntegrationV2(unittest.TestCase):

    def test_bootstrap_has_all_role_configs_and_frozen_encoder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            card = bootstrap(root)
            self.assertEqual(card["purpose"], "fixture")
            for name in ("species_dino", "linear_probe", "full", "standard_ce"):
                self.assertTrue((root / "configs" / f"{name}.yaml").exists())
            encoder, meta = load_species_encoder(root / "mock_species/species_base.pt")
            result = encoder.forward_features(torch.randn(2, 3, 28, 28))
            self.assertEqual(result["cls"].shape, (2, 48))
            self.assertEqual(result["patch"].shape, (2, 4, 48))
            self.assertFalse(any((p.requires_grad for p in encoder.parameters())))
            cfg = read_config(root / "configs/full.yaml")
            cfg["protocol"]["purpose"] = "production"

    def test_failed_roundtrip_does_not_publish_or_replace_an_encoder(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap(root)
            cfg = read_config(root / "configs/species_dino.yaml")
            classes = json.loads((root / "metadata/species.json").read_text())["classes"]
            model = PlantHealthModel(cfg, species_classes=classes)
            output = root / "approved.pt"
            output.write_bytes(b"previous approved artifact")
            with patch(
                "plant_health.models.artifacts.load_species_encoder",
                side_effect=ValueError("forced"),
            ):
                with self.assertRaisesRegex(ValueError, "forced"):
                    model.export_species(output)
            self.assertEqual(output.read_bytes(), b"previous approved artifact")
            self.assertFalse(list(root.glob("approved.pt.*.tmp")))

    def test_member1_metadata_layout_keeps_official_indices_and_relative_paths(self):
        from PIL import Image

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = {}
            for species in ("900", "12"):
                for split in ("train", "val", "test"):
                    image_id = species + "_" + split
                    image = root / "images" / species / (image_id + ".png")
                    image.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (14, 14)).save(image)
                    entries[image_id] = {"species_id": species, "split": split}
            write_json(root / "plantnet300K_metadata.json", entries)
            write_json(root / "class_map.json", {"0": "900", "1": "12"})
            rows, classes = plantnet(
                root, root / "class_map.json", None, root, root / "plantnet300K_metadata.json"
            )
            self.assertEqual(classes[0]["species_id"], "900")
            self.assertTrue(all((not Path(r["path"]).is_absolute() for r in rows)))
            self.assertEqual({r["species_id"] for r in rows if "/900/" in r["path"]}, {0})

    def test_accumulation_matches_logical_batches_with_unequal_positives_and_tail(self):

        class Model(nn.Module):
            stage = "disease"

            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(3, 4)

            def forward(self, images):
                return {"logits": self.layer(images)}

        taxonomy = Taxonomy(
            [{"id": i, "name": str(i), "host": "a", "health": i % 2} for i in range(4)]
        )
        torch.manual_seed(7)
        x, labels = (torch.randn(5, 3), torch.tensor([0, 2, 1, 3, 1]))

        def batches(sizes):
            result, start = ([], 0)
            for n in sizes:
                target = labels[start : start + n]
                result.append(
                    {"image": x[start : start + n], "class_id": target, "health": target % 2}
                )
                start += n
            return result

        for kind, weight in (("ce", 1), ("hierarchical", 1), ("hierarchical", "ce_equivalent")):
            micro = Model()
            logical = deepcopy(micro)
            for model, loader, accumulation in (
                (micro, batches([2, 2, 1]), 2),
                (logical, batches([4, 1]), 1),
            ):
                optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
                stats = train_epoch(
                    model,
                    loader,
                    optimizer,
                    DiseaseLoss(taxonomy, kind, weight),
                    torch.device("cpu"),
                    scaler=torch.amp.GradScaler("cpu", enabled=False),
                    grad_accum_steps=accumulation,
                    grad_clip=0,
                )
                self.assertEqual(stats["optimizer_steps"], 2)
            for a, b in zip(micro.parameters(), logical.parameters()):
                torch.testing.assert_close(a, b, atol=1e-07, rtol=1e-06)

    def test_epoch_resume_matches_uninterrupted_training(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bootstrap(root)
            cfg = read_config(root / "configs/species_dino.yaml")
            cfg["run_root"] = str(root / "reference")
            reference = train(cfg)
            interrupted_cfg = deepcopy(cfg)
            interrupted_cfg["run_root"] = str(root / "interrupted")
            interrupted = train(interrupted_cfg, stop_after_epoch=1)
            last = interrupted / "last.pt"
            changed = deepcopy(interrupted_cfg)
            changed["train"]["epochs"] += 1
            train(interrupted_cfg, resume=last)
            a = torch.load(reference / "last.pt", weights_only=True)
            b = torch.load(last, weights_only=True)
            for key in a["state"]:
                torch.testing.assert_close(a["state"][key], b["state"][key], atol=0, rtol=0)
            self.assertEqual(a["best_epoch"], b["best_epoch"])
            self.assertEqual(a["best_metrics"], b["best_metrics"])
            self.assertEqual(a["scheduler"], b["scheduler"])
            self.assertEqual(len((interrupted / "history.csv").read_text().splitlines()), 3)
            p1, p2 = (root / "reference.json", root / "interrupted.json")
            pack(reference, p1, "A")
            pack(interrupted, p2, "A")

    def test_species_f1_uses_full_class_space_and_top5(self):
        result = species_metrics(
            [0, 0], [0, 0], num_classes=2, logits=torch.tensor([[3.0, 0.0], [2.0, 0.0]]).numpy()
        )
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 0.5)
        self.assertEqual(result["top5"], 1.0)
        self.assertEqual(result["per_class"][1]["support"], 0)


if __name__ == "__main__":
    unittest.main()
