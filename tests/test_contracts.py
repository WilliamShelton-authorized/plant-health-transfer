"""Contract tests for losses, adapter isolation, manifests and end-to-end evaluation."""

from PIL import Image
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import sys
import torch
import unittest
from plant_health.config import read_config, write_json
from plant_health.datasets.manifest import Taxonomy, read_manifest, write_manifest, audit_manifests
from plant_health.datasets.prepare import plantwild, plantnet
from plant_health.datasets.sampling import host_status_weights
from plant_health.evaluation.metrics import disease_metrics, choose_threshold
from plant_health.evaluation.occlusion import mask_patches
from plant_health.models.adapters import merged_copy, disable_lora
from plant_health.models.backbones import VisionBackbone
from plant_health.models.model import PlantHealthModel
from plant_health.training.losses import DiseaseLoss, coarse_logits, health_logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch.set_num_threads(2)


def taxonomy():
    return Taxonomy(
        [
            {"id": 0, "name": "a healthy", "host": "a", "health": 0},
            {"id": 1, "name": "a disease", "host": "a", "health": 1},
            {"id": 2, "name": "b healthy", "host": "b", "health": 0},
            {"id": 3, "name": "b disease", "host": "b", "health": 1},
        ]
    )


def config(stage="disease", adaptation="lora", fusion="guided"):
    return {
        "protocol": {"id": "dda4220-v2", "purpose": "fixture"},
        "stage": stage,
        "init_species": None,
        "data": {"image_size": 28},
        "model": {
            "backbone": {
                "name": "dinov2",
                "pretrained": False,
                "architecture": {
                    "img_size": 28,
                    "patch_size": 14,
                    "embed_dim": 48,
                    "depth": 2,
                    "num_heads": 3,
                },
            },
            "num_species": 2,
            "adaptation": adaptation,
            "fusion": fusion,
            "attention_dim": 16,
            "lora": {"rank": 2, "alpha": 4, "dropout": 0.0},
        },
    }


class LossContracts(unittest.TestCase):

    def test_grouped_probabilities_equal_89class_sums(self):
        t = taxonomy()
        logits = torch.randn(7, 4)
        probabilities = coarse_logits(logits, t.healthy, t.diseased).softmax(1)
        original = logits.softmax(1)
        torch.testing.assert_close(probabilities[:, 0], original[:, t.healthy].sum(1))
        torch.testing.assert_close(probabilities[:, 1:], original[:, t.diseased])
        torch.testing.assert_close(
            health_logit(logits, t.healthy, t.diseased).sigmoid(), original[:, t.diseased].sum(1)
        )

    def test_ce_decomposition_and_gradients(self):
        t = taxonomy()
        logits = torch.randn(8, 4, requires_grad=True)
        targets = torch.tensor([0, 1, 2, 3, 0, 2, 1, 0])
        ce = DiseaseLoss(t, "ce")(logits, targets)[0]
        decomposed = DiseaseLoss(t, "hierarchical", "ce_equivalent")(logits, targets)[0]
        torch.testing.assert_close(ce, decomposed)
        grad_ce = torch.autograd.grad(ce, logits, retain_graph=True)[0]
        grad_decomposed = torch.autograd.grad(decomposed, logits)[0]
        torch.testing.assert_close(grad_ce, grad_decomposed)

    def test_no_diseased_batch_is_finite_and_differentiable(self):
        logits = torch.randn(3, 4, requires_grad=True)
        loss, parts = DiseaseLoss(taxonomy())(logits, torch.tensor([0, 2, 0]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(parts["disease_loss"], 0.0)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_extreme_logits_are_stable(self):
        logits = torch.tensor(
            [[10000.0, -10000.0, 9000.0, -9000.0], [-10000.0, 10000.0, -9000.0, 9000.0]],
            requires_grad=True,
        )
        loss, _ = DiseaseLoss(taxonomy())(logits, torch.tensor([1, 0]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())


class DataContracts(unittest.TestCase):

    def test_sampler_balances_available_states_within_host(self):
        rows = [{"host": "a", "health": 0}] * 8 + [{"host": "a", "health": 1}] * 2
        rows += [{"host": "b", "health": 0}] * 3
        weights = host_status_weights(rows)
        self.assertAlmostEqual(weights[:8].sum().item(), 0.5)
        self.assertAlmostEqual(weights[8:10].sum().item(), 0.5)
        self.assertAlmostEqual(weights[10:].sum().item(), 1.0)

    def test_official_plantwild_modes_and_author_paths(self):
        t = taxonomy()
        for item in t.classes:
            item["name"] = str(item["id"]) + " " + item["name"]
        with TemporaryDirectory() as folder:
            root = Path(folder) / "plantwild"
            for item in t.classes:
                (root / "images" / item["name"]).mkdir(parents=True)
            for category, name in (
                ("0 a healthy", "leaf = 1.jpg"),
                ("1 a disease", "other.jpg"),
                ("2 b healthy", "test.jpg"),
            ):
                Image.new("RGB", (14, 14)).save(root / "images" / category / name)
            text = "author_layout\\plantwild\\images\\0 a healthy\\leaf = 1.jpg=0=1\n"
            text += "author_layout/images/1 a disease/other.jpg=1=2\n"
            text += "2 b healthy/test.jpg=2=0\n"
            (root / "trainval.txt").write_text(text, encoding="utf-8")
            rows = plantwild(root, t, folder)
            self.assertEqual([r["split"] for r in rows], ["train", "val", "test"])
            self.assertTrue(rows[0]["path"].endswith("images/0 a healthy/leaf = 1.jpg"))

    def test_species_class_indices_follow_official_mapping(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "val", "test"):
                for species in ("900", "12"):
                    path = root / split / species / "leaf.png"
                    path.parent.mkdir(parents=True)
                    Image.new("RGB", (14, 14)).save(path)
            write_json(root / "class_map.json", {"0": "900", "1": "12"})
            rows, classes = plantnet(root, root / "class_map.json", None, root)
            self.assertEqual(classes[0]["species_id"], "900")
            self.assertEqual({r["species_id"] for r in rows if "/900/" in r["path"]}, {0})

    def test_group_audit_and_zero_health_roundtrip(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.csv"
            rows = [
                {
                    "image_id": "a",
                    "path": "a.png",
                    "dataset": "campus",
                    "split": "train",
                    "species_id": 0,
                    "class_id": 0,
                    "health": 0,
                    "host": "a",
                    "group_id": "same_plant",
                    "label_quality": "verified",
                },
                {
                    "image_id": "b",
                    "path": "b.png",
                    "dataset": "campus",
                    "split": "test",
                    "species_id": 0,
                    "class_id": 0,
                    "health": 0,
                    "host": "a",
                    "group_id": "same_plant",
                    "label_quality": "verified",
                },
            ]
            write_manifest(path, rows)
            self.assertEqual(read_manifest(path)[0]["health"], 0)
            self.assertEqual(audit_manifests([path])["issues"][0]["kind"], "group_cross_split")


class AdapterContracts(unittest.TestCase):

    def test_local_shapes_and_attention_normalization(self):
        images = torch.randn(2, 3, 28, 28)
        for fusion in ("global", "mean", "guided"):
            model = PlantHealthModel(config(fusion=fusion), 4).eval()
            output = model(images)
            self.assertEqual(tuple(output["logits"].shape), (2, 4))
            if output["attention"] is not None:
                torch.testing.assert_close(output["attention"].sum(1), torch.ones(2))

    def test_zero_lora_and_disable_restore_species_base(self):
        model = PlantHealthModel(
            config(stage="species"), species_classes=[{"id": 0}, {"id": 1}]
        ).eval()
        images = torch.randn(2, 3, 28, 28)
        with torch.no_grad():
            active = model(images)["logits"]
            with disable_lora(model.backbone.net):
                base = model(images)["logits"]
            torch.testing.assert_close(active, base)
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(std=0.1)
            with disable_lora(model.backbone.net):
                after = model(images)["logits"]
            torch.testing.assert_close(base, after)
            self.assertTrue(
                all((m.r == 2 for m in model.backbone.net.modules() if hasattr(m, "lora_A")))
            )

    def test_merge_is_equivalent_and_does_not_change_key_projection(self):
        model = PlantHealthModel(config(stage="species")).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(std=0.1)
            images = torch.randn(2, 3, 28, 28)
            before = model.backbone(images)[0]
            merged = merged_copy(model.backbone).eval()
            torch.testing.assert_close(before, merged(images)[0], atol=2e-05, rtol=2e-05)
            qkv = model.backbone.net.blocks[0].attn.qkv
            plain = merged.net.blocks[0].attn.qkv
            torch.testing.assert_close(qkv.weight[48:96], plain.weight[48:96], rtol=0, atol=0)

    def test_stage_two_only_updates_adapter_and_new_head(self):
        model = PlantHealthModel(config(), 4)
        output = model(torch.randn(2, 3, 28, 28))["logits"]
        DiseaseLoss(taxonomy())(output, torch.tensor([0, 1]))[0].backward()
        for name, parameter in model.named_parameters():
            if name.startswith("backbone.") and "lora_" not in name:
                self.assertIsNone(parameter.grad, name)
            if name.startswith("species_head."):
                self.assertIsNone(parameter.grad, name)
        self.assertTrue(
            any(
                (
                    p.grad is not None and p.grad.abs().sum() > 0
                    for n, p in model.named_parameters()
                    if "lora_B" in n
                )
            )
        )

    def test_species_export_preserves_trained_outputs(self):
        classes = [{"id": 0}, {"id": 1}]
        model = PlantHealthModel(config(stage="species"), species_classes=classes).eval()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(std=0.05)
            images = torch.randn(2, 3, 28, 28)
            expected = model(images)["logits"]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "species_base.pt"
            model.export_species(path)
            cfg = config()
            cfg["init_species"] = str(path)
            disease = PlantHealthModel(cfg, 4).eval()
            with torch.no_grad():
                torch.testing.assert_close(
                    expected, disease.forward_species(images), atol=2e-05, rtol=2e-05
                )

    def test_cnn_baselines_use_official_architectures(self):
        for name, dimension in (("resnet50", 2048), ("convnext_tiny", 768)):
            backbone = VisionBackbone({"name": name, "pretrained": False}).eval()
            with torch.no_grad():
                global_feature, patches = backbone(torch.randn(1, 3, 64, 64))
            self.assertEqual(tuple(global_feature.shape), (1, dimension))
            self.assertIsNone(patches)


class EvaluationContracts(unittest.TestCase):

    def test_missed_detection_counts_as_disease_error(self):
        rows = [
            {"class_id": 1, "health": 1, "label_quality": "verified"},
            {"class_id": 3, "health": 1, "label_quality": "verified"},
            {"class_id": 0, "health": 0, "label_quality": "verified"},
        ]
        decoded = {
            "q": np.array([0.1, 0.9, 0.1]),
            "prediction": np.array([0, 2, 0]),
            "flat_prediction": np.array([0, 2, 0]),
        }
        metrics = disease_metrics(rows, decoded, taxonomy())
        self.assertEqual(metrics["disease_accuracy_all_positive"], 0.5)
        self.assertEqual(metrics["n_detected_matched_diseased"], 1)

    def test_external_prediction_space_is_not_masked(self):
        rows = [{"class_id": 1, "health": 1, "label_quality": "verified"}]
        decoded = {
            "q": np.array([0.9]),
            "prediction": np.array([2]),
            "flat_prediction": np.array([2]),
        }
        metrics = disease_metrics(rows, decoded, taxonomy())
        self.assertEqual(metrics["macro_f1"], 0)
        self.assertEqual(metrics["confusion_labels"], [1, 2])

    def test_uncertain_health_labels_are_excluded(self):
        rows = [
            {"class_id": 0, "health": 0, "label_quality": "uncertain"},
            {"class_id": 1, "health": 1, "label_quality": "verified"},
        ]
        decoded = {
            "q": np.array([0.9, 0.9]),
            "prediction": np.array([1, 1]),
            "flat_prediction": np.array([1, 1]),
        }
        metrics = disease_metrics(rows, decoded, taxonomy())
        self.assertEqual(metrics["n_health"], 1)
        self.assertIsNone(metrics["fpr"])

    def test_threshold_uses_observed_operating_points(self):
        health = np.array([0, 0, 1, 1])
        q = np.array([0.11, 0.42, 0.43, 0.49])
        threshold = choose_threshold(health, q)
        np.testing.assert_array_equal(q >= threshold, health.astype(bool))

    def test_mask_has_exact_patch_area(self):
        images = torch.ones(1, 3, 28, 28)
        masked = mask_patches(images, torch.tensor([0]), 14)
        self.assertEqual((masked == 0).sum().item(), 3 * 14 * 14)
        self.assertTrue(torch.all(masked[:, :, 14:, 14:] == 1))

    def test_experiments_have_single_factor_ablation_controls(self):
        base = Path(__file__).resolve().parents[1] / "configs" / "disease.yaml"
        full = read_config(base, "full")
        for name in (
            "no_species",
            "global_only",
            "mean_local",
            "standard_ce",
            "random_sampling",
            "ce_equivalent",
            "linear_probe",
            "lora_global",
            "resnet50",
            "convnext_tiny",
        ):
            variant = read_config(base, name)
            self.assertEqual(variant["data"], full["data"])
            self.assertEqual(variant["train"]["epochs"], full["train"]["epochs"])


if __name__ == "__main__":
    unittest.main()
