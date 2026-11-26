"""Baseline training and comparison contracts."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import torch
import unittest
from plant_health.config import read_config
from plant_health.datasets.manifest import Taxonomy
from plant_health.experiments.baselines import comparison_signature, summarize
from plant_health.experiments.bootstrap import bootstrap
from plant_health.models.artifacts import read_species_package
from plant_health.models.model import PlantHealthModel
from plant_health.paths import relative
from plant_health.training.losses import DiseaseLoss, coarse_logits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class BBaselineContracts(unittest.TestCase):

    def setUp(self):
        self._temporary = TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.tmp_path = Path(self._temporary.name)

    def test_both_pending_taxonomies_keep_89_outputs_and_correct_ce_30(self):
        healthy = 30
        taxonomy = Taxonomy(
            [
                {"id": i, "name": str(i), "host": "test", "health": int(i >= healthy)}
                for i in range(89)
            ]
        )
        logits = torch.randn(3, 89, requires_grad=True)
        coarse = coarse_logits(logits, taxonomy.healthy, taxonomy.diseased)
        assert coarse.shape == (3, 90 - healthy)
        torch.testing.assert_close(coarse.softmax(1)[:, 0], logits.softmax(1)[:, :healthy].sum(1))
        labels = torch.tensor([0, healthy, 88])
        loss, _ = DiseaseLoss(taxonomy, "ce")(logits, labels)
        expected = torch.nn.functional.cross_entropy(coarse, torch.tensor([0, 1, 89 - healthy]))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        assert torch.isfinite(logits.grad).all()

    def test_both_pending_taxonomies_keep_89_outputs_and_correct_ce_33(self):
        healthy = 33
        taxonomy = Taxonomy(
            [
                {"id": i, "name": str(i), "host": "test", "health": int(i >= healthy)}
                for i in range(89)
            ]
        )
        logits = torch.randn(3, 89, requires_grad=True)
        coarse = coarse_logits(logits, taxonomy.healthy, taxonomy.diseased)
        assert coarse.shape == (3, 90 - healthy)
        torch.testing.assert_close(coarse.softmax(1)[:, 0], logits.softmax(1)[:, :healthy].sum(1))
        labels = torch.tensor([0, healthy, 88])
        loss, _ = DiseaseLoss(taxonomy, "ce")(logits, labels)
        expected = torch.nn.functional.cross_entropy(coarse, torch.tensor([0, 1, 89 - healthy]))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        assert torch.isfinite(logits.grad).all()

    def test_adapter_updates_do_not_change_frozen_species_path(self):
        tmp_path = self.tmp_path
        bootstrap(tmp_path)
        cfg = read_config(tmp_path / "configs/lora_global.yaml")
        classes = read_species_package(cfg["init_species"])["species_classes"]
        model = PlantHealthModel(cfg, 4, species_classes=classes).eval()
        x = torch.randn(2, 3, 28, 28)
        before = model.forward_species(x).detach()
        frozen = {k: p.detach().clone() for k, p in model.named_parameters() if not p.requires_grad}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
        for _ in range(2):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(x)["logits"], torch.tensor([0, 1])).backward()
            optimizer.step()
        torch.testing.assert_close(before, model.forward_species(x), atol=0, rtol=0)
        for k, p in model.named_parameters():
            if k in frozen:
                assert p.grad is None
                torch.testing.assert_close(frozen[k], p, atol=0, rtol=0)
        assert any(
            (
                p.grad is not None and p.grad.abs().sum() > 0
                for k, p in model.named_parameters()
                if "lora_B" in k
            )
        )

    def test_linear_probe_only_trains_disease_head_and_direct_rejects_species(self):
        tmp_path = self.tmp_path
        bootstrap(tmp_path)
        cfg = read_config(tmp_path / "configs/linear_probe.yaml")
        model = PlantHealthModel(cfg, 4)
        assert all(
            (k.startswith("disease_head.") for k, p in model.named_parameters() if p.requires_grad)
        )
        direct = read_config(tmp_path / "configs/direct_lora_global.yaml")
        with self.assertRaises(ValueError):
            PlantHealthModel(direct, 4).forward_species(torch.randn(2, 3, 28, 28))

    def test_transfer_signature_rejects_budget_loss_sampling_changes(self):
        tmp_path = self.tmp_path
        bootstrap(tmp_path)
        cfg = read_config(tmp_path / "configs/lora_global.yaml")
        direct = read_config(tmp_path / "configs/direct_lora_global.yaml")
        assert comparison_signature(cfg) == comparison_signature(direct)
        for group, key, value in (
            ("train", "epochs", 99),
            ("train", "sampling", "host_balanced"),
            ("loss", "kind", "hierarchical"),
        ):
            altered = deepcopy(direct)
            altered[group][key] = value
            assert comparison_signature(cfg) != comparison_signature(altered)

    def test_empty_summary_reports_pending_without_fabricated_metrics(self):
        tmp_path = self.tmp_path
        result = summarize(tmp_path / "absent", tmp_path / "summary")
        assert result["n_evaluated_disease_runs"] == 0
        assert not (tmp_path / "summary/B_cost_and_results.csv").exists()
        statuses = json.loads((tmp_path / "summary/B_experiment_status.json").read_text())
        assert len(statuses) == 18 and all((s["status"] == "pending" for s in statuses))

    def test_resume_with_local_initial_weights_keeps_origin_path(self):
        tmp_path = self.tmp_path
        from plant_health.models.backbones import VisionBackbone
        from plant_health.training.train import train

        bootstrap(tmp_path)
        cfg = read_config(tmp_path / "configs/species_dino.yaml")
        weights = tmp_path / "raw.pt"
        torch.save(
            VisionBackbone(cfg["model"]["backbone"], initialize=False).net.state_dict(), weights
        )
        cfg["model"]["backbone"].update(pretrained=True, weights=str(weights))
        run = train(cfg, stop_after_epoch=1)
        train(cfg, resume=run / "last.pt")
        saved = torch.load(run / "best.pt", weights_only=True)
        assert saved["config"]["model"]["backbone"]["initial_weights"] == str(relative(weights))

    def test_plan_resolves_twenty_runs_from_frozen_release(self):
        tmp_path = self.tmp_path
        from argparse import Namespace
        from plant_health.experiments.baselines import make_plan

        bootstrap(tmp_path / "fixture")
        root = tmp_path / "fixture"
        args = Namespace(
            out=tmp_path / "plan",
            run_root=tmp_path / "runs",
            config_dir=Path(__file__).resolve().parents[1] / "configs",
            data_root=root / "raw",
            release=root / "metadata/data_release.json",
            review=tmp_path / "pending.json",
            species_base=root / "mock_species/species_base.pt",
            raw_weights=tmp_path / "raw.pt",
            device="cpu",
        )
        plan = make_plan(args)
        assert len(plan["jobs"]) == 20
        cfg = read_config(tmp_path / "plan/resnet50_seed2.yaml")
        assert cfg["init_species"] == str(
            relative(tmp_path / "runs/species_resnet50_seed0/species_base.pt")
        )
        assert Path(cfg["data"]["manifest"]) == relative(root / "manifests/plantwild.csv")
        direct = read_config(tmp_path / "plan/direct_lora_global_seed1.yaml")
        assert direct["init_species"] is None and direct["seed"] == 1
