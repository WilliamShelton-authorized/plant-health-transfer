"""Allocated-GPU checks using real images and the full architectures, no reported experiment scores."""

from copy import deepcopy
from pathlib import Path
from torch.utils.data import DataLoader, Subset
import json
import os
import argparse
import torch
from plant_health.config import read_config, write_json
from plant_health.datasets.manifest import ManifestDataset, Taxonomy
from plant_health.models.artifacts import atomic_save
from plant_health.models.model import PlantHealthModel, load_checkpoint
from plant_health.paths import CONFIGS, PLANS, RUNS, ROOT
from plant_health.training.engine import evaluate_logits
from plant_health.training.losses import DiseaseLoss


def check(cfg, directory, micro):
    species = json.loads(Path(cfg["data"]["species_classes"]).read_text())["classes"]
    taxonomy = Taxonomy.load(cfg["data"]["taxonomy"])
    cfg = deepcopy(cfg)
    cfg["protocol"]["purpose"] = "development"
    model = PlantHealthModel(
        cfg, 89 if cfg["stage"] == "disease" else 0, species_classes=species
    ).cuda()
    dataset = ManifestDataset(
        cfg["data"]["manifest"], cfg["data"]["root"], "train", 224, train=True
    )
    indices = list(range(32))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0001)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    for batch in DataLoader(Subset(dataset, indices), batch_size=micro):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(batch["image"].cuda())["logits"]
            if cfg["stage"] == "species":
                loss = torch.nn.functional.cross_entropy(logits, batch["species_id"].cuda())
            else:
                loss, _ = DiseaseLoss(taxonomy, "hierarchical", 1.0).cuda()(
                    logits.float(), batch["class_id"].cuda()
                )
        scaler.scale(loss * (len(batch["image"]) / 32)).backward()
    assert any(
        (
            p.grad is not None
            and bool(torch.isfinite(p.grad).all())
            and bool(p.grad.abs().sum() > 0)
            for p in model.parameters()
            if p.requires_grad
        )
    )
    scaler.step(optimizer)
    scaler.update()
    model.eval()
    image = dataset[0]["image"][None].cuda()
    with torch.no_grad():
        before = model(image)["logits"].float().cpu()
    checkpoint = directory / (cfg["stage"] + ".pt")
    atomic_save(
        {
            "config": cfg,
            "state": model.state_dict(),
            "taxonomy": taxonomy.classes if cfg["stage"] == "disease" else [],
            "species_classes": species,
            "threshold": 0.5,
        },
        checkpoint,
    )
    if cfg["stage"] == "species":
        model.export_species(directory / "species_base.pt", {"purpose": "real_image_smoke_only"})
    del model, optimizer
    torch.cuda.empty_cache()
    loaded, _ = load_checkpoint(checkpoint, "cuda")
    with torch.no_grad():
        after = loaded(image)["logits"].float().cpu()
    torch.testing.assert_close(before, after, atol=1e-05, rtol=1e-05)
    metrics, _ = evaluate_logits(
        after, [dataset.rows[0]], cfg["stage"], taxonomy if cfg["stage"] == "disease" else None
    )
    assert metrics
    del loaded
    torch.cuda.empty_cache()


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", choices=["dinov2", "resnet50", "convnext_tiny"], default=["dinov2", "resnet50", "convnext_tiny"])
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    profiles = {}
    token = os.environ["CUDA_VISIBLE_DEVICES"].replace(":", "_")
    out = RUNS / "smoke" / ("gpu_" + token)
    for name in args.backbones:
        directory = out / name
        directory.mkdir(parents=True, exist_ok=True)
        micro = 32
        cfg = read_config(
            str(CONFIGS / "species.yaml"),
            {
                "dinov2": "species_dino",
                "resnet50": "species_resnet50",
                "convnext_tiny": "species_convnext_tiny",
            }[name],
        )
        check(cfg, directory, micro)
        cfg = read_config(str(CONFIGS / "disease.yaml"), "full" if name == "dinov2" else name)
        cfg["protocol"]["purpose"] = "development"
        cfg["init_species"] = str(directory / "species_base.pt")
        check(cfg, directory, micro)
        profiles[name] = micro
    write_json(str(PLANS / "hardware_profile.json"), profiles)
    write_json(
        out / "checks.json",
        {
            "passed": True,
            "real_images": True,
            "formal_results": False,
            "checks": ["forward", "backward", "optimizer", "save", "reload", "evaluation"],
            "micro_batches": profiles,
            "effective_batch": 32,
        },
    )


if __name__ == "__main__":
    main()
