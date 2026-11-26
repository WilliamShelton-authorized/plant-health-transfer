"""Generate shared offline fixtures and independent A/B/C/D training configs."""

from PIL import Image
from copy import deepcopy
import argparse
import json
import numpy as np
import os
import torch
import yaml
from plant_health.config import write_json, seed_everything, read_experiments
from plant_health.datasets.manifest import Taxonomy, write_manifest
from plant_health.datasets.prepare import plantnet, plantwild
from plant_health.datasets.release import freeze_release
from plant_health.models.model import PlantHealthModel
from plant_health.paths import CONFIGS, ROOT, RUNS, relative


def bootstrap(output):
    root = relative(output)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    seed_everything(0)
    raw = root / "raw"
    pn, pw = (raw / "plantnet", raw / "plantwild")
    meta, manifests, configs = (root / "metadata", root / "manifests", root / "configs")
    for p in (meta, manifests, configs):
        p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def image(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (28, 28, 3), dtype=np.uint8)).save(path)

    class_map, names = (pn / "class_idx_to_species_id.json", pn / "species_names.json")
    pn.mkdir(parents=True, exist_ok=True)
    write_json(class_map, {"0": "2002", "1": "1001"})
    write_json(names, {"2002": "fixture_species_a", "1001": "fixture_species_b"})
    for split, n in (("train", 3), ("val", 1), ("test", 1)):
        for species in ("2002", "1001"):
            for i in range(n):
                image(pn / split / species / f"{species}_{split}_{i}.png")
    pn_rows, species = plantnet(pn, class_map, names, raw)
    write_manifest(manifests / "plantnet.csv", pn_rows)
    write_json(meta / "species.json", {"classes": species})
    classes = [
        {"id": i, "name": name, "host": host, "health": health}
        for i, (name, host, health) in enumerate(
            [("a_healthy", "a", 0), ("a_rust", "a", 1), ("b_healthy", "b", 0), ("b_rust", "b", 1)]
        )
    ]
    write_json(meta / "plantwild_taxonomy.json", {"classes": classes})
    lines = []
    for item in classes:
        for split, mode, n in (("train", 1, 3), ("val", 2, 1), ("test", 0, 1)):
            for i in range(n):
                filename = f"{split}_{i}.png"
                image(pw / "images" / item["name"] / filename)
                lines.append(f"author_layout/{item['name']}/{filename}={item['id']}={mode}")
    (pw / "trainval.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pw_rows = plantwild(pw, Taxonomy(classes), raw)
    write_manifest(manifests / "plantwild.csv", pw_rows)
    release = freeze_release(
        meta / "data_release.json",
        manifests / "plantnet.csv",
        manifests / "plantwild.csv",
        meta / "species.json",
        meta / "plantwild_taxonomy.json",
    )
    cfg = {
        "protocol": {"id": "dda4220-v2", "purpose": "fixture"},
        "seed": 0,
        "stage": "species",
        "run_root": str(root / "runs"),
        "experiment": "species_dino",
        "init_species": None,
        "data": {
            "root": str(raw),
            "manifest": str(manifests / "plantnet.csv"),
            "taxonomy": str(meta / "plantwild_taxonomy.json"),
            "species_classes": str(meta / "species.json"),
            "release": str(meta / "data_release.json"),
            "image_size": 28,
        },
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
            "adaptation": "lora",
            "fusion": "guided",
            "attention_dim": 16,
            "num_species": len(species),
            "lora": {"rank": 2, "alpha": 4, "dropout": 0.0},
        },
        "loss": {"kind": "hierarchical", "disease_weight": 1.0},
        "train": {
            "device": "cpu",
            "cpu_threads": 2,
            "epochs": 2,
            "batch_size": 2,
            "grad_accum_steps": 2,
            "workers": 0,
            "lr_backbone": 0.001,
            "lr_head": 0.001,
            "weight_decay": 0.0001,
            "lora_weight_decay": 0.0,
            "warmup_epochs": 0,
            "sampling": "random",
            "amp": False,
        },
    }
    cfg["train"]["grad_clip"] = 1.0
    model = PlantHealthModel(cfg, species_classes=species)
    base = root / "mock_species" / "species_base.pt"
    model.export_species(base, {"source": "random_initialization_not_a_trained_plant_encoder"})
    matrix = read_experiments(ROOT / CONFIGS)
    from plant_health.config import merge_dict

    for name in [
        "species_dino",
        "species_linear_probe",
        "species_resnet50",
        "species_convnext_tiny",
        "linear_probe",
        "lora_global",
        "full",
        "global_only",
        "mean_local",
        "standard_ce",
        "random_sampling",
        "no_species",
        "direct_lora_global",
        "ce_equivalent",
        "resnet50",
        "convnext_tiny",
    ]:
        sample = deepcopy(cfg)
        if not name.startswith("species_"):
            sample["stage"] = "disease"
            sample["init_species"] = str(base)
            sample["data"]["manifest"] = str(manifests / "plantwild.csv")
            sample["train"]["sampling"] = "host_balanced"
        sample = merge_dict(sample, matrix[name])
        sample["experiment"] = name
        sample["model"]["backbone"]["pretrained"] = False
        if "resnet" in name or "convnext" in name:
            sample["model"]["backbone"].pop("architecture", None)
            sample["data"]["image_size"] = 64
            if sample["stage"] == "disease":
                parent = "species_resnet50" if name == "resnet50" else "species_convnext_tiny"
                sample["init_species"] = str(root / "runs" / f"{parent}_seed0" / "species_base.pt")
        (configs / f"{name}.yaml").write_text(
            yaml.safe_dump(sample, sort_keys=False), encoding="utf-8"
        )
    features = {
        "purpose": "fixture",
        "source": "random_tensors_not_model_features",
        "cls": torch.randn(4, 384),
        "patch": torch.randn(4, 256, 384),
        "grid": [16, 16],
        "logits": torch.randn(4, 89),
        "targets": torch.tensor([0, 33, 1, 34]),
        "healthy_ids": list(range(33)),
        "diseased_ids": list(range(33, 89)),
    }
    torch.save(features, root / "production_shape_tensors.pt")
    card = {
        "purpose": "fixture",
        "production_results": False,
        "data_release_id": release["release_id"],
        "n_species": 2,
        "n_categories": 4,
        "backbone": "random official DINOv2 blocks: depth=2, dim=48, input=28",
        "model_paths": "A/B/C/D may train independently against mock_species/species_base.pt",
        "shape_tensors": "random tensors with production shapes; synthetic class partitions",
    }
    write_json(root / "fixture_card.json", card)
    return card


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(RUNS / "team_fixture"))
    args = parser.parse_args()
    print(json.dumps(bootstrap(args.out), indent=2))


if __name__ == "__main__":
    main()
