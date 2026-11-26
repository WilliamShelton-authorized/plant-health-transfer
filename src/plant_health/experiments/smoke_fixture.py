"""Full D loop on synthetic images with the supplied real 89-class taxonomy."""

from PIL import Image
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from plant_health.config import seed_everything, write_json
from plant_health.datasets.manifest import write_manifest
from plant_health.datasets.release import freeze_release
from plant_health.evaluation.analyze import summarize
from plant_health.experiments.objectives import (
    candidates,
    run_candidate,
    select_weight,
    lock_variants,
    run_locked,
)
from plant_health.models.model import PlantHealthModel
from plant_health.paths import relative


def run(output, taxonomy_path):
    root = relative(output)
    root.mkdir(parents=True)
    torch.set_num_threads(2)
    seed_everything(0)
    classes = json.loads(Path(taxonomy_path).read_text())["classes"]
    assert len(classes) == 89 and sum((c["health"] == 0 for c in classes)) == 30
    meta = root / "metadata"
    species = [
        {"id": i, "species_id": "fixture_" + str(i), "name": "synthetic species " + str(i)}
        for i in range(2)
    ]
    write_json(meta / "species.json", {"classes": species})
    write_json(meta / "taxonomy.json", {"classes": classes})
    rng = np.random.default_rng(11)
    rows = []
    for split in ("train", "val", "test"):
        for item in classes:
            for sample in range(1 if split == "train" else 2):
                filename = f"{split}/{item['id']}_{sample}.png"
                file = root / "raw" / filename
                file.parent.mkdir(exist_ok=True, parents=True)
                Image.fromarray(rng.integers(0, 256, (28, 28, 3), dtype=np.uint8)).save(file)
                rows.append(
                    {
                        "image_id": "fixture89/" + filename,
                        "path": filename,
                        "dataset": "synthetic_89",
                        "split": split,
                        "class_id": item["id"],
                        "health": item["health"],
                        "host": item["host"],
                        "species_id": item["id"] % 2,
                        "group_id": filename,
                        "label_quality": "verified",
                    }
                )
    write_manifest(root / "plantwild.csv", rows)
    write_manifest(root / "plantnet.csv", rows)
    release = freeze_release(
        meta / "release.json",
        root / "plantnet.csv",
        root / "plantwild.csv",
        meta / "species.json",
        meta / "taxonomy.json",
    )
    cfg = {
        "protocol": {"id": "dda4220-v2", "purpose": "fixture"},
        "seed": 0,
        "stage": "species",
        "run_root": str(root / "runs"),
        "run_name": "full",
        "init_species": None,
        "data": {
            "root": str(root / "raw"),
            "manifest": str(root / "plantwild.csv"),
            "species_classes": str(meta / "species.json"),
            "taxonomy": str(meta / "taxonomy.json"),
            "image_size": 28,
            "release": str(meta / "release.json"),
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
            "lora": {"rank": 2, "alpha": 4, "dropout": 0.0},
            "num_species": 2,
        },
        "loss": {"kind": "hierarchical", "disease_weight": 1.0},
        "train": {
            "device": "cpu",
            "cpu_threads": 2,
            "workers": 0,
            "epochs": 2,
            "batch_size": 16,
            "grad_accum_steps": 2,
            "lr_backbone": 0.001,
            "lr_head": 0.001,
            "weight_decay": 0.0001,
            "lora_weight_decay": 0.0,
            "warmup_epochs": 0,
            "sampling": "host_balanced",
            "grad_clip": 1.0,
            "amp": False,
        },
    }
    model = PlantHealthModel(cfg, species_classes=species)
    model.export_species(
        root / "mock_species/species_base.pt", {"data_release_id": release["release_id"]}
    )
    cfg["stage"], cfg["init_species"] = ("disease", str(root / "mock_species/species_base.pt"))
    plan = candidates(cfg, root / "lambda_plan")
    runs = [run_candidate(job["config"]) for job in plan["jobs"]]
    decision_path = root / "lambda_fixture_decision.json"
    selection = select_weight(runs, decision_path)
    locked = lock_variants(decision_path, root / "locked", root / "locked_runs")
    metric_files = []
    for job in locked["jobs"]:
        if job["experiment"] == "no_species":
            continue
        run_dir = run_locked(job["config"])
        metric_files.append(root / "locked_runs/eval" / run_dir.name / "plantwild/metrics.json")
    aggregates = summarize(metric_files, root / "summary")
    result = {
        "purpose": "fixture",
        "production_results": False,
        "raw_classes": 89,
        "healthy_classes": 30,
        "diseased_classes": 59,
        "coarse_classes": 60,
        **{
            "n_" + split: sum((r["split"] == split for r in rows))
            for split in ("train", "val", "test")
        },
        "lambda_candidates_run": len(runs),
        "lambda_fixture_selected": selection["disease_weight"],
        "formal_lambda": "pending_real_validation",
        "matched_test_runs": len(metric_files),
        "seeds": [0, 1, 2],
        "methods": [x["experiment"] for x in aggregates],
        "note": "Random small DINO, synthetic pictures, real taxonomy only; no recognition conclusion.",
    }
    write_json(root / "D_smoke_result.json", result)
    print("D_SMOKE_OK", json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--taxonomy", required=True)
    args = parser.parse_args()
    run(args.out, args.taxonomy)
