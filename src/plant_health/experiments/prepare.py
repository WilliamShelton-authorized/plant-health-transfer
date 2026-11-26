"""Load the three backbones and record real-image CPU preparation results."""

from pathlib import Path
import json
import os
import time
import torch
import yaml
from plant_health.config import read_config, write_json, environment
from plant_health.datasets.manifest import ManifestDataset, read_manifest, manifest_stats
from plant_health.datasets.release import read_release
from plant_health.experiments.baselines import METHODS, SPECIES_RUNS
from plant_health.experiments.objectives import WEIGHTS, candidates
from plant_health.models.model import PlantHealthModel, parameter_counts
from plant_health.paths import CONFIGS, MANIFESTS, METADATA, PLANS, ROOT


def main():
    os.chdir(ROOT)
    torch.set_num_threads(2)
    species = json.loads((METADATA / "species.json").read_text())["classes"]
    models, matrix = ([], [])
    for name in (*SPECIES_RUNS, *METHODS):
        stage = "species" if name in SPECIES_RUNS else "disease"
        cfg = read_config(CONFIGS / (stage + ".yaml"), name)
        if stage == "species":
            target = PLANS / "species" / (name + ".yaml")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(yaml.safe_dump(cfg, sort_keys=False))
            model = PlantHealthModel(cfg, species_classes=species)
            models.append(
                {
                    "experiment": name,
                    "parameters": parameter_counts(model),
                    "initial_weights_loaded": True,
                }
            )
            del model
        for seed in (0,) if stage == "species" else (0, 1, 2):
            matrix.append(
                {
                    "experiment": name,
                    "seed": seed,
                    "stage": stage,
                    "epochs": cfg["train"]["epochs"],
                    "input_size": cfg["data"]["image_size"],
                    "effective_batch": cfg["train"]["batch_size"]
                    * cfg["train"]["grad_accum_steps"],
                    "status": "not_trained",
                }
            )
    candidates(read_config(CONFIGS / "disease.yaml", "full"), PLANS / "lambda")
    cfg = read_config(CONFIGS / "disease.yaml", "full")
    cfg["init_species"] = None
    model = PlantHealthModel(cfg, 89, species_classes=species).eval()
    dataset = ManifestDataset(
        cfg["data"]["manifest"], cfg["data"]["root"], "train", cfg["data"]["image_size"]
    )
    with torch.inference_mode():
        output = model(dataset[0]["image"][None])
    release = read_release(METADATA / "data_release.json")
    write_json(
        PLANS / "pretrain_experiment_matrix.json",
        {
            "methods": matrix,
            "lambda_candidates": list(WEIGHTS),
            "lambda_selection": "seed0 validation flat Macro-F1 only",
            "formal_training_runs_expected": 39,
        },
    )
    sources = sorted(
        (
            str(p)
            for directory in ("src", "scripts", "configs")
            for p in Path(directory).rglob("*")
            if p.suffix in (".py", ".yaml", ".sbatch")
        )
    )
    write_json(
        PLANS / "pretrain_snapshot.json",
        {"data_release_id": release["release_id"], "files": sources},
    )
    write_json(
        METADATA / "pretrain_readiness.json",
        {
            "status": "cpu_preparation_complete_gpu_smoke_pending",
            "completed_unix": time.time(),
            "data_release_id": release["release_id"],
            "datasets": {
                name: manifest_stats(read_manifest(MANIFESTS / (name + ".csv")))
                for name in ("plantnet", "plantwild")
            },
            "backbones": models,
            "class_coverage": json.loads((METADATA / "automatic_audit.json").read_text())[
                "class_coverage"
            ],
            "real_image_cpu_forward": {
                "image_id": dataset.rows[0]["image_id"],
                "logits_shape": list(output["logits"].shape),
                "attention_tokens": output["attention"].shape[-1],
                "finite": bool(torch.isfinite(output["logits"]).all()),
                "recognition_metrics_reported": False,
            },
            "environment": environment("cpu"),
            "gpu_requested": False,
            "training_started": False,
            "auto_start_training": False,
            "campus_images": "not_provided",
        },
    )


if __name__ == "__main__":
    main()
