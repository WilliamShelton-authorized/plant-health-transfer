"""Evaluate a fixed checkpoint; external data never select its threshold."""

from pathlib import Path
from torch.utils.data import DataLoader
import argparse
import csv
import os
import time
import torch
from plant_health.config import write_json
from plant_health.datasets.manifest import ManifestDataset, Taxonomy
from plant_health.datasets.protocol import label_space
from plant_health.models.artifacts import preprocessing
from plant_health.models.model import load_checkpoint
from plant_health.paths import RAW, RUNS, ROOT, relative
from plant_health.training.engine import collect_logits, evaluate_logits, save_predictions


def evaluate(
    checkpoint_path,
    manifest,
    root,
    split="test",
    output=str(RUNS / "evaluation"),
    device="cpu",
    batch_size=32,
    task=None,
):
    device = torch.device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    stage = task or model.stage
    cfg = checkpoint["config"]
    dataset = ManifestDataset(manifest, root, split, cfg["data"]["image_size"])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    started = time.perf_counter()
    if stage == "species" and model.stage == "disease":
        outputs = []
        with torch.inference_mode():
            for batch in loader:
                outputs.append(model.forward_species(batch["image"].to(device)).cpu())
        logits = torch.cat(outputs)
    else:
        logits = collect_logits(model, loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    duration = time.perf_counter() - started
    taxonomy = Taxonomy(checkpoint["taxonomy"]) if stage == "disease" else None
    threshold = checkpoint["threshold"] if stage == "disease" else 0.5
    metrics, decoded = evaluate_logits(logits, dataset.rows, stage, taxonomy, threshold)
    metrics.update(
        {
            "stage": stage,
            "manifest": str(relative(manifest)),
            "schema_version": 2,
            "checkpoint": str(relative(checkpoint_path)),
            "label_space": label_space(taxonomy) if taxonomy else None,
            "condition_id": checkpoint["provenance"]["condition_id"],
            "protocol_id": checkpoint["provenance"]["protocol"]["id"],
            "purpose": checkpoint["provenance"]["protocol"]["purpose"],
            "data_release_id": checkpoint["provenance"]["data_release_id"],
            "species_base": checkpoint["provenance"].get("species_base"),
            "species_mapping": checkpoint["provenance"]["species_mapping"],
            "taxonomy": checkpoint["provenance"]["taxonomy"],
            "split": split,
            "threshold": threshold if taxonomy else None,
            "evaluation_manifest": str(relative(manifest)),
            "device": str(device),
            "batch_size": batch_size,
            "preprocess": preprocessing(cfg["data"]["image_size"]),
            "precision": "float32",
            "loss_kind": cfg["loss"]["kind"] if taxonomy else None,
            "experiment": cfg["experiment"],
            "seed": cfg["seed"],
            "disease_weight": cfg["loss"]["disease_weight"] if taxonomy else None,
            "inference_seconds_including_loading_batches": duration,
            "milliseconds_per_image": 1000 * duration / len(dataset),
        }
    )
    output = Path(output)
    write_json(output / "metrics.json", metrics)
    if stage == "species" and metrics.get("per_class"):
        entries = []
        for row in metrics["per_class"]:
            entry = checkpoint["species_classes"][row["class_index"]]
            entries.append({**row, "species_id": entry["species_id"], "name": entry["name"]})
        with (output / "per_class.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    elif stage == "disease" and metrics.get("per_class"):
        entries = metrics["per_class"]
        with (output / "per_class.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    save_predictions(output / "predictions.csv", dataset.rows, logits, stage, decoded)
    torch.save(
        {"logits": logits, "image_ids": [r["image_id"] for r in dataset.rows]}, output / "logits.pt"
    )
    return metrics


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", default=str(RAW))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--task", choices=["species", "disease"])
    args = parser.parse_args()
    metrics = evaluate(
        args.checkpoint,
        args.manifest,
        args.root,
        args.split,
        args.out,
        args.device,
        args.batch_size,
        args.task,
    )
    print({k: v for k, v in metrics.items() if k not in ("roc", "confusion_matrix")})


if __name__ == "__main__":
    main()
