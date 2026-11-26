"""Result tables, capture-condition breakdowns and equal-area occlusion."""

from collections import defaultdict
from pathlib import Path
from sklearn.metrics import f1_score
import argparse
import csv
import json
import numpy as np
import os
import re
import torch
from plant_health.config import write_json
from plant_health.evaluation.occlusion import occlusion
from plant_health.paths import RAW, RUNS, ROOT, relative


def summarize(metric_paths, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, groups, cohorts = ([], defaultdict(list), defaultdict(list))
    for path in metric_paths:
        metrics = json.loads(Path(path).read_text(encoding="utf-8"))
        run = Path(metrics["checkpoint"]).parent.name
        experiment = metrics["experiment"]
        if (
            metrics["stage"] == "disease"
            and metrics["loss_kind"] == "hierarchical"
            and (metrics["disease_weight"] is not None)
        ):
            experiment += "_lambda" + str(metrics["disease_weight"])
        experiment += "_" + metrics["stage"]
        dataset = Path(metrics["manifest"]).stem
        split = metrics["split"]
        manifest_id = metrics["evaluation_manifest"]
        scope = metrics["evaluation_scope"] if metrics["stage"] == "disease" else "species"
        cohort = (dataset, split, manifest_id, scope)
        condition = metrics["condition_id"]
        group = (experiment, condition, *cohort)
        record = {
            "run": run,
            "experiment": experiment,
            "dataset": dataset,
            "split": split,
            "condition_id": condition,
            "purpose": metrics["purpose"],
            "evaluation_manifest": manifest_id,
            "evaluation_scope": scope,
            **{k: v for k, v in metrics.items() if isinstance(v, (int, float)) or v is None},
        }
        records.append(record)
        groups[group].append(record)
        if "roc" in metrics:
            cohorts[cohort].append((experiment + "/" + run, metrics["roc"]))
    fields = sorted(set().union(*(r.keys() for r in records)))
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    aggregate = []
    excluded = {
        "run",
        "experiment",
        "dataset",
        "split",
        "evaluation_manifest",
        "evaluation_scope",
        "condition_id",
        "purpose",
        "seed",
    }
    for (experiment, condition, dataset, split, manifest_id, scope), rows in groups.items():
        result = {
            "experiment": experiment,
            "dataset": dataset,
            "split": split,
            "evaluation_manifest": manifest_id,
            "evaluation_scope": scope,
            "condition_id": condition,
            "n_runs": len(rows),
        }
        for key in fields:
            values = [r.get(key) for r in rows if isinstance(r.get(key), (int, float))]
            if values and key not in excluded:
                result[key + "_mean"] = float(np.mean(values))
                result[key + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        aggregate.append(result)
    write_json(output / "mean_std.json", aggregate)
    if cohorts:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for number, ((dataset, split, manifest_id, scope), curves) in enumerate(cohorts.items(), 1):
            figure, ax = plt.subplots(figsize=(5, 4))
            for label, roc in curves:
                ax.plot(roc["fpr"], roc["tpr"], label=label)
            ax.set(
                xlabel="Healthy false-positive rate",
                ylabel="Diseased true-positive rate",
                xlim=(0, 1),
                ylim=(0, 1),
                title=f"{dataset} / {split}",
            )
            ax.legend(fontsize=7)
            figure.tight_layout()
            suffix = re.sub("[^A-Za-z0-9_-]", "_", dataset + "_" + split + "_" + str(number))
            filename = "roc.png" if len(cohorts) == 1 else f"roc_{suffix}.png"
            figure.savefig(output / filename, dpi=160)
            plt.close(figure)
    return aggregate


def group_breakdown(predictions, by, output):
    with Path(predictions).open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for row in records:
        if (
            row["label_quality"] == "verified"
            and row["health"] in ("0", "1")
            and (int(row["class_id"]) >= 0)
        ):
            groups[row[by] or "unrecorded"].append(row)
    summaries = []
    for group, rows in sorted(groups.items()):
        health = np.array([int(r["health"]) for r in rows])
        pred_h = np.array([int(r["prediction"]) > 0 for r in rows])
        healthy, positive = (health == 0, health == 1)
        summaries.append(
            {
                "group": group,
                "n": len(rows),
                "n_healthy": int(healthy.sum()),
                "n_diseased": int(positive.sum()),
                "health_macro_f1": float(
                    f1_score(health, pred_h, labels=[0, 1], average="macro", zero_division=0)
                ),
                "fpr": float(pred_h[healthy].mean()) if healthy.any() else None,
                "tpr": float(pred_h[positive].mean()) if positive.any() else None,
            }
        )
    write_json(
        output,
        {"group_by": by, "evaluation_scope": "verified_matched_categories", "groups": summaries},
    )
    return summaries


@torch.inference_mode()
def retention(before, after, species_base, output, atol=0.0001):
    before, after = (Path(before), Path(after))
    first = json.loads((before / "metrics.json").read_text(encoding="utf-8"))
    second = json.loads((after / "metrics.json").read_text(encoding="utf-8"))
    first_outputs = torch.load(before / "logits.pt", weights_only=True)
    second_outputs = torch.load(after / "logits.pt", weights_only=True)
    ids = first_outputs["image_ids"]
    logits_before, logits_after = (first_outputs["logits"], second_outputs["logits"])
    difference = float((logits_before - logits_after).abs().max())
    passed = bool(np.isfinite(difference) and difference <= atol)
    result = {
        "n_images": len(ids),
        "species_base": str(relative(species_base)),
        "before_checkpoint": first["checkpoint"],
        "after_checkpoint": second["checkpoint"],
        "evaluation_manifest": first["evaluation_manifest"],
        "purpose": first["purpose"],
        "max_abs_logit_difference": difference,
        "atol": atol,
        "passed": passed,
        "before_macro_f1": first["macro_f1"],
        "after_macro_f1": second["macro_f1"],
        "interpretation": "preservation_of_the_isolated_species_path",
    }
    write_json(output, result)
    return result


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("summarize")
    p.add_argument("--metrics", nargs="+", required=True)
    p.add_argument("--out", default=str(RUNS / "summary"))
    p = commands.add_parser("groups")
    p.add_argument("--predictions", required=True)
    p.add_argument("--by", required=True, choices=["host", "lighting", "distance", "background"])
    p.add_argument("--out", required=True)
    p = commands.add_parser("occlusion")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", default=str(RAW))
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-images", type=int, default=20)
    p.add_argument("--fraction", type=float, default=0.1)
    p.add_argument("--random-repeats", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p = commands.add_parser("retention")
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--species-base", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--atol", type=float, default=0.0001)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.metrics, args.out)
    elif args.command == "groups":
        group_breakdown(args.predictions, args.by, args.out)
    elif args.command == "retention":
        retention(args.before, args.after, args.species_base, args.out, args.atol)
    else:
        occlusion(
            args.checkpoint,
            args.manifest,
            args.root,
            args.out,
            args.device,
            args.max_images,
            args.fraction,
            args.random_repeats,
            args.seed,
        )


if __name__ == "__main__":
    main()
