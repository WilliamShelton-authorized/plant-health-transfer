"""B workflow: audit A's package, resolve shared configs, run and tabulate evidence."""

from copy import deepcopy
from pathlib import Path
import argparse
import csv
import json
import os
import statistics
import yaml
from plant_health.config import read_config, write_json
from plant_health.datasets.manifest import Taxonomy, read_manifest, manifest_stats
from plant_health.datasets.protocol import label_space
from plant_health.evaluation.metrics import sample_summary
from plant_health.models.artifacts import read_species_package
from plant_health.paths import CONFIGS, RUNS, ROOT, relative

SPECIES = ("species_resnet50", "species_convnext_tiny")
SPECIES_RUNS = ("species_dino", *SPECIES)
METHODS = (
    "linear_probe",
    "lora_global",
    "direct_lora_global",
    "full",
    "global_only",
    "mean_local",
    "standard_ce",
    "random_sampling",
    "no_species",
    "resnet50",
    "convnext_tiny",
)
MATCHED_METHODS = (
    "full",
    "global_only",
    "mean_local",
    "standard_ce",
    "random_sampling",
    "no_species",
)
DISEASE = (
    "resnet50",
    "convnext_tiny",
    "linear_probe",
    "lora_global",
    "direct_lora_global",
    "no_species",
)


def inspect_a(root, output):
    root = relative(root)
    taxonomy = Taxonomy.load(root / "review/plantwild_taxonomy.json")
    species = json.loads((root / "review/species.json").read_text())["classes"]
    base = read_species_package(root / "gpu-smoke-development/species_base.pt")
    result = {
        "purpose": "handoff_audit_not_recognition_results",
        "n_species": len(species),
        "label_space": label_space(taxonomy),
        "manifests": {
            name: manifest_stats(read_manifest(root / "review" / (name + ".csv")))
            for name in ("plantnet", "plantwild")
        },
        "base": {
            "purpose": base["purpose"],
            "protocol_id": base["protocol_id"],
            "embed_dim": base["embed_dim"],
        },
        "production_ready": False,
    }
    write_json(output, result)
    return result


def make_plan(args):
    out = relative(args.out)
    out.mkdir(parents=True, exist_ok=True)
    run_root = relative(args.run_root)
    jobs = []
    for experiment in (*SPECIES, *DISEASE):
        for seed in (0,) if experiment in SPECIES else (0, 1, 2):
            stage = "species" if experiment in SPECIES else "disease"
            cfg = read_config(Path(args.config_dir) / f"{stage}.yaml", experiment)
            cfg["seed"], cfg["run_root"] = (seed, str(run_root))
            cfg["data"].update(
                root=str(relative(args.data_root)),
                release=str(relative(args.release)),
                review_decision=str(relative(args.review)),
            )
            from plant_health.datasets.release import read_release

            release = read_release(args.release)
            for key, asset in (
                ("manifest", "plantnet_manifest" if stage == "species" else "plantwild_manifest"),
                ("taxonomy", "taxonomy"),
                ("species_classes", "species_classes"),
            ):
                cfg["data"][key] = release["assets"][asset]["path"]
            if experiment in ("resnet50", "convnext_tiny"):
                cfg["init_species"] = str(run_root / f"species_{experiment}_seed0/species_base.pt")
            elif stage == "disease" and cfg["init_species"]:
                cfg["init_species"] = str(relative(args.species_base))
            if cfg["model"]["backbone"]["name"] == "dinov2":
                cfg["model"]["backbone"]["weights"] = str(relative(args.raw_weights))
            cfg["train"]["device"] = args.device
            path = out / f"{experiment}_seed{seed}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            jobs.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "config": str(path),
                    "status": "pending",
                    "config_file": str(relative(path)),
                }
            )
    plan = {
        "purpose": "production_plan_not_results",
        "jobs": jobs,
        "note": "CNN species jobs precede their disease jobs; no_species requires D's locked lambda.",
    }
    write_json(out / "plan.json", plan)
    return plan


def run_one(config_path, resume=None):
    from plant_health.training.train import train
    from plant_health.evaluation.evaluate import evaluate

    cfg = read_config(config_path)
    run = train(cfg, resume=resume)
    evaluation = (
        Path(cfg["run_root"])
        / "eval"
        / run.name
        / ("plantnet" if cfg["stage"] == "species" else "plantwild")
    )
    evaluate(
        run / "best.pt",
        cfg["data"]["manifest"],
        cfg["data"]["root"],
        output=evaluation,
        device=cfg["train"]["device"],
        batch_size=cfg["train"]["batch_size"],
    )
    return run


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def comparison_signature(cfg):
    """All controlled factors; only pre-adaptation, run identity and file paths differ."""
    result = {key: deepcopy(cfg[key]) for key in ("model", "train", "loss", "protocol")}
    result["model"].pop("num_species", None)
    result["model"]["backbone"].pop("weights", None)
    result["model"]["backbone"].pop("initial_weights", None)
    for key in ("device", "workers", "cpu_threads"):
        result["train"].pop(key, None)
    result["image_size"] = cfg["data"]["image_size"]
    return result


def summarize(run_root, output):
    root, out = (Path(run_root), Path(output))
    entries, table = ({}, [])
    stage1 = []
    for name in ("species_dino", *SPECIES):
        run = root / f"{name}_seed0"
        if not (run / "summary.json").is_file():
            continue
        prov = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
        cost = json.loads((run / "training_cost.json").read_text(encoding="utf-8"))
        stage1.append(
            {
                "experiment": name,
                "seed": 0,
                "purpose": prov["protocol"]["purpose"],
                "stage1_seconds": cost["seconds_including_validation_and_export"],
                "trainable_parameters": cost["parameters"]["trainable"],
                "total_parameters": cost["parameters"]["total"],
                "peak_cuda_bytes": cost["peak_cuda_bytes_current_process"],
                "species_base": str(relative(run / "species_base.pt")),
                "cost_path": str(run / "training_cost.json"),
            }
        )
    if stage1:
        write_csv(out / "B_stage1_cost.csv", stage1, list(stage1[0]))
    for path in sorted((root / "eval").glob("*/plantwild/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics["stage"] != "disease" or metrics["split"] != "test":
            continue
        run = root / path.parent.parent.name
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        prov = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
        cost = json.loads((run / "training_cost.json").read_text(encoding="utf-8"))
        identity = (metrics["experiment"], metrics["seed"])
        entries[identity] = (metrics, cfg, prov)
        table.append(
            {
                "experiment": identity[0],
                "seed": identity[1],
                "purpose": metrics["purpose"],
                "condition_id": metrics["condition_id"],
                "data_release_id": metrics["data_release_id"],
                "coarse_classes": prov["label_space"]["coarse_classes"],
                **{
                    k: metrics.get(k)
                    for k in ("flat_macro_f1", "macro_f1", "health_macro_f1", "tpr", "fpr")
                },
                "trainable_parameters": cost["parameters"]["trainable"],
                "total_parameters": cost["parameters"]["total"],
                "stage2_seconds": cost["seconds_including_validation_and_export"],
                "peak_cuda_bytes": cost["peak_cuda_bytes_current_process"],
                "ms_per_image_including_data_loading": metrics["milliseconds_per_image"],
                "checkpoint_bytes": (run / "best.pt").stat().st_size,
                "metrics_path": str(path),
                "checkpoint": metrics["checkpoint"],
            }
        )
    pairs = []
    for adapted, direct in (("lora_global", "direct_lora_global"), ("full", "no_species")):
        deltas = []
        for seed in (0, 1, 2):
            if (adapted, seed) not in entries or (direct, seed) not in entries:
                pairs.append({"pair": f"{adapted}-{direct}", "seed": seed, "status": "pending"})
                continue
            a, ac, ap = entries[adapted, seed]
            b, bc, bp = entries[direct, seed]
            delta = a["flat_macro_f1"] - b["flat_macro_f1"]
            deltas.append(delta)
            pairs.append(
                {
                    "pair": f"{adapted}-{direct}",
                    "seed": seed,
                    "status": "complete",
                    "delta_flat_macro_f1": delta,
                }
            )
        pairs.append(
            {
                "pair": f"{adapted}-{direct}",
                "seed": "aggregate",
                "n_seeds": len(deltas),
                "status": "complete" if len(deltas) == 3 else "partial_or_pending",
                "mean_delta": statistics.mean(deltas) if deltas else None,
                "sample_std_delta": statistics.stdev(deltas) if len(deltas) > 1 else None,
            }
        )
    if table:
        write_csv(out / "B_cost_and_results.csv", table, list(table[0]))
    grouped = {}
    for row in table:
        metrics = entries[row["experiment"], row["seed"]][0]
        key = (
            row["experiment"],
            row["condition_id"],
            metrics["evaluation_manifest"],
            row["purpose"],
        )
        grouped.setdefault(key, []).append(row)
    aggregate = []
    for (name, condition, cohort, purpose), rows in grouped.items():
        record = {
            "experiment": name,
            "condition_id": condition,
            "evaluation_manifest": cohort,
            "purpose": purpose,
            "n_seeds": len(rows),
            "seeds": sorted((r["seed"] for r in rows)),
        }
        for field in (
            "flat_macro_f1",
            "macro_f1",
            "health_macro_f1",
            "tpr",
            "fpr",
            "stage2_seconds",
        ):
            values = [r[field] for r in rows if r[field] is not None]
            record[field + "_mean"], record[field + "_sample_std"] = sample_summary(values)
        aggregate.append(record)
    write_json(out / "B_mean_std.json", aggregate)
    write_json(out / "B_transfer_comparisons.json", pairs)
    status = [
        {
            "experiment": name,
            "seed": seed,
            "status": "evaluated" if (name, seed) in entries else "pending",
        }
        for name in DISEASE
        for seed in (0, 1, 2)
    ]
    write_json(out / "B_experiment_status.json", status)
    return {"n_evaluated_disease_runs": len(table), "comparisons": pairs}


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect-a")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--config-dir", default=str(CONFIGS))
    for key in ("data-root", "release", "review", "species-base", "raw-weights", "out"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--run-root", default=str(RUNS))
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--resume")
    p = sub.add_parser("summarize")
    p.add_argument("--run-root", default=str(RUNS))
    p.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "inspect-a":
        result = inspect_a(args.root, args.out)
    elif args.command == "plan":
        result = make_plan(args)
    elif args.command == "run":
        result = str(run_one(args.config, args.resume))
    else:
        result = summarize(args.run_root, args.out)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()


def local_controls(directory):
    directory = Path(directory)
    jobs = []
    for seed in (0, 1, 2):
        cfg = read_config(directory / f"full_seed{seed}.yaml")
        for name, fusion in [("global_only", "global"), ("mean_local", "mean")]:
            sample = deepcopy(cfg)
            sample["experiment"] = name
            sample["model"]["fusion"] = fusion
            target = directory / f"{name}_seed{seed}.yaml"
            target.write_text(yaml.safe_dump(sample, sort_keys=False), encoding="utf-8")
            jobs.append(str(target))
    return jobs
