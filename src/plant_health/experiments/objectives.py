"""Role D: validation-only lambda selection and matched Full/loss/sampling runs."""

from copy import deepcopy
from pathlib import Path
import argparse
import json
import os
import torch
import yaml
from plant_health.config import read_config, write_json
from plant_health.paths import RUNS, ROOT, relative

WEIGHTS = (0.25, 0.5, 1.0, 2.0)


def signature(cfg, provenance):
    return {
        "model": cfg["model"],
        "train": cfg["train"],
        "protocol": cfg["protocol"],
        "manifest": provenance["manifest"],
        "species_base": cfg["init_species"],
    }


def candidates(full_config, output):
    out = relative(output)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for weight in WEIGHTS:
        cfg = deepcopy(full_config)
        cfg["seed"], cfg["experiment"] = (0, "full")
        tag = str(weight).replace(".", "p")
        cfg["run_root"] = str(out / ("lambda_" + tag) / "runs")
        cfg["loss"]["disease_weight"] = weight
        path = out / ("lambda_" + tag + ".yaml")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        jobs.append(
            {
                "weight": weight,
                "config": str(path),
                "run": str(Path(cfg["run_root"]) / "full_seed0"),
                "status": "planned_not_executed",
            }
        )
    plan = {
        "purpose": full_config["protocol"]["purpose"],
        "phase": "validation_only",
        "criterion": "flat_macro_f1",
        "test_evaluation": "not_performed",
        "jobs": jobs,
    }
    write_json(out / "plan.json", plan)
    return plan


def run_candidate(config_path, resume=None):
    from plant_health.training.train import train

    cfg = read_config(config_path)
    return train(cfg, resume=resume)


def select_weight(runs, output):
    entries = []
    for run_path in runs:
        run = relative(run_path)
        selected = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        summary = json.loads((run / "summary.json").read_text())
        entries.append(
            {
                "weight": selected["config"]["loss"]["disease_weight"],
                "validation_flat_macro_f1": summary["best_metrics"]["flat_macro_f1"],
                "run": str(run),
                "checkpoint": str(run / "best.pt"),
                "summary_file": str(run / "summary.json"),
            }
        )
    winner = max(
        entries, key=lambda x: (x["validation_flat_macro_f1"], -abs(x["weight"] - 1), -x["weight"])
    )
    reference = torch.load(
        Path(entries[0]["run"]) / "best.pt", map_location="cpu", weights_only=True
    )
    result = {
        "status": "selected",
        "purpose": reference["config"]["protocol"]["purpose"],
        "disease_weight": winner["weight"],
        "criterion": "validation_flat_macro_f1",
        "seed": 0,
        "test_data_used": False,
        "tie_rule": "closest_to_1_then_smaller_weight",
        "comparison_signature": signature(reference["config"], reference["provenance"]),
        "candidates": sorted(entries, key=lambda x: x["weight"]),
        "reference": {"config": reference["config"], "provenance": reference["provenance"]},
    }
    write_json(output, result)
    return result


def lock_variants(decision_path, output, run_root, seeds=(0, 1, 2), raw_weights=None):
    decision = json.loads(Path(decision_path).read_text(encoding="utf-8"))
    cfg = decision["reference"]["config"]
    raw = relative(raw_weights) if raw_weights else None
    out = relative(output)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for experiment in ("full", "standard_ce", "random_sampling", "no_species"):
        for seed in seeds:
            sample = deepcopy(cfg)
            sample.update(experiment=experiment, seed=seed, run_root=str(relative(run_root)))
            sample["loss"]["disease_weight"] = decision["disease_weight"]
            sample["lambda_decision"] = {"path": str(relative(decision_path))}
            if experiment == "standard_ce":
                sample["loss"]["kind"] = "ce"
            elif experiment == "random_sampling":
                sample["train"]["sampling"] = "random"
            elif experiment == "no_species":
                sample["init_species"] = None
                if raw is not None:
                    sample["model"]["backbone"]["weights"] = str(raw)
            path = out / f"{experiment}_seed{seed}.yaml"
            path.write_text(yaml.safe_dump(sample, sort_keys=False), encoding="utf-8")
            jobs.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "config": str(path),
                    "owner": (
                        "C" if experiment == "full" else "B" if experiment == "no_species" else "D"
                    ),
                }
            )
    result = {
        "purpose": decision["purpose"],
        "lambda_decision": str(relative(decision_path)),
        "disease_weight": decision["disease_weight"],
        "jobs": jobs,
    }
    write_json(out / "plan.json", result)
    return result


def run_locked(config_path, resume=None):
    from plant_health.experiments.baselines import run_one

    return run_one(config_path, resume)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("candidates")
    p.add_argument("--config", required=True)
    p.add_argument("--experiment", default=None)
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--out", required=True)
    for name in ("train-lambda", "run"):
        p = subs.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--resume")
    p = subs.add_parser("select")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p = subs.add_parser("lock")
    p.add_argument("--decision", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run-root", default=str(RUNS))
    p.add_argument("--raw-weights", help="Current-machine original DINO weights for No Species")
    args = parser.parse_args()
    if args.command == "candidates":
        result = candidates(read_config(args.config, args.experiment, args.set), args.out)
    elif args.command == "train-lambda":
        result = str(run_candidate(args.config, args.resume))
    elif args.command == "select":
        result = select_weight(args.runs, args.out)
        result = {k: v for k, v in result.items() if k != "reference"}
    elif args.command == "lock":
        result = lock_variants(args.decision, args.out, args.run_root, raw_weights=args.raw_weights)
    else:
        result = str(run_locked(args.config, args.resume))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
