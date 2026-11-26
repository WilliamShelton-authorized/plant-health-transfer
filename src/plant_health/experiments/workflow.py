"""Single-GPU experiment entrypoint; run separate jobs with CUDA_VISIBLE_DEVICES."""

from plant_health.paths import (
    DECISIONS,
    CONFIGS,
    METADATA,
    PLANS,
    RAW,
    RESULTS,
    RUNS,
    WEIGHTS_DIR,
    ROOT,
)
from types import SimpleNamespace
import argparse
import json
import yaml
from plant_health.config import read_config
from plant_health.evaluation.analyze import summarize
from plant_health.experiments.baselines import MATCHED_METHODS, run_one, make_plan, local_controls
from plant_health.experiments.objectives import (
    candidates,
    run_candidate,
    select_weight,
    lock_variants,
    run_locked,
)


def species_plan(name):
    cfg = read_config(CONFIGS / "species.yaml", name)
    target = PLANS / "species" / (name + ".yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return target


def lambda_plan():
    path = PLANS / "lambda/plan.json"
    return (
        json.loads(path.read_text())
        if path.is_file()
        else candidates(read_config(CONFIGS / "disease.yaml", "full"), PLANS / "lambda")
    )


def baseline_plan():
    return make_plan(
        SimpleNamespace(
            config_dir=str(CONFIGS),
            data_root=str(RAW),
            release=str(METADATA / "data_release.json"),
            review=str(METADATA / "review_decision.json"),
            species_base=str(RUNS / "species_dino_seed0/species_base.pt"),
            raw_weights=str(WEIGHTS_DIR / "dinov2_vits14.pth"),
            out=str(PLANS / "baselines"),
            run_root=str(RUNS),
            device="cuda",
        )
    )


def final_plan():
    lock_variants(
        str(DECISIONS / "lambda.json"),
        str(PLANS / "final"),
        str(RUNS),
        raw_weights=str(WEIGHTS_DIR / "dinov2_vits14.pth"),
    )
    local_controls(str(PLANS / "final"))


def summarize_results():
    from plant_health.experiments.baselines import summarize as transfer_summary

    summarize(sorted((RUNS / "eval").glob("*/plantwild/metrics.json")), str(RESULTS))
    transfer_summary(str(RUNS), str(RESULTS / "transfer"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("species")
    p.add_argument(
        "--experiment",
        choices=["species_dino", "species_resnet50", "species_convnext_tiny"],
        default="species_dino",
    )
    sub.add_parser("lambda")
    sub.add_parser("plan")
    p = sub.add_parser("run")
    p.add_argument("--experiment", required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    p.add_argument("--resume")
    sub.add_parser("summary")
    args = parser.parse_args()
    import os

    os.chdir(ROOT)
    if args.command == "species":
        print(run_one(species_plan(args.experiment)))
    elif args.command == "lambda":
        plan = lambda_plan()
        runs = [run_candidate(job["config"]) for job in plan["jobs"]]
        result = select_weight(runs, str(DECISIONS / "lambda.json"))
        print("Validation-selected lambda:", result["disease_weight"])
    elif args.command == "plan":
        baseline_plan()
        final_plan()
    elif args.command == "run":
        name = f"{args.experiment}_seed{args.seed}.yaml"
        final = PLANS / "final" / name
        matched = args.experiment in MATCHED_METHODS
        config = final if matched else PLANS / "baselines" / name
        print(run_locked(config, args.resume) if matched else run_one(config, args.resume))
    else:
        summarize_results()


if __name__ == "__main__":
    main()
