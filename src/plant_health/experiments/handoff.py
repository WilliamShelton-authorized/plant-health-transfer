"""Pack explicit run files and compare the conditions of named handoffs."""

from pathlib import Path
import argparse
import json
import os
import torch
from plant_health.config import write_json
from plant_health.paths import ROOT, relative


def pack(run, output, owner, evaluations=(), report=None):
    run = relative(run)
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    cfg, provenance = (checkpoint["config"], checkpoint["provenance"])
    names = [
        "best.pt",
        "last.pt",
        "config.json",
        "provenance.json",
        "history.jsonl",
        "history.csv",
        "environment.json",
        "summary.json",
        "training_cost.json",
    ]
    names += (
        ["species_base.pt", "merge_report.json"]
        if cfg["stage"] == "species"
        else ["calibration.json"]
    )
    files = [run / name for name in names]
    for directory in evaluations:
        files.extend(
            (
                relative(directory) / name
                for name in ("metrics.json", "predictions.csv", "logits.pt")
            )
        )
    if report:
        files.append(relative(report))
    parent = None
    if cfg["init_species"]:
        source = relative(cfg["init_species"])
        parent = {"path": str(source)}
        files.append(source)
    package = {
        "schema_version": 2,
        "owner": owner,
        "stage": cfg["stage"],
        "experiment": cfg["experiment"],
        "seed": cfg["seed"],
        "condition_id": provenance["condition_id"],
        "source_version": provenance["environment"]["source_version"],
        "run": str(run),
        "protocol": provenance["protocol"],
        "data_release_id": provenance["data_release_id"],
        "species_mapping": provenance["species_mapping"],
        "taxonomy": provenance["taxonomy"],
        "backbone": cfg["model"]["backbone"]["name"],
        "parent_species_base": parent,
        "files": [
            {"path": str(path), "bytes": path.stat().st_size} for path in dict.fromkeys(files)
        ],
    }
    write_json(output, package)
    return package


def check(paths):
    packages = [json.loads(Path(path).read_text()) for path in paths]
    releases = sorted({row["data_release_id"] for row in packages})
    shared = ("protocol", "species_mapping", "data_release_id")
    compatible = all((all((row[key] == packages[0][key] for key in shared)) for row in packages))
    return {
        "schema_version": 2,
        "n_runs": len(packages),
        "checks": "passed" if compatible else "different_conditions",
        "data_release_ids": releases,
    }


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pack")
    p.add_argument("--run", required=True)
    p.add_argument("--owner", required=True, choices=list("ABCD"))
    p.add_argument("--evaluation", action="append", default=[])
    p.add_argument("--report")
    p.add_argument("--out", required=True)
    p = commands.add_parser("check")
    p.add_argument("--handoffs", nargs="+", required=True)
    args = parser.parse_args()
    if args.command == "pack":
        print(pack(args.run, args.out, args.owner, args.evaluation, args.report)["run"])
    else:
        print(check(args.handoffs))


if __name__ == "__main__":
    main()
