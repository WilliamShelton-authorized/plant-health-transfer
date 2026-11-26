"""One training task on one explicitly selected CUDA device."""

from pathlib import Path
import argparse
import json
import os
import torch
from plant_health.config import read_config
from plant_health.evaluation.evaluate import evaluate
from plant_health.paths import PLANS, RUNS, ROOT
from plant_health.training.train import train


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    cfg = read_config(args.config)
    profile = json.loads((PLANS / "hardware_profile.json").read_text())
    micro = profile[cfg["model"]["backbone"]["name"]]
    cfg["train"].update(batch_size=micro, grad_accum_steps=32 // micro, workers=args.workers)
    run = Path(cfg["run_root"]) / (cfg["experiment"] + "_seed" + str(cfg["seed"]))
    if not (run / "summary.json").exists():
        last = run / "last.pt"
        train(cfg, resume=last if last.exists() else None)
    if args.candidate:
        return
    dataset = "plantnet" if cfg["stage"] == "species" else "plantwild"
    output = RUNS / "eval" / run.name / dataset
    if not (output / "metrics.json").exists():
        evaluate(
            run / "best.pt",
            cfg["data"]["manifest"],
            cfg["data"]["root"],
            output=output,
            device="cuda",
            batch_size=micro,
        )


if __name__ == "__main__":
    main()
