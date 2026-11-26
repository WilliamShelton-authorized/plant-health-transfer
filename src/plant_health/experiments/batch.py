"""Run bounded experiments on the explicitly selected CUDA devices."""

from plant_health.paths import (
    DECISIONS,
    LOGS,
    MANIFESTS,
    PLANS,
    RAW,
    RESULTS,
    RUNS,
    ROOT,
)
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import queue
import subprocess
import sys
import time
from plant_health.config import write_json
from plant_health.experiments.baselines import METHODS, MATCHED_METHODS, SPECIES_RUNS
from plant_health.experiments.objectives import select_weight
from plant_health.experiments.workflow import (
    species_plan,
    lambda_plan,
    baseline_plan,
    final_plan,
    summarize_results,
)


def main():
    os.chdir(ROOT)
    tokens = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert 1 <= len(tokens) <= 4 and all(tokens)
    (LOGS / "tasks").mkdir(parents=True, exist_ok=True)
    PLANS.mkdir(exist_ok=True)
    status = {}
    started = time.time()
    available = queue.Queue()
    for token in tokens:
        available.put(token)

    def task(name, command):
        token = available.get()
        begin = time.time()
        try:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = token
            logfile = LOGS / "tasks" / (name + ".log")
            with logfile.open("a") as stream:
                result = subprocess.run(
                    [sys.executable, *command], env=env, stdout=stream, stderr=subprocess.STDOUT
                )
            record = {
                "returncode": result.returncode,
                "status": "success" if result.returncode == 0 else "failed",
                "log": str(logfile),
                "gpu_token": token,
                "started_unix": begin,
                "seconds": time.time() - begin,
            }
        finally:
            available.put(token)
        print(name, record, flush=True)
        return (name, record)

    def phase(jobs):
        with ThreadPoolExecutor(max_workers=len(tokens)) as pool:
            for name, record in pool.map(lambda job: task(*job), jobs):
                status[name] = record
                write_json(
                    str(RUNS / "batch_status.json"),
                    {
                        "started_unix": started,
                        "elapsed_seconds": time.time() - started,
                        "gpu_tokens": tokens,
                        "tasks": status,
                    },
                )

    subprocess.run([sys.executable, "-m", "plant_health.datasets.audit"], check=True)
    if (RAW / "plantdoc/test").is_dir():
        result = subprocess.run([sys.executable, "-m", "plant_health.datasets.prepare_external"])
        status["external_data_audit"] = {
            "status": "success" if result.returncode == 0 else "failed",
            "returncode": result.returncode,
        }
    profiles = []
    for token in tokens:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": token}
        subprocess.run(
            [sys.executable, "-m", "plant_health.experiments.smoke_gpu"], env=env, check=True
        )
        profiles.append(json.loads((PLANS / "hardware_profile.json").read_text()))
    common_backbones = set.intersection(*(set(p) for p in profiles))
    write_json(
        str(PLANS / "hardware_profile.json"),
        {name: min((p[name] for p in profiles)) for name in sorted(common_backbones)},
    )
    species_jobs = [
        (name, ["-m", "plant_health.experiments.worker", str(species_plan(name))])
        for name in SPECIES_RUNS
    ]
    phase(species_jobs)
    base_ready = {}
    for name, _ in species_jobs:
        summary = RUNS / f"{name}_seed0/summary.json"
        base_ready[name] = (
            summary.exists()
            and json.loads(summary.read_text())["epochs_completed"] == 10
            and (RUNS / f"{name}_seed0/species_base.pt").is_file()
        )
    if not (PLANS / "baselines/plan.json").exists():
        baseline_plan()
    chosen = False
    if base_ready["species_dino"]:
        plan = lambda_plan()
        phase(
            [
                (
                    f"lambda_{job['weight']}",
                    ["-m", "plant_health.experiments.worker", job["config"], "--candidate"],
                )
                for job in plan["jobs"]
            ]
        )
        if all((status[f"lambda_{job['weight']}"]["status"] == "success" for job in plan["jobs"])):
            select_weight([job["run"] for job in plan["jobs"]], str(DECISIONS / "lambda.json"))
            if not (PLANS / "final/plan.json").exists():
                final_plan()
            decision = json.loads(Path(str(DECISIONS / "lambda.json")).read_text())
            winner = next(
                (c for c in decision["candidates"] if c["weight"] == decision["disease_weight"])
            )
            reused = RUNS / "full_seed0"
            if not reused.exists():
                reused.symlink_to(
                    Path(os.path.relpath(winner["run"], reused.parent)), target_is_directory=True
                )
            chosen = True
    jobs = []
    for method in METHODS:
        needs_lambda = method in MATCHED_METHODS
        base = (
            "species_resnet50"
            if method == "resnet50"
            else (
                "species_convnext_tiny"
                if method == "convnext_tiny"
                else None if method in ("direct_lora_global", "no_species") else "species_dino"
            )
        )
        for seed in (0, 1, 2):
            name = f"{method}_seed{seed}"
            if needs_lambda and (not chosen) or (base and (not base_ready[base])):
                status[name] = {
                    "status": "blocked_dependency",
                    "species_base": base,
                    "lambda_required": needs_lambda,
                }
                continue
            directory = str(PLANS / "final") if needs_lambda else str(PLANS / "baselines")
            jobs.append(
                (name, ["-m", "plant_health.experiments.worker", f"{directory}/{name}.yaml"])
            )
    phase(jobs)
    analyses = []
    for seed in (0, 1, 2):
        if status.get(f"full_seed{seed}", {}).get("status") != "success":
            continue
        checkpoint = str(RUNS / f"full_seed{seed}/best.pt")
        analyses.append(
            (
                f"occlusion_seed{seed}",
                [
                    "-m",
                    "plant_health.evaluation.analyze",
                    "occlusion",
                    "--checkpoint",
                    checkpoint,
                    "--manifest",
                    str(MANIFESTS / "plantwild.csv"),
                    "--root",
                    str(RAW),
                    "--out",
                    str(RESULTS / f"occlusion/seed{seed}"),
                    "--device",
                    "cuda",
                ],
            )
        )
        if (MANIFESTS / "plantdoc.csv").exists():
            analyses.append(
                (
                    f"plantdoc_seed{seed}",
                    [
                        "-m",
                        "plant_health.evaluation.evaluate",
                        "--checkpoint",
                        checkpoint,
                        "--manifest",
                        str(MANIFESTS / "plantdoc.csv"),
                        "--root",
                        str(RAW),
                        "--out",
                        str(RUNS / f"external/full_seed{seed}/plantdoc"),
                        "--device",
                        "cuda",
                    ],
                )
            )
    phase(analyses)
    if list((RUNS / "eval").glob("*/plantwild/metrics.json")):
        summarize_results()
    write_json(
        str(RUNS / "batch_status.json"),
        {
            "started_unix": started,
            "elapsed_seconds": time.time() - started,
            "gpu_tokens": tokens,
            "tasks": status,
            "campus_images": "missing_not_provided",
            "external_manifest_available": (MANIFESTS / "plantdoc.csv").exists(),
        },
    )
    subprocess.run([sys.executable, "-m", "plant_health.evaluation.report"], check=True)


if __name__ == "__main__":
    main()
