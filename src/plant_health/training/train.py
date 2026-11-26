"""One trainer for both stages: resumable state, accumulation and shared artifacts."""

from copy import deepcopy
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
import argparse
import json
import math
import os
import time
import torch
from plant_health.config import read_config, seed_everything, seed_worker, write_json, environment
from plant_health.datasets.manifest import ManifestDataset, Taxonomy
from plant_health.datasets.protocol import label_space
from plant_health.datasets.release import read_release
from plant_health.datasets.sampling import make_sampler
from plant_health.evaluation.metrics import decode, choose_threshold
from plant_health.models.artifacts import atomic_save, preprocessing
from plant_health.models.model import PlantHealthModel, parameter_counts, load_checkpoint
from plant_health.paths import ROOT, relative
from plant_health.training.engine import collect_logits, train_epoch, evaluate_logits
from plant_health.training.losses import DiseaseLoss
from plant_health.training.runtime import (
    run_logger,
    close_run_logger,
    append_csv,
    capture_rng,
    restore_rng,
    parameter_groups,
)


def make_scheduler(optimizer, epochs, steps_per_epoch, warmup_epochs):
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(warmup_epochs * steps_per_epoch, max(0, total_steps - 1))

    def scale(step):
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * min(max(progress, 0), 1)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _train(config, resume=None, stop_after_epoch=None):
    cfg = deepcopy(config)
    cfg["run_root"] = str(relative(cfg["run_root"]))
    for key in ("root", "manifest", "taxonomy", "species_classes", "release"):
        cfg["data"][key] = str(relative(cfg["data"][key]))
    if cfg["init_species"] is not None:
        cfg["init_species"] = str(relative(cfg["init_species"]))
    saved = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    seed_everything(cfg["seed"])
    device = torch.device(cfg["train"]["device"])
    data_cfg = cfg["data"]
    run = Path(cfg["run_root"]) / f"{cfg['experiment']}_seed{cfg['seed']}"
    run.mkdir(parents=True, exist_ok=True)
    logger = run_logger(run)
    species_classes = json.loads(Path(data_cfg["species_classes"]).read_text(encoding="utf-8"))[
        "classes"
    ]
    cfg["model"]["num_species"] = len(species_classes)
    taxonomy = Taxonomy.load(data_cfg["taxonomy"]) if cfg["stage"] == "disease" else None
    purpose = cfg["protocol"]["purpose"]
    release = read_release(data_cfg["release"])
    review = data_cfg["review_decision"] if purpose == "production" else None
    trainset = ManifestDataset(
        data_cfg["manifest"], data_cfg["root"], "train", data_cfg["image_size"], train=True
    )
    valset = ManifestDataset(data_cfg["manifest"], data_cfg["root"], "val", data_cfg["image_size"])
    key = "species_id" if cfg["stage"] == "species" else "class_id"
    generator = torch.Generator().manual_seed(cfg["seed"])
    val_generator = torch.Generator().manual_seed(cfg["seed"])
    sampling = cfg["train"]["sampling"]
    sampler = make_sampler(trainset.rows, generator) if sampling == "host_balanced" else None
    options = dict(
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["workers"],
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )
    trainloader = DataLoader(
        trainset, sampler=sampler, shuffle=sampler is None, generator=generator, **options
    )
    valloader = DataLoader(valset, shuffle=False, generator=val_generator, **options)
    if saved:
        cfg["model"]["backbone"] = saved["config"]["model"]["backbone"]
    model = PlantHealthModel(
        cfg,
        len(taxonomy.classes) if taxonomy else 0,
        initialize=not bool(resume),
        species_classes=species_classes,
    ).to(device)
    cfg["model"]["backbone"] = model.backbone.config
    species_classes = model.species_classes
    optimizer = torch.optim.AdamW(parameter_groups(model, cfg["train"]))
    epochs = int(cfg["train"]["epochs"])
    accumulation = int(cfg["train"]["grad_accum_steps"])
    steps = math.ceil(len(trainloader) / accumulation)
    scheduler = make_scheduler(optimizer, epochs, steps, cfg["train"]["warmup_epochs"])
    criterion = (
        nn.CrossEntropyLoss()
        if cfg["stage"] == "species"
        else DiseaseLoss(taxonomy, cfg["loss"]["kind"], cfg["loss"]["disease_weight"])
    ).to(device)
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    protocol = cfg["protocol"]
    provenance = {
        "schema_version": 2,
        "protocol": protocol,
        "environment": environment(device),
        "parameters": parameter_counts(model),
        "preprocess": preprocessing(data_cfg["image_size"]),
        "manifest": str(relative(data_cfg["manifest"])),
        "species_mapping": json.dumps(species_classes, sort_keys=True),
        "taxonomy": json.dumps(taxonomy.classes, sort_keys=True) if taxonomy else None,
        "data_release_id": release["release_id"] if release else None,
        "n_train": len(trainset),
        "n_val": len(valset),
        "review_decision": review,
        "label_space": label_space(taxonomy) if taxonomy else None,
    }
    if cfg["init_species"]:
        provenance["species_base"] = (
            saved["provenance"]["species_base"] if saved else str(relative(cfg["init_species"]))
        )
    statistical_model = deepcopy(cfg["model"])
    statistical_model["backbone"].pop("weights", None)
    provenance["condition_id"] = json.dumps(
        {
            "protocol": protocol,
            "stage": cfg["stage"],
            "model": statistical_model,
            "loss": cfg["loss"] if taxonomy else None,
            "train": {
                k: v
                for k, v in cfg["train"].items()
                if k not in ("device", "workers", "cpu_threads")
            },
            "data_release_id": provenance["data_release_id"],
            "manifest": provenance["manifest"],
            "species_base": cfg["init_species"],
            "source_version": provenance["environment"]["source_version"],
            "image_size": data_cfg["image_size"],
        },
        sort_keys=True,
    )
    start_epoch, best_score, best_epoch, best_metrics, previous_seconds = (0, -1.0, 0, {}, 0.0)
    if saved:
        model.load_state_dict(saved["state"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch, best_score = (saved["epoch"], saved["best_score"])
        best_epoch, best_metrics = (saved["best_epoch"], saved["best_metrics"])
        previous_seconds = saved["elapsed_seconds"]
        restore_rng(saved["rng"], generator, val_generator, device)
        write_json(
            run / f"resume_epoch{start_epoch}.json",
            {
                "from": str(relative(resume)),
                "epoch": start_epoch,
                "environment": environment(device),
            },
        )
        logger.info(
            "Resuming epoch %d; best epoch=%d, score=%.5f", start_epoch, best_epoch, best_score
        )
    else:
        write_json(run / "config.json", cfg)
        write_json(run / "provenance.json", provenance)
        write_json(run / "environment.json", provenance["environment"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        starting_lrs = [g["lr"] for g in optimizer.param_groups]
        training = train_epoch(
            model,
            trainloader,
            optimizer,
            criterion,
            device,
            amp,
            scaler,
            scheduler,
            accumulation,
            cfg["train"]["grad_clip"],
        )
        logits = collect_logits(model, valloader, device)
        validation, _ = evaluate_logits(logits, valset.rows, cfg["stage"], taxonomy)
        score = validation["macro_f1" if cfg["stage"] == "species" else "flat_macro_f1"]
        record = {
            "epoch": epoch + 1,
            "train": training,
            "val": validation,
            "learning_rates_start": starting_lrs,
            "learning_rate_groups": [
                {"name": g["name"], "lr": g["lr"], "weight_decay": g["weight_decay"]}
                for g in optimizer.param_groups
            ],
            "learning_rates": [g["lr"] for g in optimizer.param_groups],
        }
        with (run / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        append_csv(run / "history.csv", record)
        logger.info(
            "epoch=%d/%d loss=%.4f val_macro_f1=%.4f", epoch + 1, epochs, training["loss"], score
        )
        selected = {
            "schema_version": 2,
            "kind": "selected_model",
            "config": cfg,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "taxonomy": taxonomy.classes if taxonomy else [],
            "species_classes": species_classes,
            "epoch": epoch + 1,
            "provenance": provenance,
            "selection_metric": (
                "species_macro_f1" if cfg["stage"] == "species" else "flat_macro_f1"
            ),
            "selection_score": score,
        }
        if score > best_score:
            best_score, best_epoch, best_metrics = (score, epoch + 1, validation)
            atomic_save(selected, run / "best.pt")
        resumable = {
            **selected,
            "kind": "training_resume",
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "rng": capture_rng(generator, val_generator, device),
            "elapsed_seconds": previous_seconds + time.perf_counter() - started,
        }
        atomic_save(resumable, run / "last.pt")
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch and (epoch + 1 < epochs):
            logger.info("Stopped at an epoch boundary; resume from %s", run / "last.pt")
            return run
    model, checkpoint = load_checkpoint(run / "best.pt", device)
    if cfg["stage"] == "species":
        model.export_species(
            run / "species_base.pt",
            {
                "selected_checkpoint": str(relative(run / "best.pt")),
                "epoch": checkpoint["epoch"],
                "metrics": best_metrics,
                "source_version": provenance["environment"]["source_version"],
                "data_release_id": provenance["data_release_id"],
            },
        )
    else:
        logits = collect_logits(model, valloader, device)
        probabilities = decode(logits, taxonomy)["q"]
        threshold = choose_threshold([r["health"] for r in valset.rows], probabilities)
        validation, _ = evaluate_logits(logits, valset.rows, cfg["stage"], taxonomy, threshold)
        checkpoint["threshold"] = threshold
        atomic_save(checkpoint, run / "best.pt")
        write_json(
            run / "calibration.json",
            {
                "threshold": threshold,
                "rule": "validation_binary_macro_f1",
                "split": "val",
                "validation_manifest": provenance["manifest"],
                "metrics": validation,
            },
        )
    write_json(
        run / "summary.json",
        {
            "schema_version": 2,
            "best_epoch": best_epoch,
            "best_score": best_score,
            "best_metrics": best_metrics,
            "epochs_completed": epochs,
            "protocol": protocol,
        },
    )
    write_json(
        run / "training_cost.json",
        {
            "seconds_including_validation_and_export": previous_seconds
            + time.perf_counter()
            - started,
            "peak_cuda_bytes_current_process": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            ),
            "parameters": parameter_counts(model),
            "effective_batch_size": cfg["train"]["batch_size"] * accumulation,
            "optimizer_steps_per_epoch": steps,
        },
    )
    return run


def train(config, resume=None, stop_after_epoch=None):
    run = Path(config["run_root"]) / f"{config['experiment']}_seed{config['seed']}"
    try:
        return _train(config, resume, stop_after_epoch)
    finally:
        close_run_logger(run)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--experiment")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--resume", help="Restore an epoch-boundary last.pt with its original config"
    )
    parser.add_argument(
        "--stop-after-epoch", type=int, help="Save last.pt and stop at an epoch boundary"
    )
    args = parser.parse_args()
    if args.config:
        cfg = read_config(args.config, args.experiment, args.set)
    elif args.resume:
        cfg = torch.load(args.resume, map_location="cpu", weights_only=True)["config"]
        if args.experiment or args.seed is not None:
            parser.error("--experiment/--seed require --config for a new run.")
        for assignment in args.set:
            key, value = assignment.split("=", 1)
            if key not in ("train.device", "train.workers"):
                parser.error("Resume overrides may only change train.device or train.workers.")
            import yaml

            cfg["train"][key.split(".")[1]] = yaml.safe_load(value)
    else:
        parser.error("Supply --config for a new run or --resume last.pt.")
    if args.seed is not None:
        cfg["seed"] = args.seed
    print(train(cfg, args.resume, args.stop_after_epoch))


if __name__ == "__main__":
    main()
