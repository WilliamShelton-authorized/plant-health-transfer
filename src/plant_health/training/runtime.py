"""Small training utilities adapted from the supplied Member-1 implementation."""

from pathlib import Path
import csv
import logging
import numpy as np
import random
import sys
import torch


def run_logger(run):
    logger = logging.getLogger("plant_health." + str(Path(run).resolve()))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(message)s")
        for handler in (
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(Path(run) / "train.log", encoding="utf-8"),
        ):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger


def close_run_logger(run):
    logger = logging.getLogger("plant_health." + str(Path(run).resolve()))
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)


def append_csv(path, record):
    fields = [
        "epoch",
        "train_loss",
        "train_health_loss",
        "train_disease_loss",
        "positive_fraction",
        "val_macro_f1",
        "val_top1",
        "val_top5",
        "lr_backbone",
        "lr_head",
        "epoch_seconds",
    ]
    training, validation = (record["train"], record["val"])
    row = {
        "epoch": record["epoch"],
        "train_loss": training["loss"],
        "train_health_loss": training["health_loss"],
        "train_disease_loss": training["disease_loss"],
        "positive_fraction": training["positive_fraction"],
        "val_macro_f1": validation.get("flat_macro_f1", validation.get("macro_f1")),
        "val_top1": validation.get("accuracy"),
        "val_top5": validation.get("top5"),
        "lr_backbone": next(
            (g["lr"] for g in record["learning_rate_groups"] if g["name"] == "backbone"), None
        ),
        "lr_head": next(
            (g["lr"] for g in record["learning_rate_groups"] if g["name"] == "head"), None
        ),
        "epoch_seconds": training["epoch_seconds"],
    }
    path = Path(path)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def capture_rng(train_generator, val_generator, device):
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "train_generator": train_generator.get_state(),
        "val_generator": val_generator.get_state(),
    }


def restore_rng(state, train_generator, val_generator, device):
    random.setstate(state["python"])
    kind, values, position, gaussian, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(values, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])
    train_generator.set_state(state["train_generator"])
    val_generator.set_state(state["val_generator"])


def parameter_groups(model, train_cfg):
    buckets = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        backbone = name.startswith("backbone.")
        lr = train_cfg["lr_backbone"] if backbone else train_cfg["lr_head"]
        decay = (
            train_cfg["lora_weight_decay"]
            if "lora_" in name
            else 0.0 if parameter.ndim <= 1 else train_cfg["weight_decay"]
        )
        key = (lr, decay, "backbone" if backbone else "head")
        buckets.setdefault(key, []).append(parameter)
    return [
        {"params": params, "lr": key[0], "weight_decay": key[1], "name": key[2]}
        for key, params in buckets.items()
    ]
