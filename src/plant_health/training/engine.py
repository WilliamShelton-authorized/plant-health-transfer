"""Shared train/evaluation loops and prediction artifacts."""

from itertools import islice
from pathlib import Path
import csv
import numpy as np
import time
import torch
from plant_health.evaluation.metrics import decode, disease_metrics, species_metrics


@torch.inference_mode()
def collect_logits(model, loader, device):
    model.eval()
    outputs, indices = ([], [])
    for batch in loader:
        outputs.append(model(batch["image"].to(device))["logits"].float().cpu())
        indices.extend(batch["index"].tolist())
    order = np.argsort(indices)
    return torch.cat(outputs)[order]


def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    amp=False,
    scaler=None,
    scheduler=None,
    grad_accum_steps=1,
    grad_clip=1.0,
):
    model.train()
    start = time.perf_counter()
    running, health_loss, disease_loss, positives, count = (0.0, 0.0, 0.0, 0.0, 0)
    iterator = iter(loader)
    optimizer_steps = 0
    while batches := list(islice(iterator, grad_accum_steps)):
        group_n = sum((len(batch["image"]) for batch in batches))
        group_positive = (
            sum((int((batch["health"] == 1).sum()) for batch in batches))
            if model.stage == "disease"
            else 0
        )
        optimizer.zero_grad(set_to_none=True)
        for batch in batches:
            images = batch["image"].to(device)
            targets = batch["species_id" if model.stage == "species" else "class_id"].to(device)
            n = len(images)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)["logits"]
                if model.stage == "species":
                    loss = criterion(logits, targets) * (n / group_n)
                    parts, micro_positive = ({}, 0)
                else:
                    loss, parts = criterion(
                        logits.float(), targets, normalizers=(group_n, group_positive)
                    )
                    micro_positive = int((batch["health"] == 1).sum())
            scaler.scale(loss).backward()
            running += loss.detach().item() * group_n
            health_loss += parts.get("health_loss", 0.0) * n
            disease_loss += parts.get("disease_loss", 0.0) * micro_positive
            positives += micro_positive
            count += n
        scaler.unscale_(optimizer)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip
            )
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            optimizer_steps += 1
            if scheduler is not None:
                scheduler.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "loss": running / count,
        "health_loss": health_loss / count,
        "disease_loss": disease_loss / positives if positives else 0.0,
        "positive_fraction": positives / count,
        "optimizer_steps": optimizer_steps,
        "epoch_seconds": time.perf_counter() - start,
    }


def evaluate_logits(logits, rows, stage, taxonomy=None, threshold=0.5):
    if stage == "species":
        labels = [
            r["species_id"] if r.get("label_quality", "verified") == "verified" else -1
            for r in rows
        ]
        return (
            species_metrics(labels, logits.argmax(1).numpy(), logits.shape[1], logits.numpy()),
            None,
        )
    decoded = decode(logits, taxonomy, threshold)
    return (disease_metrics(rows, decoded, taxonomy), decoded)


def save_predictions(path, rows, logits, stage, decoded=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "image_id",
        "path",
        "dataset",
        "species_id",
        "class_id",
        "health",
        "host",
        "group_id",
        "label_quality",
        "lighting",
        "distance",
        "background",
        "prediction",
        "q_diseased",
        "predicted_disease_id",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        predictions = logits.argmax(1).numpy() if stage == "species" else decoded["prediction"]
        for i, row in enumerate(rows):
            result = {k: row.get(k, "") for k in fields}
            result["prediction"] = int(predictions[i])
            if decoded is not None:
                result["q_diseased"] = float(decoded["q"][i])
                result["predicted_disease_id"] = int(decoded["disease_id"][i])
            writer.writerow(result)
