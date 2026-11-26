"""Locality analysis owned by Member C; common CLI lives in analyze.py."""

from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import torch
from plant_health.config import write_json
from plant_health.datasets.manifest import ManifestDataset, Taxonomy, MEAN, STD
from plant_health.evaluation.metrics import decode
from plant_health.models.model import load_checkpoint
from plant_health.training.losses import coarse_logits


def select_case_indices(rows, maximum, seed):
    """Seeded class round-robin, alternating healthy/diseased verified known cases."""
    rng = np.random.default_rng(seed)
    by_state = {0: defaultdict(list), 1: defaultdict(list)}
    for i, row in enumerate(rows):
        if (
            row.get("label_quality", "verified") == "verified"
            and row["class_id"] >= 0
            and (row["health"] in (0, 1))
        ):
            by_state[row["health"]][row["class_id"]].append(i)
    queues = {}
    for health in (0, 1):
        buckets = list(by_state[health].values())
        for bucket in buckets:
            rng.shuffle(bucket)
        rng.shuffle(buckets)
        queues[health] = deque(buckets)
    chosen = []
    while len(chosen) < maximum and any(queues.values()):
        for health in (0, 1):
            if queues[health] and len(chosen) < maximum:
                bucket = queues[health].popleft()
                chosen.append(bucket.pop())
                if bucket:
                    queues[health].append(bucket)
    return chosen


def mask_patches(images, indices, patch_size):
    mask = torch.zeros(
        (images.shape[-2] // patch_size, images.shape[-1] // patch_size),
        device=images.device,
        dtype=torch.bool,
    )
    mask.flatten()[indices] = True
    mask = mask.repeat_interleave(patch_size, 0).repeat_interleave(patch_size, 1)
    return images.masked_fill(mask[None, None], 0.0)


@torch.inference_mode()
def occlusion(
    checkpoint_path,
    manifest,
    root,
    output,
    device="cpu",
    max_images=20,
    fraction=0.1,
    random_repeats=10,
    seed=0,
):
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    taxonomy = Taxonomy(checkpoint["taxonomy"])
    dataset = ManifestDataset(manifest, root, "test", checkpoint["config"]["data"]["image_size"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator(device=device).manual_seed(seed)
    records = []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = select_case_indices(dataset.rows, max_images, seed)
    for index in selected:
        images = dataset[index]["image"].unsqueeze(0).to(device)
        original = model(images)
        attention = original["attention"][0]
        target = int(decode(original["logits"], taxonomy, checkpoint["threshold"])["prediction"][0])

        def score(logits):
            return (
                coarse_logits(logits, taxonomy.healthy, taxonomy.diseased)
                .softmax(1)[0, target]
                .item()
            )

        before = score(original["logits"])
        k = max(1, round(len(attention) * fraction))
        top = attention.topk(k).indices
        top_after = score(model(mask_patches(images, top, model.backbone.patch_size))["logits"])
        random_after = []
        for _ in range(random_repeats):
            chosen = torch.randperm(len(attention), generator=rng, device=device)[:k]
            random_after.append(
                score(model(mask_patches(images, chosen, model.backbone.patch_size))["logits"])
            )
        with torch.random.fork_rng(devices=[images.device] if images.is_cuda else []):
            torch.manual_seed(seed + index)
            shuffled = score(model(images, shuffle_attention=True)["logits"])
        truth = taxonomy.coarse(dataset.rows[index]["class_id"])
        q = float(decode(original["logits"], taxonomy, checkpoint["threshold"])["q"][0])
        outcome = "success" if target == truth else "failure"
        filename = f"{outcome}_{index:03d}.png"
        records.append(
            {
                "truth_coarse": truth,
                "outcome": outcome,
                "figure": filename,
                "q_diseased": q,
                "threshold": checkpoint["threshold"],
                "image_id": dataset.rows[index]["image_id"],
                "target_coarse_class": target,
                "probability_before": before,
                "occluded_patches": k,
                "top_attention_drop": before - top_after,
                "random_drop_mean": before - float(np.mean(random_after)),
                "random_drop_std": float(np.std(random_after)),
                "shuffle_attention_drop": before - shuffled,
            }
        )
        picture = images[0].cpu().permute(1, 2, 0).numpy()
        picture = np.clip(picture * np.asarray(STD) + np.asarray(MEAN), 0, 1)
        grid_h, grid_w = (
            images.shape[-2] // model.backbone.patch_size,
            images.shape[-1] // model.backbone.patch_size,
        )
        heatmap = attention.reshape(grid_h, grid_w).cpu().numpy()
        figure, axes = plt.subplots(1, 3, figsize=(10, 4))
        axes[0].imshow(picture)
        axes[0].set_title("Model input")
        axes[2].imshow(
            np.clip(
                mask_patches(images, top, model.backbone.patch_size)[0]
                .cpu()
                .permute(1, 2, 0)
                .numpy()
                * np.asarray(STD)
                + np.asarray(MEAN),
                0,
                1,
            )
        )
        axes[2].set_title(f"Top mask: drop {before - top_after:+.3f}")
        ax = axes[1]
        ax.set_title("Guided attention")
        for axis in axes:
            axis.axis("off")
        figure.suptitle(
            f"{Path(checkpoint_path).parent.name} | {dataset.rows[index]['image_id']} | {outcome}\ntrue {truth}, predicted {target}, q={q:.3f}, threshold={checkpoint['threshold']:.3f}",
            fontsize=9,
        )
        ax.imshow(picture)
        ax.imshow(
            heatmap,
            extent=(-0.5, picture.shape[1] - 0.5, picture.shape[0] - 0.5, -0.5),
            interpolation="nearest",
            cmap="magma",
            alpha=0.45,
        )
        ax.axis("off")
        figure.tight_layout()
        figure.savefig(output / filename, dpi=140)
        plt.close(figure)
    write_json(
        output / "occlusion.json",
        {
            "seed": seed,
            "patch_fraction": fraction,
            "random_repeats": random_repeats,
            "selection": "seeded_health_balanced_class_round_robin",
            "target": "original_gated_prediction_in_taxonomy_coarse_probability_space",
            "records": records,
        },
    )
    return records
