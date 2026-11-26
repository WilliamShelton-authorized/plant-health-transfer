"""Role-D audit of supplied A/B/C evidence; never approves missing image review."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import json
import os
import torch
from plant_health.config import write_json
from plant_health.datasets.manifest import Taxonomy, read_manifest, manifest_stats
from plant_health.datasets.protocol import label_space
from plant_health.datasets.sampling import host_status_weights
from plant_health.evaluation.metrics import decode, disease_metrics
from plant_health.paths import RAW, WEIGHTS_DIR, ROOT, relative


def csv_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(a_root, b_root, c_root, output):
    a, b, c, out = map(Path, (a_root, b_root, c_root, output))
    out.mkdir(parents=True, exist_ok=True)
    taxonomy = Taxonomy.load(a / "review/plantwild_taxonomy.json")
    declared = [
        line.split(" ", 1)
        for line in (a / str(RAW / "plantwild/classes.txt")).read_text().splitlines()
        if line.strip()
    ]
    assert [(int(i), name) for i, name in declared] == [
        (x["id"], x["name"]) for x in taxonomy.classes
    ]
    prompts = json.loads((a / str(RAW / "plantwild/plantwild_prompts.json")).read_text())
    assert {x["name"] for x in taxonomy.classes}.issubset(prompts)
    extra_prompts = sorted(set(prompts) - {x["name"] for x in taxonomy.classes})
    disease_words = (
        "rot",
        "virus",
        "rust",
        "scab",
        "disease",
        "mildew",
        "blight",
        "spot",
        "anthracnose",
        "canker",
        "smut",
        "wilt",
        "curl",
        "scorch",
        "blast",
        "mold",
    )
    mapping_review = []
    for item in taxonomy.classes:
        healthy_name = item["name"] == item["host"] + " leaf"
        diseased_name = any((word in item["name"] for word in disease_words))
        supported = healthy_name if item["health"] == 0 else diseased_name
        assert supported, f"Class needs additional semantic review: {item['name']}"
        mapping_review.append(
            {
                **item,
                "D_class_semantic_review": "consistent_with_archive",
                "basis": "host leaf category" if healthy_name else "explicit disease name",
                "n_author_prompts": len(prompts[item["name"]]),
                "image_level_review": "not_performed_images_not_supplied",
            }
        )
    csv_write(out / "taxonomy_D_review.csv", mapping_review)
    rows = read_manifest(a / "review/plantwild.csv")
    assert len({r["image_id"] for r in rows}) == len(rows)
    lookup = {r["image_id"]: r for r in rows}
    modes = {1: "train", 2: "val", 0: "test"}
    for line in (a / str(RAW / "plantwild/trainval.txt")).read_text().splitlines():
        if not line.strip():
            continue
        path, label, mode = line.rsplit("=", 2)
        image_id = f"plantwild/{int(label)}/{Path(path.replace(chr(92), '/')).name}"
        assert lookup[image_id]["class_id"] == int(label)
        assert lookup[image_id]["split"] == modes[int(mode)]
    issues = json.loads((a / "review/core.audit.json").read_text())["issues"]
    duplicate_ids = {r["image_id"] for group in issues for r in group["records"]}
    duplicate_rows = {r["image_id"]: r for r in rows if r["image_id"] in duplicate_ids}
    species = json.loads((a / "review/species.json").read_text())["classes"]
    official = json.loads((a / "source_metadata/class_idx_to_species_id.json").read_text())
    official = (
        [str(official[str(i)]) for i in range(len(official))]
        if isinstance(official, dict)
        else list(map(str, official))
    )
    assert [str(x["species_id"]) for x in species] == official
    pn_counts, pn_classes, pn_support = (Counter(), defaultdict(set), Counter())
    with (a / "review/plantnet.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            label = int(row["species_id"])
            pn_counts[row["split"]] += 1
            pn_classes[row["split"]].add(label)
            pn_support[row["split"], label] += 1
            if row["image_id"] in duplicate_ids:
                row.update(
                    species_id=label, class_id=int(row["class_id"]), health=int(row["health"])
                )
                duplicate_rows[row["image_id"]] = row
    actions, conflicts = ([], Counter())
    priority = {"test": 0, "val": 1, "train": 2}
    for group_number, group in enumerate(issues, 1):
        members = [duplicate_rows[x["image_id"]] for x in group["records"]]
        dataset = members[0]["dataset"]
        assert all((x["dataset"] == dataset for x in members))
        label_key = "species_id" if dataset == "plantnet" else "class_id"
        conflict = len({x[label_key] for x in members}) > 1
        conflicts[dataset + "/groups"] += 1
        conflicts[dataset + "/label_conflict"] += int(conflict)
        if dataset == "plantwild":
            conflicts[dataset + "/health_conflict"] += int(len({x["health"] for x in members}) > 1)
            conflicts[dataset + "/host_conflict"] += int(len({x["host"] for x in members}) > 1)
        keep = (
            None
            if conflict
            else min(members, key=lambda x: (priority[x["split"]], x["image_id"]))["image_id"]
        )
        for row in members:
            action = (
                "proposed_quarantine_label_conflict"
                if conflict
                else (
                    "proposed_keep"
                    if row["image_id"] == keep
                    else "proposed_remove_cross_split_duplicate"
                )
            )
            actions.append(
                {
                    "dataset": dataset,
                    "duplicate_group": "group_" + str(group_number),
                    "image_id": row["image_id"],
                    "split": row["split"],
                    "species_id": row["species_id"],
                    "class_id": row["class_id"],
                    "health": row["health"],
                    "action": action,
                    "approval": "proposal_only_A_confirmation_pending",
                }
            )
    csv_write(out / "duplicate_policy_proposed.csv", actions)
    removed = {x["image_id"] for x in actions if x["action"] != "proposed_keep"}
    preview = [r for r in rows if r["image_id"] not in removed]
    pn_after = pn_counts.copy()
    pn_after_support = pn_support.copy()
    for x in actions:
        if x["dataset"] == "plantnet" and x["action"] != "proposed_keep":
            pn_after[x["split"]] -= 1
            pn_after_support[x["split"], x["species_id"]] -= 1
    split_stats = []
    for split in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == split]
        kept = [r for r in preview if r["split"] == split]
        assert len({r["class_id"] for r in subset}) == 89
        split_stats.append(
            {
                "split": split,
                "original_images": len(subset),
                "healthy": sum((r["health"] == 0 for r in subset)),
                "diseased": sum((r["health"] == 1 for r in subset)),
                "raw_classes": 89,
                "proposed_images": len(kept),
                "proposed_supported_classes": len({r["class_id"] for r in kept}),
            }
        )
    csv_write(out / "plantwild_split_counts.csv", split_stats)
    train_rows = [r for r in rows if r["split"] == "train"]
    weights = host_status_weights(train_rows)
    probabilities = weights / weights.sum()
    actual = torch.multinomial(
        weights, len(train_rows), replacement=True, generator=torch.Generator().manual_seed(0)
    ).tolist()
    masses, observed = (defaultdict(float), Counter())
    for row, probability in zip(train_rows, probabilities.tolist()):
        masses[row["host"], row["health"]] += probability
    for i in actual:
        row = train_rows[i]
        observed[row["host"], row["health"]] += 1
    sampler = [
        {
            "host": host,
            "health": health,
            "expected_probability": p,
            "epoch_seed0_count": observed[host, health],
            "epoch_size": len(train_rows),
        }
        for (host, health), p in sorted(masses.items())
    ]
    csv_write(out / "sampler_host_status.csv", sampler)
    image_count = sum(
        (
            p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            for p in (a / str(RAW)).rglob("*")
            if p.is_file()
        )
    )
    summary = {
        "source": "supplied_A_archive_metadata",
        "label_space": label_space(taxonomy),
        "prompt_class_count": len(prompts),
        "extra_prompt_only_classes": extra_prompts,
        "D_mapping_review": "class_semantics_confirmed_30_59",
        "G1_status": "not_approved_duplicate_and_near_duplicate_review_pending",
        "images_supplied": image_count,
        "plantwild": manifest_stats(rows),
        "plantnet": {
            "n": sum(pn_counts.values()),
            "split_counts": dict(pn_counts),
            "classes_by_split": {k: len(v) for k, v in pn_classes.items()},
        },
        "duplicate_groups": dict(conflicts),
        "duplicate_records": len(actions),
        "proposed_excluded_records": len(removed),
        "proposed_plantwild": manifest_stats(preview),
        "proposed_plantnet_counts": dict(pn_after),
        "proposed_plantnet_classes": {
            split: sum((n > 0 for (s, _), n in pn_after_support.items() if s == split))
            for split in ("train", "val", "test")
        },
        "n_hosts": len({r["host"] for r in train_rows}),
        "raw_train_diseased_fraction": sum((r["health"] for r in train_rows)) / len(train_rows),
        "sampler_expected_diseased_fraction": sum((p for (h, state), p in masses.items() if state)),
        "assets": {
            name: str(relative(a / name))
            for name in [
                "review/plantwild.csv",
                "review/species.json",
                "review/plantwild_taxonomy.json",
                "review/core.audit.json",
                str(WEIGHTS_DIR / "dinov2_vits14.pth"),
            ]
        },
    }
    write_json(out / "A_D_audit.json", summary)
    c_results = []
    for name in ("full", "global_only", "mean_local"):
        directory = c / "fixture/runs/eval" / (name + "_seed0") / "plantwild"
        checkpoint_path = c / "fixture/runs" / (name + "_seed0") / "best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        logits = torch.load(directory / "logits.pt", weights_only=True)
        prediction_rows = read_manifest(directory / "predictions.csv")
        if "image_ids" in logits:
            assert logits["image_ids"] == [r["image_id"] for r in prediction_rows]
        tax = Taxonomy(checkpoint["taxonomy"])
        metrics = disease_metrics(
            prediction_rows, decode(logits["logits"], tax, checkpoint["threshold"]), tax
        )
        reported = json.loads((directory / "metrics.json").read_text())
        assert str(relative(checkpoint_path)) == reported["checkpoint"]
        for key in (
            "macro_f1",
            "flat_macro_f1",
            "health_macro_f1",
            "tpr",
            "fpr",
            "disease_accuracy_all_positive",
        ):
            assert abs(metrics[key] - reported[key]) < 1e-07, (name, key)
        c_results.append(
            {
                "owner": "C",
                "experiment": name,
                "purpose": "fixture",
                "raw_classes": len(tax.classes),
                "n": len(prediction_rows),
                "checkpoint_recorded": True,
                "metrics_recomputed": True,
                "base": reported["species_base"],
                "evaluation_manifest": reported["evaluation_manifest"],
                **{
                    k: metrics[k]
                    for k in ("macro_f1", "flat_macro_f1", "health_macro_f1", "tpr", "fpr")
                },
            }
        )
    b_full = next(
        (
            p
            for p in (b / "evidence/fixture").rglob("metrics.json")
            if json.loads(p.read_text()).get("experiment") == "full"
            and json.loads(p.read_text()).get("stage") == "disease"
        )
    )
    b_metrics = json.loads(b_full.read_text())
    compatible = {
        "B_C_same_evaluation_manifest": b_metrics["evaluation_manifest"]
        == c_results[0]["evaluation_manifest"],
        "B_C_same_species_base": b_metrics["species_base"] == c_results[0]["base"],
        "formal_comparison_allowed": False,
        "reason": "fixture results and different parent species bases",
    }
    write_json(out / "C_independent_metric_check.json", c_results)
    csv_write(out / "C_fixture_recomputed.csv", c_results)
    write_json(out / "B_C_comparability.json", compatible)
    return summary


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--c", required=True)
    parser.add_argument("--out", required=True)
    a = parser.parse_args()
    print(json.dumps(audit(a.a, a.b, a.c, a.out), indent=2))


if __name__ == "__main__":
    main()
