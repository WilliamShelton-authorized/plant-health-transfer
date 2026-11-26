"""Convert official dataset layouts into one portable CSV manifest."""

from pathlib import Path, PurePosixPath
import argparse
import csv
import json
import os
from plant_health.config import write_json
from plant_health.datasets.manifest import Taxonomy, write_manifest, audit_manifests, manifest_stats
from plant_health.datasets.release import freeze_release
from plant_health.paths import MANIFESTS, METADATA, RAW, ROOT

SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def portable(path, image_root):
    return path.resolve().relative_to(Path(image_root).resolve()).as_posix()


def plantnet(root, class_map, names, image_root, metadata=None):
    mapping = json.loads(Path(class_map).read_text(encoding="utf-8"))
    species_ids = (
        [str(mapping[str(i)]) for i in range(len(mapping))]
        if isinstance(mapping, dict)
        else [str(x) for x in mapping]
    )
    scientific_names = json.loads(Path(names).read_text(encoding="utf-8")) if names else {}
    classes = [
        {"id": i, "species_id": value, "name": scientific_names.get(value, value)}
        for i, value in enumerate(species_ids)
    ]
    lookup = {s: i for i, s in enumerate(species_ids)}
    rows = []
    root = Path(root)
    records = []
    if metadata is None:
        for split in ("train", "val", "test"):
            records.extend(
                (
                    (p, p.parent.name, split)
                    for p in sorted((root / split).glob("*/*"))
                    if p.is_file() and p.suffix.lower() in SUFFIXES
                )
            )
    else:
        metadata = Path(metadata)
        entries = json.loads(metadata.read_text(encoding="utf-8"))
        index = {}
        for image in root.rglob("*"):
            if image.is_file() and image.suffix.lower() in SUFFIXES:
                index.setdefault(image.stem, []).append(image)
        for image_id, record in entries.items():
            candidates = index[str(image_id)]
            records.append((candidates[0], str(record["species_id"]), record["split"]))
    for image, species_id, split in records:
        rows.append(
            {
                "image_id": f"plantnet/{split}/{species_id}/{image.stem}",
                "path": portable(image, image_root),
                "dataset": "plantnet",
                "split": split,
                "species_id": lookup[species_id],
                "class_id": -1,
                "health": -1,
                "host": "",
                "group_id": "",
                "label_quality": "verified",
            }
        )
    return (rows, classes)


def inventory(image_dir, output):
    """Class IDs follow the authors' sorted folder order; status is reviewed explicitly."""
    folders = sorted((p.name for p in Path(image_dir).iterdir() if p.is_dir()))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(output).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "name", "host", "health"])
        writer.writeheader()
        for i, folder in enumerate(folders):
            writer.writerow({"id": i, "name": folder, "host": "", "health": ""})


def taxonomy_from_csv(path, output):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    classes = [
        {
            "id": int(c["id"]),
            "name": c["name"],
            "host": c["host"].strip(),
            "health": int(c["health"]),
        }
        for c in entries
    ]
    taxonomy = Taxonomy(classes)
    write_json(output, {"dataset": "PlantWild-v1", "classes": classes})
    return taxonomy


def plantwild(root, taxonomy, image_root):
    root = Path(root)
    split_names = {1: "train", 2: "val", 0: "test"}
    rows = []
    for line in (root / "trainval.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, label, mode = line.rsplit("=", 2)
        label, mode = (int(label), int(mode))
        filename = PurePosixPath(name.replace("\\", "/")).name
        item = taxonomy.classes[label]
        image = root / "images" / item["name"] / filename
        rows.append(
            {
                "image_id": f"plantwild/{label}/{filename}",
                "path": portable(image, image_root),
                "dataset": "plantwild",
                "split": split_names[mode],
                "species_id": -1,
                "class_id": label,
                "health": item["health"],
                "host": item["host"],
                "group_id": "",
                "label_quality": "verified",
            }
        )
    return rows


def external(root, mapping_file, taxonomy, image_root, dataset):
    """Import a fixed external image/crop set with reviewed semantic label mapping."""
    with Path(mapping_file).open(encoding="utf-8-sig", newline="") as stream:
        mapping = {r["source_class"]: r for r in csv.DictReader(stream)}
    rows = []
    for image in sorted(Path(root).glob("*/*")):
        if image.suffix.lower() not in SUFFIXES:
            continue
        spec = mapping[image.parent.name]
        matched = taxonomy.by_name.get(spec["target_class"])
        health = int(spec["health"])
        rows.append(
            {
                "image_id": f"{dataset}/{image.parent.name}/{image.name}",
                "path": portable(image, image_root),
                "dataset": dataset,
                "split": "test",
                "species_id": int(spec.get("species_id") or -1),
                "class_id": matched["id"] if matched else -1,
                "health": health,
                "host": spec["host"],
                "group_id": "",
                "label_quality": spec.get("label_quality") or "verified",
            }
        )
    return rows


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plantnet")
    p.add_argument("--root", required=True)
    p.add_argument("--class-map", required=True)
    p.add_argument("--names")
    p.add_argument("--metadata", help="Official image-id JSON for images/<species>/<image> layout")
    p.add_argument("--image-root", default=str(RAW))
    p.add_argument("--out", default=str(MANIFESTS / "plantnet.csv"))
    p.add_argument("--species-out", default=str(METADATA / "species.json"))
    p = commands.add_parser("inventory")
    p.add_argument("--images", required=True)
    p.add_argument("--out", default=str(METADATA / "plantwild_taxonomy.csv"))
    p = commands.add_parser("taxonomy")
    p.add_argument("--csv", required=True)
    p.add_argument("--out", default=str(METADATA / "plantwild_taxonomy.json"))
    p = commands.add_parser("plantwild")
    p.add_argument("--root", required=True)
    p.add_argument("--taxonomy", default=str(METADATA / "plantwild_taxonomy.json"))
    p.add_argument("--image-root", default=str(RAW))
    p.add_argument("--out", default=str(MANIFESTS / "plantwild.csv"))
    p = commands.add_parser("external")
    p.add_argument("--root", required=True)
    p.add_argument("--mapping", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--taxonomy", default=str(METADATA / "plantwild_taxonomy.json"))
    p.add_argument("--image-root", default=str(RAW))
    p.add_argument("--out", required=True)
    p = commands.add_parser("audit")
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--out", default=str(METADATA / "audit.json"))
    p = commands.add_parser("release")
    p.add_argument("--plantnet", default=str(MANIFESTS / "plantnet.csv"))
    p.add_argument("--plantwild", default=str(MANIFESTS / "plantwild.csv"))
    p.add_argument("--species", default=str(METADATA / "species.json"))
    p.add_argument("--taxonomy", default=str(METADATA / "plantwild_taxonomy.json"))
    p.add_argument("--out", default=str(METADATA / "data_release.json"))
    args = parser.parse_args()
    if args.command == "plantnet":
        rows, classes = plantnet(
            args.root, args.class_map, args.names, args.image_root, args.metadata
        )
        write_manifest(args.out, rows)
        write_json(args.species_out, {"classes": classes})
        write_json(Path(args.out).with_suffix(".stats.json"), manifest_stats(rows))
    elif args.command == "inventory":
        inventory(args.images, args.out)
    elif args.command == "taxonomy":
        taxonomy_from_csv(args.csv, args.out)
    elif args.command == "plantwild":
        rows = plantwild(args.root, Taxonomy.load(args.taxonomy), args.image_root)
        write_manifest(args.out, rows)
        write_json(Path(args.out).with_suffix(".stats.json"), manifest_stats(rows))
    elif args.command == "external":
        write_manifest(
            args.out,
            external(
                args.root, args.mapping, Taxonomy.load(args.taxonomy), args.image_root, args.dataset
            ),
        )
    elif args.command == "release":
        print(
            freeze_release(args.out, args.plantnet, args.plantwild, args.species, args.taxonomy)[
                "release_id"
            ]
        )
    else:
        write_json(args.out, audit_manifests(args.manifests))


if __name__ == "__main__":
    main()
