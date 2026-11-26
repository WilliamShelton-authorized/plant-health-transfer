"""Shared manifest, taxonomy, transforms and host-status sampler."""

from PIL import Image
from collections import Counter, defaultdict
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode
import csv
import json

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MANIFEST_FIELDS = [
    "image_id",
    "path",
    "dataset",
    "split",
    "species_id",
    "class_id",
    "health",
    "host",
    "group_id",
    "label_quality",
    "lighting",
    "distance",
    "background",
]


class Taxonomy:

    def __init__(self, classes):
        self.classes = sorted(
            [{**c, "id": int(c["id"]), "health": int(c["health"])} for c in classes],
            key=lambda c: c["id"],
        )
        self.healthy = [c["id"] for c in self.classes if int(c["health"]) == 0]
        self.diseased = [c["id"] for c in self.classes if int(c["health"]) == 1]
        self.disease_to_coarse = {int(k): j + 1 for j, k in enumerate(self.diseased)}
        self.by_name = {c["name"]: c for c in self.classes}

    def state(self, class_id):
        return self.classes[int(class_id)]["health"]

    def host(self, class_id):
        return self.classes[int(class_id)]["host"]

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["classes"])

    def coarse(self, class_id):
        return self.disease_to_coarse.get(int(class_id), 0)


def read_manifest(path, split=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("species_id", "class_id", "health"):
            row[key] = int(row[key])
        row.setdefault("label_quality", "verified")
    return [r for r in rows if split is None or r["split"] == split]


def write_manifest(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in MANIFEST_FIELDS})


def manifest_stats(rows):
    return {
        "num_images": len(rows),
        "split_counts": dict(sorted(Counter((r["split"] for r in rows)).items())),
        "num_species": len({int(r["species_id"]) for r in rows if int(r["species_id"]) >= 0}),
        "num_classes": len({int(r["class_id"]) for r in rows if int(r["class_id"]) >= 0}),
        "host_status_counts": dict(
            sorted(Counter((f"{r['host']}/{r['health']}" for r in rows if r.get("host"))).items())
        ),
    }


def image_transform(size=224, train=False):
    ops = [T.Resize((size, size), interpolation=InterpolationMode.BICUBIC)]
    if train:
        ops += [
            T.RandomHorizontalFlip(),
            T.RandomRotation(
                10,
                interpolation=InterpolationMode.BILINEAR,
                fill=tuple((round(255 * c) for c in MEAN)),
            ),
            T.ColorJitter(brightness=0.1, contrast=0.1),
        ]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(MEAN, STD)])


class ManifestDataset(Dataset):

    def __init__(self, manifest, root, split, size=224, train=False):
        self.rows = read_manifest(manifest, split)
        self.root = Path(root)
        self.transform = image_transform(size, train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            image = self.transform(image.convert("RGB"))
        return {
            "image": image,
            "species_id": row["species_id"],
            "class_id": row["class_id"],
            "health": row["health"],
            "index": index,
        }


def audit_manifests(manifests):
    counts, groups = (Counter(), defaultdict(list))
    for manifest in manifests:
        for row in read_manifest(manifest):
            location = (row["dataset"], row["split"])
            counts["/".join(location)] += 1
            if row["group_id"]:
                groups[row["dataset"], row["group_id"]].append(location)
    issues = [
        {"kind": "group_cross_split", "group": group, "locations": locations}
        for group, locations in groups.items()
        if len(set(locations)) > 1
    ]
    return {"counts": dict(counts), "issues": issues}
