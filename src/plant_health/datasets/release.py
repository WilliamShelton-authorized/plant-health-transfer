"""Named dataset release and its explicit asset paths."""

from pathlib import Path
import json
from plant_health.config import write_json
from plant_health.paths import relative


def freeze_release(path, plantnet_manifest, plantwild_manifest, species_classes, taxonomy):
    files = dict(
        plantnet_manifest=plantnet_manifest,
        plantwild_manifest=plantwild_manifest,
        species_classes=species_classes,
        taxonomy=taxonomy,
    )
    release = {
        "schema_version": 2,
        "release_id": "dda4220-cleaned-v1",
        "datasets": {"plantnet": "v1.1", "plantwild": "v1"},
        "assets": {key: {"path": str(relative(value))} for key, value in files.items()},
    }
    write_json(path, release)
    return release


def read_release(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
