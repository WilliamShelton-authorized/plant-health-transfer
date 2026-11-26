"""Prepare PlantDoc using the preserved semantic mapping and overlap decisions."""

import json
import os
from plant_health.config import write_json
from plant_health.datasets.manifest import Taxonomy, write_manifest
from plant_health.datasets.prepare import external
from plant_health.paths import MANIFESTS, METADATA, RAW, ROOT


def main():
    os.chdir(ROOT)
    audit_path = METADATA / "plantdoc_audit.json"
    audit = json.loads(audit_path.read_text())
    excluded = {row["image_id"] for row in audit["excluded_overlap"]}
    rows = external(
        RAW / "plantdoc/test",
        METADATA / "plantdoc_mapping.csv",
        Taxonomy.load(METADATA / "plantwild_taxonomy.json"),
        RAW,
        "plantdoc",
    )
    retained = [row for row in rows if row["image_id"] not in excluded]
    write_manifest(MANIFESTS / "plantdoc.csv", retained)
    audit.update(
        original_n=len(rows),
        retained_n=len(retained),
        verification_mode="replay_recorded_overlap_decisions",
        new_duplicate_discovery=False,
    )
    write_json(audit_path, audit)


if __name__ == "__main__":
    main()
