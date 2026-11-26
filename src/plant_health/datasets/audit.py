"""Rebuild the frozen manifests from the recorded exclusion decisions."""

import csv
import json
import os
from plant_health.config import write_json
from plant_health.datasets.manifest import read_manifest, write_manifest, manifest_stats
from plant_health.datasets.release import freeze_release
from plant_health.paths import MANIFESTS, METADATA, ROOT


def main():
    os.chdir(ROOT)
    with (METADATA / "automatic_exclusions.csv").open(newline="") as stream:
        excluded = {row["image_id"] for row in csv.DictReader(stream)}
    stats = {}
    for name in ("plantnet", "plantwild"):
        original = read_manifest(METADATA / "original" / (name + ".csv"))
        retained = [row for row in original if row["image_id"] not in excluded]
        write_manifest(MANIFESTS / (name + ".csv"), retained)
        stats[name] = manifest_stats(retained)
    release = freeze_release(
        METADATA / "data_release.json",
        MANIFESTS / "plantnet.csv",
        MANIFESTS / "plantwild.csv",
        METADATA / "species.json",
        METADATA / "plantwild_taxonomy.json",
    )
    audit_path = METADATA / "automatic_audit.json"
    audit = json.loads(audit_path.read_text())
    audit.update(
        data_release_id=release["release_id"],
        stats=stats,
        verification_mode="replay_recorded_exclusions",
        new_duplicate_discovery=False,
    )
    write_json(audit_path, audit)
    decision_path = METADATA / "review_decision.json"
    decision = json.loads(decision_path.read_text())
    decision["data_release_id"] = release["release_id"]
    write_json(decision_path, decision)


if __name__ == "__main__":
    main()
