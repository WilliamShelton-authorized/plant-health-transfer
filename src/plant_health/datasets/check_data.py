"""Print the frozen dataset counts and label space."""

import json
import os
from plant_health.datasets.manifest import read_manifest, manifest_stats, Taxonomy
from plant_health.datasets.protocol import label_space
from plant_health.datasets.release import read_release
from plant_health.paths import MANIFESTS, METADATA, ROOT


def main():
    os.chdir(ROOT)
    result = {
        "release": read_release(METADATA / "data_release.json")["release_id"],
        "datasets": {
            name: manifest_stats(read_manifest(MANIFESTS / (name + ".csv")))
            for name in ("plantnet", "plantwild")
        },
        "label_space": label_space(Taxonomy.load(METADATA / "plantwild_taxonomy.json")),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
