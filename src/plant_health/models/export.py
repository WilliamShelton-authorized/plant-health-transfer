"""Re-export a selected first-stage checkpoint with merge and reload checks."""

from pathlib import Path
import argparse
import os
from plant_health.models.model import load_checkpoint
from plant_health.paths import ROOT, relative


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    model, checkpoint = load_checkpoint(args.checkpoint)
    output = args.out or str(Path(args.checkpoint).parent / "species_base.pt")
    print(
        model.export_species(
            output,
            {
                "selected_checkpoint": str(relative(args.checkpoint)),
                "epoch": checkpoint["epoch"],
                "selection_score": checkpoint["selection_score"],
                "source_version": checkpoint["provenance"]["environment"]["source_version"],
                "data_release_id": checkpoint["provenance"]["data_release_id"],
            },
        )
    )


if __name__ == "__main__":
    main()
