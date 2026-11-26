"""One image, two forward passes: plant identity and health/disease."""

from PIL import Image
import argparse
import os
import torch
from plant_health.config import write_json
from plant_health.datasets.manifest import Taxonomy, image_transform
from plant_health.evaluation.metrics import decode
from plant_health.models.artifacts import read_species_package
from plant_health.models.backbones import VisionBackbone
from plant_health.models.model import load_checkpoint
from plant_health.paths import ROOT, RUNS


@torch.inference_mode()
def predict(checkpoint_path, image_path, device="cpu", species_export=None):
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    taxonomy = Taxonomy(checkpoint["taxonomy"])
    with Image.open(image_path) as image:
        images = (
            image_transform(checkpoint["config"]["data"]["image_size"])(image.convert("RGB"))
            .unsqueeze(0)
            .to(device)
        )
    if model.adaptation == "full":
        base = read_species_package(species_export)
        species_backbone = (
            VisionBackbone(base["backbone_config"], initialize=False).to(device).eval()
        )
        species_backbone.load_state_dict(base["backbone"])
        features, _ = species_backbone(images)
        weight, bias = (
            base["species_head"]["weight"].to(device),
            base["species_head"]["bias"].to(device),
        )
        species_logits = torch.nn.functional.linear(features, weight, bias)
        species_classes = base["species_classes"]
    else:
        species_logits = model.forward_species(images)
        species_classes = checkpoint["species_classes"]
    species_id = species_logits.argmax(1).item()
    output = model(images)
    decoded = decode(output["logits"], taxonomy, checkpoint["threshold"])
    diseased = bool(decoded["prediction"][0] > 0)
    disease_id = int(decoded["disease_id"][0])
    result = {
        "image": str(image_path),
        "species": species_classes[species_id],
        "species_softmax_score": float(species_logits.softmax(1).max()),
        "status": "diseased" if diseased else "healthy",
        "q_diseased": float(decoded["q"][0]),
        "threshold": checkpoint["threshold"],
        "disease_class": taxonomy.classes[disease_id]["name"] if diseased else None,
    }
    if output["attention"] is not None:
        result["attention"] = output["attention"][0].cpu().tolist()
    return result


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--species-export")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=str(RUNS / "prediction.json"))
    args = parser.parse_args()
    result = predict(args.checkpoint, args.image, args.device, args.species_export)
    write_json(args.out, result)
    print({k: v for k, v in result.items() if k != "attention"})


if __name__ == "__main__":
    main()
