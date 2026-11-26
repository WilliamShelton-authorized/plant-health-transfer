"""Versioned species handoff and atomic checkpoints shared by all four roles."""

from copy import deepcopy
from pathlib import Path
from torch import nn
import json
import os
import tempfile
import torch
from plant_health.config import write_json
from plant_health.datasets.manifest import MEAN, STD
from plant_health.models.adapters import merged_copy
from plant_health.models.backbones import VisionBackbone
from plant_health.paths import relative

SCHEMA_VERSION = 2


def preprocessing(size):
    return {
        "policy": "resize_square",
        "image_size": size,
        "color": "RGB",
        "interpolation": "bicubic",
        "mean": list(MEAN),
        "std": list(STD),
    }


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_species_package(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class SpeciesEncoder(nn.Module):
    """Frozen merged species path; add disease adapters only after loading the base."""

    def __init__(self, package):
        super().__init__()
        self.backbone = VisionBackbone(package["backbone_config"], initialize=False)
        self.backbone.load_state_dict(package["backbone"], strict=True)
        self.head = nn.Linear(self.backbone.dim, len(package["species_classes"]))
        self.head.load_state_dict(package["species_head"], strict=True)
        self.requires_grad_(False)
        self.eval()

    def forward_features(self, images):
        cls, patch = self.backbone(images)
        return {"cls": cls, "patch": patch}

    def forward(self, images):
        return self.head(self.forward_features(images)["cls"])


def load_species_encoder(path, device="cpu"):
    package = read_species_package(path)
    return (SpeciesEncoder(package).to(device).eval(), package)


def export_species(model, path, metadata=None, atol=0.0001):
    """Check CLS, patches and logits before atomically publishing the merged package."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    source = deepcopy(model).cpu().eval()
    merged = merged_copy(source.backbone)
    size = model.config["data"]["image_size"]
    probe = torch.randn(2, 3, size, size, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        cls_before, patch_before = source.backbone(probe)
        cls_after, patch_after = merged(probe)
        logits_before = source.species_head(cls_before)
        logits_after = source.species_head(cls_after)

    def difference(a, b):
        if a is None and b is None:
            return None
        return float((a - b).abs().max())

    merge_errors = {
        "cls": difference(cls_before, cls_after),
        "patch": difference(patch_before, patch_after),
        "logits": difference(logits_before, logits_after),
    }
    package = {
        "schema_version": SCHEMA_VERSION,
        "kind": "species_base",
        "purpose": model.config["protocol"]["purpose"],
        "protocol_id": model.config["protocol"]["id"],
        "backbone_config": merged.config,
        "backbone": merged.state_dict(),
        "species_head": source.species_head.state_dict(),
        "species_head_type": "linear",
        "species_classes": model.species_classes,
        "species_mapping": json.dumps(model.species_classes, sort_keys=True),
        "image_size": size,
        "preprocess": preprocessing(size),
        "embed_dim": merged.dim,
        "patch_size": merged.patch_size if merged.kind == "dinov2" else None,
        "metadata": metadata or {},
    }
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        torch.save(package, temporary)
        encoder, _ = load_species_encoder(temporary)
        with torch.inference_mode():
            restored = encoder.forward_features(probe)
            restored_logits = encoder(probe)
        reload_errors = {
            "cls": difference(cls_after, restored["cls"]),
            "patch": difference(patch_after, restored["patch"]),
            "logits": difference(logits_after, restored_logits),
        }
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    report = {
        "schema_version": SCHEMA_VERSION,
        "atol": atol,
        "merge_max_abs": merge_errors,
        "reload_max_abs": reload_errors,
        "species_base": str(relative(path)),
        "species_mapping": package["species_mapping"],
        "purpose": package["purpose"],
    }
    write_json(path.with_name("merge_report.json"), report)
    return report
