"""Two-stage plant identity and disease model composition."""

from copy import deepcopy
from torch import nn
import torch
from plant_health.models.adapters import add_qv_lora, disable_lora
from plant_health.models.artifacts import read_species_package, export_species
from plant_health.models.backbones import VisionBackbone
from plant_health.models.heads import GlobalLocalHead


class PlantHealthModel(nn.Module):

    def __init__(self, cfg, disease_classes=0, initialize=True, species_classes=None):
        super().__init__()
        self.config = deepcopy(cfg)
        model_cfg = cfg["model"]
        self.stage = cfg["stage"]
        base_file = cfg["init_species"]
        base = read_species_package(base_file) if initialize and base_file else None
        backbone_cfg = base["backbone_config"] if base else model_cfg["backbone"]
        self.backbone = VisionBackbone(backbone_cfg, initialize=initialize and base is None)
        self.species_classes = base["species_classes"] if base else species_classes or []
        species_count = len(self.species_classes) or model_cfg["num_species"]
        self.species_head = nn.Linear(self.backbone.dim, species_count)
        if base:
            self.backbone.load_state_dict(base["backbone"], strict=True)
            self.species_head.load_state_dict(base["species_head"], strict=True)
        for parameter in self.species_head.parameters():
            parameter.requires_grad_(self.stage == "species")
        adaptation = model_cfg["adaptation"]
        if adaptation == "lora":
            add_qv_lora(self.backbone.net, **model_cfg["lora"])
        elif adaptation == "linear":
            self.backbone.requires_grad_(False)
        self.adaptation = adaptation
        if self.stage == "disease":
            fusion = model_cfg["fusion"]
            self.disease_head = GlobalLocalHead(
                self.backbone.dim, disease_classes, fusion, model_cfg["attention_dim"]
            )

    def train(self, mode=True):
        super().train(mode)
        if self.adaptation == "linear":
            self.backbone.eval()
        return self

    def forward(self, images, shuffle_attention=False):
        global_features, patches = self.backbone(images)
        if self.stage == "species":
            return {"logits": self.species_head(global_features), "attention": None}
        grid = (
            (
                images.shape[-2] // self.backbone.patch_size,
                images.shape[-1] // self.backbone.patch_size,
            )
            if patches is not None
            else None
        )
        return self.disease_head(global_features, patches, grid, shuffle_attention)

    def forward_species(self, images):
        if self.stage == "species":
            return self(images)["logits"]
        if self.config["init_species"] is None:
            raise ValueError("This disease control has no trained species head.")
        if self.adaptation == "full":
            raise ValueError("Evaluate the preserved species export for a fine-tuned CNN.")
        with disable_lora(self.backbone.net):
            global_features, _ = self.backbone(images)
            return self.species_head(global_features)

    def export_species(self, path, metadata=None):
        return export_species(self, path, metadata)


def parameter_counts(model):
    return {
        "total": sum((p.numel() for p in model.parameters())),
        "trainable": sum((p.numel() for p in model.parameters() if p.requires_grad)),
    }


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PlantHealthModel(
        checkpoint["config"],
        len(checkpoint["taxonomy"]),
        initialize=False,
        species_classes=checkpoint["species_classes"],
    )
    model.load_state_dict(checkpoint["state"], strict=True)
    return (model.to(device).eval(), checkpoint)
