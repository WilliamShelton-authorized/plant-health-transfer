"""Pinned official DINOv2 and Torchvision image backbones."""

from copy import deepcopy
from torch import nn
from torchvision.models import resnet50, convnext_tiny
import torch
from plant_health._vendor.dinov2.models.vision_transformer import DinoVisionTransformer
from plant_health.paths import relative


class VisionBackbone(nn.Module):

    def __init__(self, cfg, initialize=True):
        super().__init__()
        self.kind = cfg["name"]
        self.config = deepcopy(cfg)
        if self.kind == "dinov2":
            kwargs = dict(
                img_size=518,
                patch_size=14,
                embed_dim=384,
                depth=12,
                num_heads=6,
                init_values=1.0,
                num_register_tokens=0,
            )
            if "architecture" in cfg:
                kwargs.update(cfg["architecture"])
            self.net = DinoVisionTransformer(**kwargs)
            self.dim, self.patch_size = (kwargs["embed_dim"], kwargs["patch_size"])
        elif self.kind == "resnet50":
            self.net = resnet50(weights=None)
            self.dim = self.net.fc.in_features
        elif self.kind == "convnext_tiny":
            self.net = convnext_tiny(weights=None)
            self.dim = self.net.classifier[-1].in_features
        if initialize and cfg["pretrained"]:
            weights = str(relative(cfg["weights"]))
            self.net.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True), strict=True
            )
            self.config["initial_weights"] = weights
        if self.kind == "resnet50":
            self.net.fc = nn.Identity()
        elif self.kind == "convnext_tiny":
            self.net.classifier[-1] = nn.Identity()

    def forward(self, images):
        if self.kind == "dinov2":
            features = self.net.forward_features(images)
            return (features["x_norm_clstoken"], features["x_norm_patchtokens"])
        return (self.net(images), None)
