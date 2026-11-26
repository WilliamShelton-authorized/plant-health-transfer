# Upstream code

| Component | Source | License |
|---|---|---|
| DINOv2 vision transformer and required layers | https://github.com/facebookresearch/dinov2 | Apache-2.0; `_vendor/dinov2/LICENSE` |
| loralib Q/V merged linear layer | https://github.com/microsoft/LoRA | MIT; `_vendor/loralib/LICENSE.md` |
| ResNet50 and ConvNeXt-Tiny | https://github.com/pytorch/vision | Installed Torchvision package |

The included DINOv2 and loralib sources are reduced to the components used by this project. Original copyright and license headers are retained. Included source paths are recorded in `src/plant_health/_vendor/UPSTREAM.json`.

The project implements the global–local classification head, two-stage composition, data converters and experiment workflow. Team-supplied code informed the training logs, resumable checkpoints, gradient accumulation, metadata adapter and checked species export. No external license is asserted for that team-supplied code.

Dataset images and pretrained weight binaries are downloaded separately from their official sources. Their usage conditions remain those of the original releases.
