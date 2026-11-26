"""Microsoft LoRA Q/V insertion, disabling and non-mutating merge."""

from contextlib import contextmanager
from copy import deepcopy
from torch import nn
import torch
from plant_health._vendor.loralib.layers import MergedLinear


def add_qv_lora(backbone, rank=8, alpha=16, dropout=0.0):
    count = 0
    for name, module in list(backbone.named_modules()):
        if name.endswith("attn.qkv") and isinstance(module, nn.Linear):
            parent_name, attr = name.rsplit(".", 1)
            parent = backbone.get_submodule(parent_name)
            replacement = MergedLinear(
                module.in_features,
                module.out_features,
                r=rank,
                lora_alpha=alpha,
                lora_dropout=dropout,
                enable_lora=[True, False, True],
                bias=module.bias is not None,
                merge_weights=False,
            )
            replacement.to(device=module.weight.device, dtype=module.weight.dtype)
            with torch.no_grad():
                replacement.weight.copy_(module.weight)
                if module.bias is not None:
                    replacement.bias.copy_(module.bias)
            setattr(parent, attr, replacement)
            count += 1
    for name, parameter in backbone.named_parameters():
        parameter.requires_grad_("lora_" in name)
    return count


@contextmanager
def disable_lora(backbone):
    layers = [m for m in backbone.modules() if isinstance(m, MergedLinear)]
    ranks = [m.r for m in layers]
    for layer in layers:
        layer.r = 0
    try:
        yield
    finally:
        for layer, rank in zip(layers, ranks):
            layer.r = rank


def merged_copy(backbone):
    result = deepcopy(backbone).cpu().eval()
    for name, module in list(result.named_modules()):
        if isinstance(module, MergedLinear):
            plain = nn.Linear(
                module.in_features, module.out_features, bias=module.bias is not None
            ).to(module.weight)
            with torch.no_grad():
                plain.weight.copy_(module.weight + module.merge_AB() * module.scaling)
                if module.bias is not None:
                    plain.bias.copy_(module.bias)
            parent_name, attr = name.rsplit(".", 1)
            setattr(result.get_submodule(parent_name), attr, plain)
    return result
