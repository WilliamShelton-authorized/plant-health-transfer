"""Global-only, mean-local and guided global-local disease heads."""

from torch import nn
from torch.nn import functional as F
import torch


class GlobalLocalHead(nn.Module):

    def __init__(self, dim, classes, fusion="guided", attention_dim=128):
        super().__init__()
        self.fusion = fusion
        if fusion == "guided":
            self.conv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
            self.norm = nn.LayerNorm(dim)
            self.patch_proj = nn.Linear(dim, attention_dim, bias=False)
            self.global_proj = nn.Linear(dim, attention_dim, bias=False)
            self.score = nn.Linear(attention_dim, 1, bias=False)
        self.classifier = nn.Linear(dim if fusion == "global" else 2 * dim, classes)

    def forward(self, global_features, patches=None, grid=None, shuffle_attention=False):
        attention = None
        if self.fusion == "global":
            fused = global_features
        else:
            if self.fusion == "guided":
                height, width = grid
                feature_map = patches.transpose(1, 2).reshape(
                    patches.shape[0], patches.shape[2], height, width
                )
                update = F.gelu(self.conv(feature_map)).flatten(2).transpose(1, 2)
                patches = self.norm(patches + update)
                energy = self.score(
                    torch.tanh(
                        self.patch_proj(patches) + self.global_proj(global_features).unsqueeze(1)
                    )
                ).squeeze(-1)
                attention = energy.softmax(dim=1)
                if shuffle_attention:
                    attention = attention[
                        :, torch.randperm(attention.shape[1], device=attention.device)
                    ]
                local = torch.sum(attention.unsqueeze(-1) * patches, dim=1)
            else:
                attention = patches.new_full(patches.shape[:2], 1.0 / patches.shape[1])
                local = patches.mean(dim=1)
            fused = torch.cat([global_features, local], dim=1)
        return {"logits": self.classifier(fused), "attention": attention, "global": global_features}
