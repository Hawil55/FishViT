import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vit_b_16


class FishViT(nn.Module):
    def __init__(self, num_classes: int, input_size=(128, 384), num_stripes: int = 4):
        super().__init__()
        self.input_size = input_size
        self.num_stripes = num_stripes

        self.vit = vit_b_16(weights="IMAGENET1K_V1")
        self.vit.heads = nn.Identity()

        old_pos_embed = self.vit.encoder.pos_embedding  # [1, 197, 768]
        cls_pos_embed = old_pos_embed[:, :1, :]
        patch_pos_embed = old_pos_embed[:, 1:, :]

        patch_pos_embed = patch_pos_embed.reshape(1, 14, 14, 768).permute(0, 3, 1, 2)
        new_h, new_w = input_size[0] // 16, input_size[1] // 16
        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            size=(new_h, new_w),
            mode="bicubic",
            align_corners=False,
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, 768)
        self.vit.encoder.pos_embedding = nn.Parameter(
            torch.cat((cls_pos_embed, patch_pos_embed), dim=1)
        )

        self.stripe_classifiers = nn.ModuleList(
            [nn.Linear(768, num_classes, bias=False) for _ in range(num_stripes)]
        )

        self.bn_neck = nn.BatchNorm1d(768)
        self.bn_neck.bias.requires_grad_(False)
        self.classifier = nn.Linear(768, num_classes, bias=False)

    def forward(self, x: torch.Tensor):
        x = self.vit.conv_proj(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)

        n = x.shape[0]
        cls_tokens = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.vit.encoder.pos_embedding
        x = self.vit.encoder(x)

        global_feat = x[:, 0]
        new_h, new_w = self.input_size[0] // 16, self.input_size[1] // 16
        patch_feats = x[:, 1:].permute(0, 2, 1).reshape(n, 768, new_h, new_w)

        if self.training:
            stripe_scores = []
            chunk_size = new_h // self.num_stripes
            for i in range(self.num_stripes):
                stripe = patch_feats[:, :, i * chunk_size : (i + 1) * chunk_size, :]
                stripe_vec = F.adaptive_avg_pool2d(stripe, (1, 1)).view(n, -1)
                stripe_scores.append(self.stripe_classifiers[i](stripe_vec))

        bn_feat = self.bn_neck(global_feat)
        cls_score = self.classifier(bn_feat)

        if self.training:
            return global_feat, cls_score, stripe_scores
        return bn_feat
