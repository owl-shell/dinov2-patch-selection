import timm
import torch
import torch.nn as nn


class DinoV2Encoder(nn.Module):
    def __init__(self, model_name: str, embed_dim: int, trainable: bool = False):
        super().__init__()

        self.backbone = timm.create_model(
            model_name, pretrained=True, num_classes=0, dynamic_img_size=True
        )
        self.trainable = trainable
        self.embed_dim = embed_dim
        self.teacher_apply_norm1 = False

        if not trainable:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        # frozen backbone stays in eval() whatever the outer module does
        super().train(mode)
        if not self.trainable:
            self.backbone.eval()
        return self

    def forward_patch_tokens(self, images: torch.Tensor) -> torch.Tensor:

        ctx = torch.no_grad() if not self.trainable else torch.enable_grad()
        with ctx:
            feats = self.backbone.forward_features(images)
            if isinstance(feats, dict):
                patch_tokens = feats["x_norm_patchtokens"]
            else:
                num_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
                patch_tokens = feats[:, num_prefix:, :]
        return patch_tokens

    @staticmethod
    def gather_tokens(patch_tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:

        B, N, D = patch_tokens.shape
        idx_expanded = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, k, D)
        return torch.gather(patch_tokens, dim=1, index=idx_expanded)

    @torch.no_grad()
    def forward_patch_tokens_and_cls_attention(self, images: torch.Tensor, apply_norm1: bool = True):
        captured = {}

        def _capture_input(module, inputs):
            captured["x"] = inputs[0]

        blk = self.backbone.blocks[-1]
        handle = blk.register_forward_pre_hook(_capture_input)
        try:
            feats = self.backbone.forward_features(images)
        finally:
            handle.remove()
        num_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        patch_tokens = feats["x_norm_patchtokens"] if isinstance(feats, dict) else feats[:, num_prefix:, :]

        x = captured["x"]
        if apply_norm1:
            x = blk.norm1(x)
        attn_module = blk.attn
        B, N, C = x.shape
        qkv = attn_module.qkv(x).reshape(
            B, N, 3, attn_module.num_heads, attn_module.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attn_module.q_norm(q), attn_module.k_norm(k)
        q = q * attn_module.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        cls_to_patches = attn[:, :, 0, :].mean(dim=1)[:, num_prefix:]
        cls_to_patches = cls_to_patches / cls_to_patches.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return patch_tokens, cls_to_patches

    def get_cls_attention_to_patches(self, images: torch.Tensor, allow_grad: bool = False) -> torch.Tensor:
        captured = {}

        def _capture_input(module, inputs):
            captured["x"] = inputs[0]

        handle = self.backbone.blocks[-1].register_forward_pre_hook(_capture_input)
        ctx = torch.enable_grad() if allow_grad else torch.no_grad()
        with ctx:
            self.backbone.forward_features(images)
        handle.remove()

        x = captured["x"]
        if getattr(self, "teacher_apply_norm1", False):  # target ablation only
            x = self.backbone.blocks[-1].norm1(x)
        attn_module = self.backbone.blocks[-1].attn
        B, N, C = x.shape
        qkv = attn_module.qkv(x).reshape(
            B, N, 3, attn_module.num_heads, attn_module.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = attn_module.q_norm(q), attn_module.k_norm(k)
        q = q * attn_module.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)  # (B, num_heads, N, N)

        num_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        cls_to_all = attn[:, :, 0, :].mean(dim=1)      # (B, N), avg over heads
        cls_to_patches = cls_to_all[:, num_prefix:]     # (B, num_patches), drop CLS(+register) columns
        cls_to_patches = cls_to_patches / cls_to_patches.sum(dim=1, keepdim=True).clamp_min(1e-8)

        if allow_grad:
            return cls_to_patches
        return cls_to_patches.detach()