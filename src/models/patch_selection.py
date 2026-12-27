"""PatchSelection: patch scorer + frozen DINOv2 + attention pooling + diffusion policy."""

import torch
import torch.nn as nn

from .scorer import (
    ScorerNetwork,
    select_top_k,
    select_adaptive_k,
    soft_mask,
    mask_sparsity_loss,
    mask_bimodality_loss,
    mask_consistency_loss,
)
from .dinov2_encoder import DinoV2Encoder
from .attention_pooling import AttentionPoolAggregation
from .policy_transformer import PolicyTransformer
from .diffusion_head import DDPMScheduler, DiffusionActionEmbedding, NoisePredictionHead


class PatchSelection(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self.scorer = ScorerNetwork(
            image_size=cfg.data.image_size,
            patch_size=cfg.data.patch_size,
            hidden_dim=cfg.scorer.hidden_dim,
            # scorer sees the image only by default
            use_dino_attention_input=getattr(cfg.scorer, "use_dino_attention_input", False),
            mask_budget=float(cfg.scorer.top_k) / ((cfg.data.image_size // cfg.data.patch_size) ** 2),
        )
        self.top_k = cfg.scorer.top_k

        self.scorer_enabled = bool(getattr(cfg.scorer, "enabled", True))
        if not self.scorer_enabled:
            for p in self.scorer.parameters():
                p.requires_grad_(False)
        self._eval_rng = None

        self.register_buffer("train_progress", torch.tensor(1.0), persistent=True)
        self._epoch = 0
        self.warmup_epochs = int(getattr(cfg.scorer, "warmup_epochs", 0))

        self.dinov2 = DinoV2Encoder(
            model_name=cfg.dinov2.model_name,
            embed_dim=cfg.dinov2.embed_dim,
            trainable=cfg.dinov2.trainable,
        )
        self.dinov2.teacher_apply_norm1 = bool(getattr(cfg.scorer, "teacher_norm1", False))

        # pooled tokens per view (1 by default)
        self.num_agg_queries = int(getattr(cfg.aggregation, "num_queries", 1))
        self.aggregation = AttentionPoolAggregation(
            embed_dim=cfg.dinov2.embed_dim,
            num_heads=cfg.aggregation.num_heads,
            dropout=cfg.aggregation.dropout,
            num_queries=self.num_agg_queries,
        )
        self.dense = bool(getattr(cfg.policy_transformer, "dense_patches", False))
        if self.dense:
            assert not self.scorer_enabled, "dense_patches needs scorer.enabled: false"
            assert not getattr(cfg.policy_transformer, "goal_conditioning", True), "dense: no goal block"
            self.num_agg_queries = (cfg.data.image_size // cfg.data.patch_size) ** 2
            self.dense_norm = nn.LayerNorm(cfg.dinov2.embed_dim)
            for p_ in self.aggregation.parameters():
                p_.requires_grad_(False)

        # DINOv2 dim -> transformer dim
        self.obs_proj = nn.Linear(cfg.dinov2.embed_dim, cfg.policy_transformer.d_model)

        # no goal image for Push-T / BlockPush / Cube, goal-conditioned for LIBERO-Goal
        self.goal_conditioning = getattr(cfg.policy_transformer, "goal_conditioning", True)
        if self.goal_conditioning:
            self.goal_proj = nn.Linear(cfg.dinov2.embed_dim, cfg.policy_transformer.d_model)

        # views per sample = frames x cameras, each one is scored and pooled on its own
        self.num_views = getattr(cfg.data, "num_views", 1)
        # goal images per sample (LIBERO-Goal: 2)
        self.num_goal_views = getattr(cfg.data, "num_goal_views", 1) if self.goal_conditioning else 0

        self.action_embed = DiffusionActionEmbedding(
            action_dim=cfg.data.action_dim, d_model=cfg.policy_transformer.d_model
        )

        self.policy_transformer = PolicyTransformer(
            d_model=cfg.policy_transformer.d_model,
            n_heads=cfg.policy_transformer.n_heads,
            n_layers=cfg.policy_transformer.n_layers,
            action_horizon=cfg.data.action_horizon,
            mlp_ratio=cfg.policy_transformer.mlp_ratio,
            dropout=cfg.policy_transformer.dropout,
            goal_conditioning=self.goal_conditioning,
            # the Obs/Goal blocks hold num_agg_queries tokens per view
            num_views=self.num_views * self.num_agg_queries,
            num_goal_views=self.num_goal_views * self.num_agg_queries,
        )

        self.noise_head = NoisePredictionHead(
            d_model=cfg.policy_transformer.d_model, action_dim=cfg.data.action_dim
        )

        self.scheduler = DDPMScheduler(num_train_timesteps=cfg.diffusion.num_train_timesteps)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        device = next(self.parameters()).device
        self.scheduler.to(device)
        return self

    # ---- schedules ----
    def set_epoch(self, epoch: int, num_epochs: int) -> None:
        """called once per epoch: sets the stage and moves the tau / lambda_d schedules"""
        self._epoch = int(epoch)
        warm = self.warmup_epochs
        denom = max(1, int(num_epochs) - warm - 1)
        progress = 0.0 if epoch < warm else min(1.0, max(0.0, (epoch - warm) / denom))
        self.train_progress.fill_(float(progress))
        # frozen-scorer ablation: after stage 1 only the mask bias b keeps training
        if getattr(self.cfg.scorer, "freeze_after_warmup", False) and epoch >= warm:
            for name, p_ in self.scorer.named_parameters():
                if name != "mask_bias":
                    p_.requires_grad_(False)

    @property
    def in_warmup(self) -> bool:
        """stage 1: distillation only"""
        return self.training and self._epoch < self.warmup_epochs

    def current_temperature(self) -> float:
        t0 = float(getattr(self.cfg.scorer, "mask_temperature", 1.0))
        t1 = float(getattr(self.cfg.scorer, "mask_temperature_final", t0))
        frac = float(getattr(self.cfg.scorer, "mask_temperature_anneal_frac", 1.0))
        p = min(1.0, float(self.train_progress) / max(frac, 1e-6))
        return t0 + (t1 - t0) * p

    def current_distill_weight(self) -> float:
        """lambda_d: full weight during warm-up, then decays to distill_weight_final"""
        w0 = float(getattr(self.cfg.scorer, "distill_weight", 1.0))
        w1 = float(getattr(self.cfg.scorer, "distill_weight_final", w0))
        if self._epoch < self.warmup_epochs:
            return w0
        return w0 + (w1 - w0) * float(self.train_progress)

    def build_mask(self, scores: torch.Tensor, temperature: float | None = None) -> torch.Tensor:
        """M_s = sigmoid((Norm(S) - b) / tau)"""
        return soft_mask(
            scores,
            self.current_temperature() if temperature is None else temperature,
            normalize=getattr(self.cfg.scorer, "mask_normalize", False),
            bias=self.scorer.mask_bias,
        )

    def sparsity_target(self) -> float | None:
        """rho, target fraction of kept patches. 'auto' = top_k / N, null = plain L1"""
        tgt = getattr(self.cfg.scorer, "sparsity_target", "auto")
        if tgt is None:
            return None                       # explicit null = plain L1
        if isinstance(tgt, str):              # "auto"
            return float(self.top_k) / float(self.scorer.num_patches)
        return float(tgt)

    def score_patches(self, obs_image: torch.Tensor, need_attention: bool | None = None):
        local_feats = self.scorer.analyze(obs_image)          # F(o_t)
        mask_logits = self.scorer.propose_mask(local_feats)   # (B, num_patches) - auxiliary logits S'

        if need_attention is None:
            need_attention = self.training or self.scorer.use_dino_attention_input
        need_attention = need_attention or self.scorer.use_dino_attention_input
        dinov2_attention = (
            self.dinov2.get_cls_attention_to_patches(obs_image, allow_grad=False)
            if need_attention else None
        )

        final_scores = self.scorer.score(local_feats, dinov2_attention)   # S_theta_s[F(o_t)]
        return final_scores, mask_logits, dinov2_attention

    def _flatten_views(self, obs_image: torch.Tensor):
        """(B, C, H, W) or (B, V, C, H, W) -> (B*V, C, H, W), plus (B, V) to reshape back"""
        if obs_image.dim() == 5:
            B, V = obs_image.shape[:2]
            return obs_image.reshape(B * V, *obs_image.shape[2:]), B, V
        return obs_image, obs_image.shape[0], 1

    def _pool_all_patches(self, obs_image: torch.Tensor):
        sel = getattr(self.cfg.scorer, "fixed_select", None)
        if sel == "teacher":
            patch_tokens, att = self.dinov2.forward_patch_tokens_and_cls_attention(obs_image)
        else:
            patch_tokens = self.dinov2.forward_patch_tokens(obs_image)          # (B, N, D)
        R, N = patch_tokens.shape[0], patch_tokens.shape[1]
        if self.dense:
            return self.obs_proj(self.dense_norm(patch_tokens)), float(N)
        if sel in ("random", "teacher"):
            k = int(getattr(self.cfg.scorer, "fixed_select_k", self.top_k))
            if sel == "random":
                if self.training:
                    u = torch.rand(R, N, device=patch_tokens.device)
                else:
                    if self._eval_rng is None:
                        self._eval_rng = torch.Generator(device="cpu")
                        self._eval_rng.manual_seed(int(getattr(self.cfg.scorer, "eval_select_seed", 0)))
                    u = torch.rand(R, N, generator=self._eval_rng).to(patch_tokens.device)
                idx = u.argsort(dim=1)[:, :k]
            else:
                idx = torch.topk(att, k, dim=1).indices
            selected = DinoV2Encoder.gather_tokens(patch_tokens, idx)
        else:
            k, selected = N, patch_tokens
        if getattr(self.cfg.scorer, "use_global_context_token", False):
            selected = torch.cat([selected, patch_tokens.mean(dim=1, keepdim=True)], dim=1)
        pooled = self.aggregation(selected)                                     # (B, m, D)
        return self.obs_proj(pooled), float(k)

    def _eval_override_indices(self, topk_idx: torch.Tensor, teacher_att: torch.Tensor | None,
                               num_patches: int) -> torch.Tensor:
        mode = getattr(self.cfg.scorer, "eval_select_mode", "learned")
        if mode == "learned":
            return topk_idx
        B, K = topk_idx.shape
        if mode == "random":
            if self._eval_rng is None:
                self._eval_rng = torch.Generator(device="cpu")
                self._eval_rng.manual_seed(int(getattr(self.cfg.scorer, "eval_select_seed", 0)))
            rows = [torch.randperm(num_patches, generator=self._eval_rng)[:K] for _ in range(B)]
            return torch.stack(rows).to(topk_idx.device)
        if mode == "teacher":
            assert teacher_att is not None, "teacher selection needs the attention pass"
            return torch.argsort(teacher_att, dim=1, descending=True)[:, :K].to(topk_idx.device)
        raise ValueError(f"unknown eval_select_mode {mode!r}")

    def encode_obs(self, obs_image: torch.Tensor) -> torch.Tensor:

        flat_image, B, V = self._flatten_views(obs_image)
        if not self.scorer_enabled:
            obs_token, _ = self._pool_all_patches(flat_image)                   # (B*V, m, D)
            return obs_token.reshape(B, V * self.num_agg_queries, obs_token.shape[-1])
        scores, _, _ = self.score_patches(flat_image)
        obs_token, _ = self._encode_obs_from_scores(flat_image, scores)  # (B*V, m, D)
        return obs_token.reshape(B, V * self.num_agg_queries, obs_token.shape[-1])

    def _mask_as_bias(self) -> bool:
        return getattr(self.cfg.scorer, "mask_as_attention_bias", True)

    def _use_soft_mask(self) -> bool:
        """soft mask in training, hard selection in eval mode (unless soft_mask_at_eval)"""
        if not getattr(self.cfg.scorer, "soft_mask", False):
            return False
        if self.training:
            return True
        return getattr(self.cfg.scorer, "soft_mask_at_eval", False)

    def _encode_obs_from_scores(self, obs_image: torch.Tensor, scores: torch.Tensor):

        # teacher selection (inference-only control) needs the DINOv2 attention too
        teacher_att = None
        if not self.training and getattr(self.cfg.scorer, "eval_select_mode", "learned") == "teacher":
            patch_tokens, teacher_att = self.dinov2.forward_patch_tokens_and_cls_attention(obs_image)
        else:
            patch_tokens = self.dinov2.forward_patch_tokens(obs_image)          # (B, num_patches, D)
        gate_ones = (not self.training) and bool(getattr(self.cfg.scorer, "eval_gate_ones", False))
        use_global_context = getattr(self.cfg.scorer, "use_global_context_token", False)
        global_token = patch_tokens.mean(dim=1, keepdim=True) if use_global_context else None  # (B,1,D)

        if self._use_soft_mask():
            # training path: all N patches, weighted by M_s
            mask = self.build_mask(scores)                                       # (B, N)
            selected = patch_tokens
            agg_mask = mask
            if use_global_context:
                selected = torch.cat([selected, global_token], dim=1)
                # the global-context token is never masked
                agg_mask = torch.cat([agg_mask, agg_mask.new_ones(agg_mask.shape[0], 1)], dim=1)
            pooled = self.aggregation(selected, soft_mask=agg_mask)              # (B, 1, D)
            # sum(M_s) is the soft version of k, compare with sparsity_target
            avg_k_used = mask.sum(dim=1).mean().item()
        elif getattr(self.cfg.scorer, "adaptive_k", False):
            topk_idx, topk_scores, valid_mask, k_per_sample = select_adaptive_k(
                scores,
                threshold=getattr(self.cfg.scorer, "adaptive_k_threshold", 0.9),
                min_k=getattr(self.cfg.scorer, "adaptive_k_min", 8),
                max_k=getattr(self.cfg.scorer, "adaptive_k_max", None),
                # sharpening temperature, see select_adaptive_k
                temperature=getattr(self.cfg.scorer, "adaptive_k_temperature", 1.0),
            )
            if not self.training:
                topk_idx = self._eval_override_indices(topk_idx, teacher_att, scores.shape[1])
            selected = DinoV2Encoder.gather_tokens(patch_tokens, topk_idx)      # (B, max_k, D)

            gate = torch.gather(self.build_mask(scores), 1, topk_idx)           # (B, max_k)
            if gate_ones:
                gate = torch.ones_like(gate)

            if use_global_context:
                selected = torch.cat([selected, global_token], dim=1)          # (B, max_k+1, D)
                global_valid = valid_mask.new_ones(valid_mask.shape[0], 1)
                valid_mask = torch.cat([valid_mask, global_valid], dim=1)
                gate = torch.cat([gate, gate.new_ones(gate.shape[0], 1)], dim=1)

            pooled = (self.aggregation(selected, key_padding_mask=~valid_mask, soft_mask=gate)
                      if self._mask_as_bias() else
                      self.aggregation(selected * gate.unsqueeze(-1), key_padding_mask=~valid_mask))
            avg_k_used = k_per_sample.float().mean().item()
        elif not self.training and getattr(self.cfg.scorer, "eval_top_k_per_camera", None):
            assert self._mask_as_bias(), "eval_top_k_per_camera supports the log-bias gate only"
            kpc = [int(k) for k in self.cfg.scorer["eval_top_k_per_camera"]]
            R, N = scores.shape
            cam = (torch.arange(R, device=scores.device) % int(self.num_views)) % len(kpc)
            k_row = torch.tensor(kpc, device=scores.device)[cam].clamp(1, N)            # (R,)
            kmax = int(k_row.max())
            topk_idx = torch.topk(scores, kmax, dim=1, largest=True, sorted=True).indices
            topk_idx = self._eval_override_indices(topk_idx, teacher_att, N)
            valid_mask = torch.arange(kmax, device=scores.device).unsqueeze(0) < k_row.unsqueeze(1)
            selected = DinoV2Encoder.gather_tokens(patch_tokens, topk_idx)
            gate = torch.gather(self.build_mask(scores), 1, topk_idx)
            if gate_ones:
                gate = torch.ones_like(gate)
            if use_global_context:
                selected = torch.cat([selected, global_token], dim=1)
                valid_mask = torch.cat([valid_mask, valid_mask.new_ones(R, 1)], dim=1)
                gate = torch.cat([gate, gate.new_ones(R, 1)], dim=1)
            pooled = self.aggregation(selected, key_padding_mask=~valid_mask, soft_mask=gate)
            avg_k_used = k_row.float().mean().item()
        else:
            topk_idx, topk_scores = select_top_k(scores, self.top_k)  # (B, k) each
            if not self.training:
                topk_idx = self._eval_override_indices(topk_idx, teacher_att, scores.shape[1])
            selected = DinoV2Encoder.gather_tokens(patch_tokens, topk_idx)      # (B, k, D)

            gate = torch.gather(self.build_mask(scores), 1, topk_idx)           # (B, k)
            if gate_ones:
                gate = torch.ones_like(gate)

            if use_global_context:
                selected = torch.cat([selected, global_token], dim=1)          # (B, k+1, D)
                gate = torch.cat([gate, gate.new_ones(gate.shape[0], 1)], dim=1)

            pooled = (self.aggregation(selected, soft_mask=gate)
                      if self._mask_as_bias() else
                      self.aggregation(selected * gate.unsqueeze(-1)))          # (B, 1, D)
            avg_k_used = float(self.top_k)

        return self.obs_proj(pooled), avg_k_used

    def encode_goal(self, goal_image: torch.Tensor) -> torch.Tensor | None:
        """goal_image: (B, C, H, W) or (B, Vg, C, H, W). each goal view becomes its own token"""
        if not self.goal_conditioning:
            return None
        if goal_image.dim() == 5:
            B, Vg = goal_image.shape[:2]
            flat = goal_image.reshape(B * Vg, *goal_image.shape[2:])
            patch_tokens = self.dinov2.forward_patch_tokens(flat)        # (B*Vg, num_patches, D)
            pooled = self.aggregation(patch_tokens)                      # (B*Vg, m, D)
            return self.goal_proj(pooled).reshape(B, Vg * self.num_agg_queries, -1)
        patch_tokens = self.dinov2.forward_patch_tokens(goal_image)     # (B, num_patches, D)
        pooled = self.aggregation(patch_tokens)                          # (B, 1, D)
        return self.goal_proj(pooled)

    def _compute_loss_pool_only(self, batch, obs_image: torch.Tensor, B: int, V: int):
        if self.in_warmup:
            raise RuntimeError("scorer.enabled=false has no stage-1 objective; "
                               "set training.skip_warmup_updates: true")
        obs_token, avg_k_used = self._pool_all_patches(obs_image)
        obs_token = obs_token.reshape(B, V * self.num_agg_queries, obs_token.shape[-1])
        goal_token = self.encode_goal(batch.get("goal_image"))

        clean_actions = batch["action_chunk"]                                  # (B, H, action_dim)
        Ba, device = clean_actions.shape[0], clean_actions.device
        timesteps = torch.randint(0, self.scheduler.num_train_timesteps, (Ba,), device=device, dtype=torch.long)
        noise = torch.randn_like(clean_actions)
        noisy_actions = self.scheduler.add_noise(clean_actions, noise, timesteps)
        action_tokens = self.action_embed(noisy_actions, timesteps)
        action_tokens_out = self.policy_transformer(obs_token, goal_token, action_tokens)
        pred_noise = self.noise_head(action_tokens_out)
        bc_loss = torch.nn.functional.mse_loss(pred_noise, noise)

        zero = bc_loss.detach().new_zeros(())
        loss_dict = {"total": bc_loss.detach(), "bc_loss": bc_loss.detach(),
                     "mask_distill_loss": zero, "score_distill_loss": zero, "sparsity_loss": zero,
                     "bimodality_loss": zero, "consistency_loss": zero, "score_l2": zero,
                     "avg_k_used": torch.tensor(avg_k_used)}
        return bc_loss, loss_dict

    def compute_loss(self, batch) -> torch.Tensor:

        obs_image, B, V = self._flatten_views(batch["obs_image"])
        if not self.scorer_enabled:
            return self._compute_loss_pool_only(batch, obs_image, B, V)

        # validation runs in eval mode but still needs the distillation target
        scores, mask_logits, dinov2_attention = self.score_patches(obs_image, need_attention=True)

        mask_distill_loss = torch.nn.functional.kl_div(
            torch.nn.functional.log_softmax(mask_logits, dim=1),
            dinov2_attention,
            reduction="batchmean",
        )
        score_distill_loss = torch.nn.functional.kl_div(
            torch.nn.functional.log_softmax(scores, dim=1),
            dinov2_attention,
            reduction="batchmean",
        )

        # ---- L_sparsity and L_consistency, both on M_s ----
        tau = self.current_temperature()
        mask_soft = self.build_mask(scores, tau)                 # (B*V, N) in [0,1]
        # mask at the final tau, for logging only
        with torch.no_grad():
            mask_final = self.build_mask(
                scores.detach(),
                float(getattr(self.cfg.scorer, "mask_temperature_final", tau)),
            )

        sparsity_weight = float(getattr(self.cfg.scorer, "sparsity_weight", 0.0))
        consistency_weight = float(getattr(self.cfg.scorer, "consistency_weight", 0.0))

        sparsity_loss = mask_sparsity_loss(mask_soft, self.sparsity_target())
        bimodality_loss = mask_bimodality_loss(mask_soft)
        bimodality_weight = float(getattr(self.cfg.scorer, "bimodality_weight", 0.0))
        obs_horizon = int(getattr(self.cfg.data, "obs_horizon", 1))
        num_cameras = max(1, V // max(1, obs_horizon))
        consistency_loss = (
            mask_consistency_loss(mask_soft, B, obs_horizon, num_cameras)
            if obs_horizon * num_cameras == V
            else mask_soft.new_zeros(())
        )

        lambda_d = self.current_distill_weight()
        mask_distill_weight = float(getattr(self.cfg.scorer, "mask_distill_weight", 0.5))
        # second part of L_distill (aux logits S'): 0.5 x the first part, same schedule
        lambda_m = mask_distill_weight * (lambda_d / max(
            float(getattr(self.cfg.scorer, "distill_weight", 1.0)), 1e-8))

        regulariser = (
            lambda_d * score_distill_loss
            + lambda_m * mask_distill_loss
            + sparsity_weight * sparsity_loss
            + bimodality_weight * bimodality_loss
            + consistency_weight * consistency_loss
        )

        # optional L2 penalty on the raw scores (scorer.score_l2_weight, default 0)
        score_l2_weight = float(getattr(self.cfg.scorer, "score_l2_weight", 0.0))
        score_l2 = scores.pow(2).mean()
        if score_l2_weight > 0:
            regulariser = regulariser + score_l2_weight * score_l2

        # ---- stage 1: distillation only ----
        warmup_distill_only = getattr(self.cfg.scorer, "warmup_distill_only", True)
        if self.in_warmup and warmup_distill_only:
            if getattr(self.cfg.scorer, "warmup_strict", True):
                regulariser = lambda_d * score_distill_loss + lambda_m * mask_distill_loss
            bc_loss = scores.new_zeros(())
            total_loss = regulariser
            avg_k_used = mask_soft.sum(dim=1).mean().item()
        else:
            obs_token, avg_k_used = self._encode_obs_from_scores(obs_image, scores)
            obs_token = obs_token.reshape(B, V * self.num_agg_queries, obs_token.shape[-1])
            goal_token = self.encode_goal(batch.get("goal_image"))

            clean_actions = batch["action_chunk"]  # (B, H, action_dim)
            Ba = clean_actions.shape[0]
            device = clean_actions.device

            timesteps = torch.randint(
                0, self.scheduler.num_train_timesteps, (Ba,), device=device, dtype=torch.long
            )
            noise = torch.randn_like(clean_actions)
            noisy_actions = self.scheduler.add_noise(clean_actions, noise, timesteps)

            action_tokens = self.action_embed(noisy_actions, timesteps)          # (B, H, D)
            action_tokens_out = self.policy_transformer(obs_token, goal_token, action_tokens)
            pred_noise = self.noise_head(action_tokens_out)                       # (B, H, action_dim)

            bc_loss = torch.nn.functional.mse_loss(pred_noise, noise)
            total_loss = bc_loss + regulariser

        # for logging
        loss_dict = {
            "total": total_loss.detach(),
            "bc_loss": bc_loss.detach(),
            "mask_distill_loss": mask_distill_loss.detach(),
            "score_distill_loss": score_distill_loss.detach(),
            "sparsity_loss": sparsity_loss.detach(),
            "bimodality_loss": bimodality_loss.detach(),
            "mask_bias": self.scorer.mask_bias.detach().squeeze(),
            "consistency_loss": consistency_loss.detach(),
            "score_l2": score_l2.detach(),
            "mask_mean": mask_soft.detach().mean(),
            "mask_frac_mid": ((mask_soft.detach() > 0.1) & (mask_soft.detach() < 0.9)).float().mean(),
            "tau": torch.tensor(tau),
            "score_std": scores.detach().std(dim=1).mean(),
            "mask_mean_at_tau_final": mask_final.mean(),
            "mask_frac_mid_at_tau_final": ((mask_final > 0.1) & (mask_final < 0.9)).float().mean(),
            "lambda_distill": torch.tensor(lambda_d),
            "avg_k_used": torch.tensor(avg_k_used),
        }
        return total_loss, loss_dict

    @torch.no_grad()
    def predict_action_chunk(self, obs_image: torch.Tensor, goal_image: torch.Tensor,
                              num_inference_steps: int | None = None) -> torch.Tensor:

        self.eval()
        obs_token = self.encode_obs(obs_image)
        goal_token = self.encode_goal(goal_image)

        B = obs_image.shape[0]
        device = obs_image.device
        H = self.cfg.data.action_horizon
        action_dim = self.cfg.data.action_dim

        sample = torch.randn(B, H, action_dim, device=device)

        num_train = self.scheduler.num_train_timesteps
        n_infer = num_inference_steps or self.cfg.diffusion.num_inference_steps
        # unique() drops repeats when n_infer is close to num_train
        step_indices = torch.linspace(num_train - 1, 0, n_infer, device=device).long().unique(sorted=True).flip(0)

        for i, t in enumerate(step_indices):
            t_batch = torch.full((B,), t.item(), device=device, dtype=torch.long)
            action_tokens = self.action_embed(sample, t_batch)
            action_tokens_out = self.policy_transformer(obs_token, goal_token, action_tokens)
            pred_noise = self.noise_head(action_tokens_out)
            # prev_timestep is the next entry of this (strided) schedule, not t-1
            prev_t = step_indices[i + 1].item() if i + 1 < len(step_indices) else -1
            sample = self.scheduler.step(pred_noise, t.item(), sample, prev_timestep=prev_t)

        return sample