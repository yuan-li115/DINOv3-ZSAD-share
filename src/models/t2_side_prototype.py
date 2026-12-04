import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.t0b_projection_free import (
    T0BProjectionFreeDINO,
)


class SideAnomalyBranch(nn.Module):
    """
    Lightweight task-specific side branch.

    Important design choice:
    it never overwrites the frozen DINO/T0-B feature used by the
    original anomaly head. Instead, it creates a separate feature
    stream for task-specific anomaly learning.
    """

    def __init__(
        self,
        dim=1024,
        bottleneck_dim=128,
        dropout=0.0,
    ):
        super().__init__()

        self.dim = int(dim)
        self.bottleneck_dim = int(bottleneck_dim)

        self.down = nn.Conv2d(
            self.dim,
            self.bottleneck_dim,
            kernel_size=1,
            bias=True,
        )

        self.depthwise = nn.Conv2d(
            self.bottleneck_dim,
            self.bottleneck_dim,
            kernel_size=3,
            padding=1,
            groups=self.bottleneck_dim,
            bias=True,
        )

        self.act = nn.GELU()
        self.dropout = nn.Dropout2d(dropout)

        self.up = nn.Conv2d(
            self.bottleneck_dim,
            self.dim,
            kernel_size=1,
            bias=True,
        )

        # Zero-init the output projection so the branch starts as identity.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        delta = self.down(x)
        delta = self.depthwise(delta)
        delta = self.act(delta)
        delta = self.dropout(delta)
        delta = self.up(delta)

        return x + delta


class T2SidePrototypeDINO(T0BProjectionFreeDINO):
    """
    Generalization-preserving side adaptation + multi-prototype
    normal/anomaly competition.

    Base path:
        frozen DINOv3 -> equal fusion -> frozen T0-B head

    Side path:
        fused feature -> side branch -> side residual head
                                   -> normal/anomaly prototype banks

    The base feature/head are never replaced by the side feature.
    The side path only contributes residual evidence at logit level.
    """

    def __init__(
        self,
        model_path,
        layers=(6, 12, 18, 24),
        image_size=448,
        side_dim=128,
        side_dropout=0.0,
        num_prototypes=4,
        prototype_agg_temp=0.10,
        prototype_ce_temp=0.07,
        prototype_logit_weight=1.0,
        residual_bound=2.0,
        residual_scale=0.25,
        use_prototypes=True,
    ):
        super().__init__(
            model_path=model_path,
            layers=layers,
            image_size=image_size,
            fusion_mode="equal",
        )

        self.side_dim = int(side_dim)
        self.side_dropout = float(side_dropout)
        self.num_prototypes = int(num_prototypes)
        self.prototype_agg_temp = float(prototype_agg_temp)
        self.prototype_ce_temp = float(prototype_ce_temp)
        self.prototype_logit_weight = float(prototype_logit_weight)
        self.residual_bound = float(residual_bound)
        self.residual_scale = float(residual_scale)
        self.use_prototypes = bool(use_prototypes)

        self.side_branch = SideAnomalyBranch(
            dim=self.hidden_dim,
            bottleneck_dim=self.side_dim,
            dropout=self.side_dropout,
        )

        # Side segmentation head. Zero init makes initial prediction
        # identical to T0-B before any optimization step.
        self.side_head = nn.Conv2d(
            self.hidden_dim,
            1,
            kernel_size=1,
            bias=True,
        )
        nn.init.zeros_(self.side_head.weight)
        nn.init.zeros_(self.side_head.bias)

        # Normal/anomaly banks are initialized identically so their
        # initial score difference is exactly zero. Prototype CE then
        # separates them during training.
        shared = torch.randn(
            self.num_prototypes,
            self.hidden_dim,
        )
        shared = F.normalize(
            shared,
            p=2,
            dim=1,
            eps=1e-6,
        )

        self.normal_prototypes = nn.Parameter(
            shared.clone()
        )
        self.anomaly_prototypes = nn.Parameter(
            shared.clone()
        )

        # T0-B anomaly head must remain frozen in this method.
        self.freeze_base_head()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def freeze_base_head(self):
        for p in self.head.parameters():
            p.requires_grad = False

    def trainable_side_parameters(self):
        params = []
        params.extend(self.side_branch.parameters())
        params.extend(self.side_head.parameters())

        if self.use_prototypes:
            params.extend([
                self.normal_prototypes,
                self.anomaly_prototypes,
            ])

        return params

    def normalized_prototypes(self):
        normal = F.normalize(
            self.normal_prototypes,
            p=2,
            dim=1,
            eps=1e-6,
        )
        anomaly = F.normalize(
            self.anomaly_prototypes,
            p=2,
            dim=1,
            eps=1e-6,
        )
        return normal, anomaly

    def _aggregate_bank_similarity(self, similarity):
        """
        Smooth max over K prototypes.
        similarity shape: [B, K, H, W] or [N, K]
        """
        t = max(
            self.prototype_agg_temp,
            1e-4,
        )

        if similarity.ndim == 4:
            return t * torch.logsumexp(
                similarity / t,
                dim=1,
            )

        if similarity.ndim == 2:
            return t * torch.logsumexp(
                similarity / t,
                dim=1,
            )

        raise ValueError(
            f"Unsupported similarity shape: {tuple(similarity.shape)}"
        )

    def prototype_scores_map(self, feature):
        """
        Args:
            feature: [B, C, H, W]

        Returns:
            normal_score: [B, H, W]
            anomaly_score: [B, H, W]
            class_logits: [B, 2, H, W]
            proto_margin: [B, 1, H, W]
        """
        z = F.normalize(
            feature.float(),
            p=2,
            dim=1,
            eps=1e-6,
        )

        normal_p, anomaly_p = (
            self.normalized_prototypes()
        )

        normal_sim = torch.einsum(
            "bchw,kc->bkhw",
            z,
            normal_p,
        )
        anomaly_sim = torch.einsum(
            "bchw,kc->bkhw",
            z,
            anomaly_p,
        )

        normal_score = (
            self._aggregate_bank_similarity(
                normal_sim
            )
        )
        anomaly_score = (
            self._aggregate_bank_similarity(
                anomaly_sim
            )
        )

        ce_temp = max(
            self.prototype_ce_temp,
            1e-4,
        )

        class_logits = torch.stack(
            [
                normal_score,
                anomaly_score,
            ],
            dim=1,
        ) / ce_temp

        proto_margin = (
            anomaly_score - normal_score
        ).unsqueeze(1)

        return (
            normal_score,
            anomaly_score,
            class_logits,
            proto_margin,
        )

    def prototype_scores_vectors(self, feature):
        """
        Args:
            feature: [N, C]
        Returns:
            class_logits: [N, 2]
        """
        z = F.normalize(
            feature.float(),
            p=2,
            dim=1,
            eps=1e-6,
        )

        normal_p, anomaly_p = (
            self.normalized_prototypes()
        )

        normal_sim = z @ normal_p.t()
        anomaly_sim = z @ anomaly_p.t()

        normal_score = (
            self._aggregate_bank_similarity(
                normal_sim
            )
        )
        anomaly_score = (
            self._aggregate_bank_similarity(
                anomaly_sim
            )
        )

        ce_temp = max(
            self.prototype_ce_temp,
            1e-4,
        )

        class_logits = torch.stack(
            [
                normal_score,
                anomaly_score,
            ],
            dim=1,
        ) / ce_temp

        return class_logits

    def forward(
        self,
        x,
        return_aux=False,
    ):
        features = self.extract_features(x)

        fused, weights = self.fuse_features(
            features
        )

        # ----------------------------------------------------
        # Frozen generic path (exact T0-B computation)
        # ----------------------------------------------------
        base_logits_low = self.head(fused)

        # ----------------------------------------------------
        # Separate task-specific side path
        # ----------------------------------------------------
        side_feature = self.side_branch(fused)
        side_logits_low = self.side_head(
            side_feature
        )

        if self.use_prototypes:
            (
                normal_score,
                anomaly_score,
                proto_class_logits,
                proto_margin,
            ) = self.prototype_scores_map(
                side_feature
            )

            proto_residual = (
                self.prototype_logit_weight
                * proto_margin
            )

        else:
            B, _, H, W = fused.shape
            normal_score = torch.zeros(
                B, H, W,
                device=fused.device,
                dtype=fused.dtype,
            )
            anomaly_score = torch.zeros_like(
                normal_score
            )
            proto_class_logits = torch.zeros(
                B, 2, H, W,
                device=fused.device,
                dtype=fused.dtype,
            )
            proto_margin = torch.zeros(
                B, 1, H, W,
                device=fused.device,
                dtype=fused.dtype,
            )
            proto_residual = torch.zeros_like(
                proto_margin
            )

        raw_residual = (
            side_logits_low
            + proto_residual
        )

        # Bounded prediction-level residual: the side path can refine
        # T0-B but cannot arbitrarily overwrite its logits.
        if self.residual_bound > 0:

            b = self.residual_bound

            bounded_residual_raw = (
                b
                * torch.tanh(
                    raw_residual / b
                )
            )

        else:

            bounded_residual_raw = (
                raw_residual
            )


        # ----------------------------------------------------
        # Generalization-preserving residual scaling
        # ----------------------------------------------------

        bounded_residual = (
            self.residual_scale
            * bounded_residual_raw
        )

        logits_low = (
            base_logits_low
            + bounded_residual
        )

        logits = F.interpolate(
            logits_low,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        if return_aux:
            return {
                "logits": logits,
                "logits_low": logits_low,
                "base_logits_low": base_logits_low,
                "side_logits_low": side_logits_low,
                "raw_residual": raw_residual,
                "bounded_residual": bounded_residual,
                "bounded_residual_raw":bounded_residual_raw,
                "residual_scale":self.residual_scale,
                "fused_feature": fused,
                "side_feature": side_feature,
                "normal_score": normal_score,
                "anomaly_score": anomaly_score,
                "proto_class_logits": proto_class_logits,
                "proto_margin": proto_margin,
                "layer_weights": weights,
                "features": features,
            }

        return logits
