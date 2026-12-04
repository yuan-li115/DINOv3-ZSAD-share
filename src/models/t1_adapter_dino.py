import torch
import torch.nn.functional as F

from src.models.t0b_projection_free import (
    T0BProjectionFreeDINO,
)

from src.models.residual_adapter import (
    ResidualBottleneckAdapter,
)


class T1AdapterDINO(T0BProjectionFreeDINO):
    """T1: frozen hierarchical DINOv3 + post-fusion residual adapter.

    The backbone, equal multi-layer fusion weights, and anomaly head are
    inherited from T0BProjectionFreeDINO.  The adapter is applied after
    feature fusion.  `adapter_scale` controls the strength of the learned
    adapter residual at evaluation time and does not add trainable parameters.

    adapter_scale=1.0: original T1 behavior.
    adapter_scale=0.0: bypass adapter and reproduce the T0-B feature path.
    """

    def __init__(
        self,
        model_path,
        layers=(6, 12, 18, 24),
        image_size=448,
        bottleneck_dim=64,
        adapter_dropout=0.0,
        adapter_scale=1.0,
    ):
        # T1 fixes hierarchical fusion to Equal Fusion.
        super().__init__(
            model_path=model_path,
            layers=layers,
            image_size=image_size,
            fusion_mode="equal",
        )

        self.bottleneck_dim = int(bottleneck_dim)
        self.adapter_dropout = float(adapter_dropout)

        self.adapter = ResidualBottleneckAdapter(
            dim=self.hidden_dim,
            bottleneck_dim=self.bottleneck_dim,
            dropout=self.adapter_dropout,
        )

        self.set_adapter_scale(adapter_scale)

    def set_adapter_scale(self, scale):
        """Set inference-time residual scale in [0, 1]."""
        scale = float(scale)
        if not 0.0 <= scale <= 1.0:
            raise ValueError(
                f"adapter_scale must be in [0, 1], got {scale}"
            )
        self.adapter_scale = scale

    def forward(self, x, return_aux=False):
        # 1. Frozen DINOv3 hierarchical features.
        features = self.extract_features(x)

        # 2. Fixed equal fusion inherited from T0-B Equal.
        fused, weights = self.fuse_features(features)

        # 3. Post-fusion residual adaptation.
        adapter_output = self.adapter(fused)
        raw_delta = adapter_output - fused
        if self.adapter_scale == 0.0:
            # Exact identity path: must match T0-B Equal.
            adapted = fused
        elif self.adapter_scale == 1.0:
            # Exact original T1 path; avoid subtract/add round-off.
            adapted = adapter_output
        else:
            adapted = fused + self.adapter_scale * raw_delta

        # 4. Frozen T0-B anomaly head.
        logits_low = self.head(adapted)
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
                "fused_feature": fused,
                "adapter_output": adapter_output,
                "adapted_feature": adapted,
                # Actual residual applied after scaling.
                "adapter_delta": self.adapter_scale * raw_delta,
                # Unscaled residual learned by the adapter.
                "adapter_delta_raw": raw_delta,
                "layer_weights": weights,
                "features": features,
                "adapter_scale": self.adapter_scale,
            }

        return logits

    def freeze_head(self):
        for p in self.head.parameters():
            p.requires_grad = False

    def unfreeze_head(self):
        for p in self.head.parameters():
            p.requires_grad = True

    def adapter_parameters(self):
        return list(self.adapter.parameters())
