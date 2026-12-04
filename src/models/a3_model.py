import torch.nn as nn

from src.models.b0_model import (
    FrozenDINOv3,
    LinearAnomalyHead,
)

from src.models.controlled_adapter import (
    ControlledResidualAdapter,
)


class A3Model(nn.Module):

    def __init__(
        self,
        model_path,
        adapter_dim=64,
        alpha=0.1,
    ):

        super().__init__()

        # ----------------------------------------------------
        # Frozen DINOv3 backbone
        # ----------------------------------------------------

        self.backbone = FrozenDINOv3(
            model_path
        )

        # ----------------------------------------------------
        # Controlled residual adapter
        #
        # F' = F + alpha * Adapter(F)
        # ----------------------------------------------------

        self.adapter = (
            ControlledResidualAdapter(
                dim=self.backbone.hidden_size,
                bottleneck_dim=adapter_dim,
                alpha=alpha,
            )
        )

        # ----------------------------------------------------
        # Same linear anomaly head as B0 / A1
        # ----------------------------------------------------

        self.head = LinearAnomalyHead(
            self.backbone.hidden_size
        )


    def forward(
        self,
        x,
        return_features=False,
    ):

        base_feature = self.backbone(
            x
        )

        adapted_feature = self.adapter(
            base_feature
        )

        logits = self.head(
            adapted_feature,
            output_size=x.shape[-2:],
        )

        if return_features:

            return (
                logits,
                base_feature,
                adapted_feature,
            )

        return logits