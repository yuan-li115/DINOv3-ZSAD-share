import torch.nn as nn

from src.models.b0_model import (
    FrozenDINOv3,
    LinearAnomalyHead,
)

from src.models.adapter import (
    ResidualBottleneckAdapter,
)


class A2Model(nn.Module):

    def __init__(
        self,
        model_path,
        adapter_dim=64,
    ):

        super().__init__()

        self.backbone = FrozenDINOv3(
            model_path
        )

        self.adapter = (
            ResidualBottleneckAdapter(
                dim=self.backbone.hidden_size,
                bottleneck_dim=adapter_dim,
            )
        )

        self.head = (
            LinearAnomalyHead(
                self.backbone.hidden_size
            )
        )


    def forward(
        self,
        x,
        return_features=False,
    ):

        # frozen DINO representation
        base_feature = self.backbone(
            x
        )

        # adapted representation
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