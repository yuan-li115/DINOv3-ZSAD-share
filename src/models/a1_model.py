import torch.nn as nn

from src.models.b0_model import (
    FrozenDINOv3,
    LinearAnomalyHead,
)

from src.models.adapter import (
    ResidualBottleneckAdapter,
)


class A1Model(nn.Module):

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
                dim=(
                    self.backbone.hidden_size
                ),
                bottleneck_dim=(
                    adapter_dim
                ),
            )
        )

        self.head = (
            LinearAnomalyHead(
                self.backbone.hidden_size
            )
        )


    def forward(self, x):

        feature = self.backbone(
            x
        )

        feature = self.adapter(
            feature
        )

        logits = self.head(
            feature,
            output_size=x.shape[-2:],
        )

        return logits