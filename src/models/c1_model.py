import torch.nn as nn

from src.models.lora_dinov3 import (
    LoRADINOv3,
)

from src.models.b0_model import (
    LinearAnomalyHead,
)


class C1Model(nn.Module):

    def __init__(
        self,
        model_path,
        rank=8,
        lora_alpha=16,
    ):

        super().__init__()

        self.backbone = LoRADINOv3(
            model_path=model_path,
            rank=rank,
            lora_alpha=lora_alpha,
        )

        self.head = LinearAnomalyHead(
            self.backbone.hidden_size
        )

    def forward(
        self,
        x,
        return_features=False,
    ):

        # ----------------------------------------------------
        # Adapted feature: LoRA ON
        # ----------------------------------------------------

        adapted_feature = (
            self.backbone(
                x
            )
        )

        logits = self.head(
            adapted_feature,
            output_size=x.shape[-2:],
        )

        if not return_features:
            return logits

        # ----------------------------------------------------
        # Frozen reference feature:
        # same DINOv3, LoRA OFF
        # ----------------------------------------------------

        base_feature = (
            self.backbone.forward_base(
                x
            )
        )

        return (
            logits,
            base_feature,
            adapted_feature,
        )