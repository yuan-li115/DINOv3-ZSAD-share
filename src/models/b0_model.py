import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


class FrozenDINOv3(nn.Module):

    def __init__(
        self,
        model_path,
    ):

        super().__init__()

        self.model = (
            AutoModel.from_pretrained(
                model_path,
                local_files_only=True,
            )
        )

        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad = False

        self.hidden_size = (
            self.model.config.hidden_size
        )

        self.patch_size = (
            self.model.config.patch_size
        )

        self.num_register_tokens = (
            self.model.config.num_register_tokens
        )


    @torch.no_grad()
    def forward(self, x):

        outputs = self.model(
            pixel_values=x
        )

        tokens = (
            outputs.last_hidden_state
        )

        prefix = (
            1
            + self.num_register_tokens
        )

        patch_tokens = (
            tokens[:, prefix:, :]
        )

        B, N, C = patch_tokens.shape

        H = (
            x.shape[-2]
            // self.patch_size
        )

        W = (
            x.shape[-1]
            // self.patch_size
        )

        assert N == H * W

        feature = (
            patch_tokens
            .reshape(
                B,
                H,
                W,
                C,
            )
            .permute(
                0,
                3,
                1,
                2,
            )
            .contiguous()
        )

        return feature


class LinearAnomalyHead(nn.Module):

    def __init__(
        self,
        in_channels=1024,
    ):

        super().__init__()

        self.head = nn.Conv2d(
            in_channels,
            1,
            kernel_size=1,
        )


    def forward(
        self,
        feature,
        output_size,
    ):

        logits = self.head(
            feature
        )

        logits = F.interpolate(
            logits,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )

        return logits


class B0Model(nn.Module):

    def __init__(
        self,
        model_path,
    ):

        super().__init__()

        self.backbone = FrozenDINOv3(
            model_path
        )

        self.head = LinearAnomalyHead(
            self.backbone.hidden_size
        )


    def forward(self, x):

        # backbone is frozen
        feature = self.backbone(x)

        logits = self.head(
            feature,
            output_size=x.shape[-2:],
        )

        return logits