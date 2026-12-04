import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


class MultiLayerDINOProbe(nn.Module):

    def __init__(
        self,
        model_path,
        layers=(6, 12, 18, 24),
        image_size=448,
    ):
        super().__init__()

        self.layers = tuple(layers)
        self.image_size = image_size

        # --------------------------------------------------
        # Frozen DINOv3
        # --------------------------------------------------

        self.backbone = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
        )

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.backbone.eval()

        hidden_dim = self.backbone.config.hidden_size

        patch_size = self.backbone.config.patch_size

        if isinstance(
            patch_size,
            (tuple, list)
        ):
            patch_size = patch_size[0]

        self.patch_size = int(patch_size)

        self.grid_size = (
            image_size // self.patch_size
        )

        self.num_patches = (
            self.grid_size
            * self.grid_size
        )

        # --------------------------------------------------
        # One independent linear head per layer
        # --------------------------------------------------

        self.heads = nn.ModuleDict()

        for layer in self.layers:

            self.heads[str(layer)] = nn.Conv2d(
                hidden_dim,
                1,
                kernel_size=1,
                bias=True,
            )

    def train(self, mode=True):

        super().train(mode)

        # Always freeze DINO behaviour
        self.backbone.eval()

        return self

    def tokens_to_feature(
        self,
        tokens,
    ):

        """
        Robustly take the LAST N patch tokens.

        This avoids manually assuming:
        CLS + 4 register tokens.
        """

        patch_tokens = tokens[
            :,
            -self.num_patches:,
            :
        ]

        B, N, C = patch_tokens.shape

        assert N == self.num_patches, (
            f"Unexpected number of patches: "
            f"{N} != {self.num_patches}"
        )

        feature = (
            patch_tokens
            .transpose(1, 2)
            .contiguous()
            .view(
                B,
                C,
                self.grid_size,
                self.grid_size,
            )
        )

        return feature

    def extract_features(
        self,
        x,
    ):

        # Frozen backbone:
        # no need to retain DINO gradients.

        with torch.no_grad():

            outputs = self.backbone(
                pixel_values=x,
                output_hidden_states=True,
                return_dict=True,
            )

        hidden_states = outputs.hidden_states

        # For a 24-block ViT this should normally be 25:
        # embedding + layers 1...24
        if len(hidden_states) <= max(self.layers):

            raise RuntimeError(
                f"hidden_states length "
                f"{len(hidden_states)} "
                f"is too small for "
                f"layers={self.layers}"
            )

        features = {}

        for layer in self.layers:

            features[layer] = (
                self.tokens_to_feature(
                    hidden_states[layer]
                )
            )

        return features

    def forward(
        self,
        x,
    ):

        features = self.extract_features(x)

        logits_dict = {}

        for layer in self.layers:

            logits = self.heads[
                str(layer)
            ](
                features[layer]
            )

            logits = F.interpolate(
                logits,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

            logits_dict[layer] = logits

        return logits_dict