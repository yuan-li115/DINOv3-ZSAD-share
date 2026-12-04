import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


class T0HierarchicalDINO(nn.Module):

    def __init__(
        self,
        model_path,
        layers=(6, 12, 18, 24),
        image_size=448,
        fusion_dim=256,
    ):
        super().__init__()

        self.layers = tuple(layers)
        self.image_size = image_size
        self.fusion_dim = fusion_dim

        # ====================================================
        # Frozen DINOv3
        # ====================================================

        self.backbone = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
        )

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.backbone.eval()

        hidden_dim = int(
            self.backbone.config.hidden_size
        )

        patch_size = (
            self.backbone.config.patch_size
        )

        if isinstance(
            patch_size,
            (tuple, list),
        ):
            patch_size = patch_size[0]

        self.patch_size = int(
            patch_size
        )

        self.grid_size = (
            image_size
            // self.patch_size
        )

        self.num_patches = (
            self.grid_size
            * self.grid_size
        )

        # ====================================================
        # Layer alignment projections
        #
        # These are NOT anomaly adapters.
        # Their only purpose is to map different DINO depths
        # into a common feature space before fusion.
        # ====================================================

        self.projections = nn.ModuleDict()

        for layer in self.layers:

            self.projections[
                str(layer)
            ] = nn.Sequential(

                nn.Conv2d(
                    hidden_dim,
                    fusion_dim,
                    kernel_size=1,
                    bias=True,
                ),

                nn.GELU(),
            )

        # ====================================================
        # Learnable hierarchical weights
        #
        # Softmax guarantees:
        #
        # sum_l w_l = 1
        #
        # All layers initialized equally.
        # ====================================================

        self.layer_logits = nn.Parameter(
            torch.zeros(
                len(self.layers)
            )
        )

        # ====================================================
        # Pixel anomaly head
        # ====================================================

        self.head = nn.Conv2d(
            fusion_dim,
            1,
            kernel_size=1,
            bias=True,
        )

    # ========================================================
    # Keep DINO frozen even when model.train() is called
    # ========================================================

    def train(self, mode=True):

        super().train(mode)

        self.backbone.eval()

        return self

    # ========================================================
    # Token -> spatial feature
    # ========================================================

    def tokens_to_feature(
        self,
        tokens,
    ):

        """
        Use the final N patch tokens.

        This avoids hard-coding the number of
        CLS/register tokens.
        """

        patch_tokens = tokens[
            :,
            -self.num_patches:,
            :
        ]

        B, N, C = patch_tokens.shape

        if N != self.num_patches:

            raise RuntimeError(
                f"Patch token mismatch: "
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

    # ========================================================
    # Frozen hierarchical DINO features
    # ========================================================

    def extract_features(
        self,
        x,
    ):

        with torch.no_grad():

            outputs = self.backbone(
                pixel_values=x,
                output_hidden_states=True,
                return_dict=True,
            )

        hidden_states = (
            outputs.hidden_states
        )

        if (
            len(hidden_states)
            <= max(self.layers)
        ):

            raise RuntimeError(
                f"hidden_states length="
                f"{len(hidden_states)}, "
                f"requested layers="
                f"{self.layers}"
            )

        features = {}

        for layer in self.layers:

            features[layer] = (
                self.tokens_to_feature(
                    hidden_states[layer]
                )
            )

        return features

    # ========================================================
    # Hierarchical fusion
    # ========================================================

    def fuse_features(
        self,
        features,
    ):

        weights = torch.softmax(
            self.layer_logits,
            dim=0,
        )

        fused = None

        projected = {}

        for idx, layer in enumerate(
            self.layers
        ):

            x = self.projections[
                str(layer)
            ](
                features[layer]
            )

            projected[layer] = x

            weighted = (
                weights[idx]
                * x
            )

            if fused is None:

                fused = weighted

            else:

                fused = (
                    fused
                    + weighted
                )

        return (
            fused,
            weights,
            projected,
        )

    # ========================================================
    # Forward
    # ========================================================

    def forward(
        self,
        x,
        return_aux=False,
    ):

        features = (
            self.extract_features(x)
        )

        (
            fused,
            weights,
            projected,
        ) = self.fuse_features(
            features
        )

        logits_low = self.head(
            fused
        )

        logits = F.interpolate(
            logits_low,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        if return_aux:

            return {
                "logits":
                    logits,

                "logits_low":
                    logits_low,

                "fused_feature":
                    fused,

                "layer_weights":
                    weights,

                "frozen_features":
                    features,

                "projected_features":
                    projected,
            }

        return logits

    # ========================================================
    # Utility
    # ========================================================

    def get_layer_weights(
        self,
    ):

        return torch.softmax(
            self.layer_logits.detach(),
            dim=0,
        )