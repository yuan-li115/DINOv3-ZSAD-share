import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


class T0BProjectionFreeDINO(nn.Module):

    def __init__(
        self,
        model_path,
        layers=(6, 12, 18, 24),
        image_size=448,
        fusion_mode="equal",
    ):
        super().__init__()

        assert fusion_mode in [
            "equal",
            "learned",
        ]

        self.layers = tuple(layers)

        self.image_size = image_size

        self.fusion_mode = fusion_mode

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

        self.hidden_dim = int(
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
        # Fusion weights
        # ====================================================

        if fusion_mode == "learned":

            self.layer_logits = nn.Parameter(
                torch.zeros(
                    len(self.layers)
                )
            )

        else:

            self.register_buffer(
                "equal_weights",

                torch.ones(
                    len(self.layers)
                )
                /
                len(self.layers),
            )

        # ====================================================
        # ONLY trainable anomaly head
        # ====================================================

        self.head = nn.Conv2d(
            self.hidden_dim,
            1,
            kernel_size=1,
            bias=True,
        )

    def train(
        self,
        mode=True,
    ):

        super().train(mode)

        # Always keep DINO frozen / eval
        self.backbone.eval()

        return self

    # ========================================================
    # Tokens -> map
    # ========================================================

    def tokens_to_feature(
        self,
        tokens,
    ):

        patch_tokens = tokens[
            :,
            -self.num_patches:,
            :
        ]

        B, N, C = (
            patch_tokens.shape
        )

        if N != self.num_patches:

            raise RuntimeError(
                f"Patch mismatch: "
                f"{N} != "
                f"{self.num_patches}"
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
    # Frozen features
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

        features = {}

        for layer in self.layers:

            f = self.tokens_to_feature(
                hidden_states[layer]
            )

            # ----------------------------------------------
            # Parameter-free channel normalization
            #
            # Avoid feature-scale differences across layers.
            # ----------------------------------------------

            f = F.normalize(
                f.float(),
                p=2,
                dim=1,
                eps=1e-6,
            )

            features[layer] = f

        return features

    # ========================================================
    # Layer weights
    # ========================================================

    def get_layer_weights(
        self,
    ):

        if (
            self.fusion_mode
            == "equal"
        ):

            return (
                self.equal_weights
            )

        return torch.softmax(
            self.layer_logits,
            dim=0,
        )

    # ========================================================
    # Fusion
    # ========================================================

    def fuse_features(
        self,
        features,
    ):

        weights = (
            self.get_layer_weights()
        )

        fused = None

        for idx, layer in enumerate(
            self.layers
        ):

            weighted = (
                weights[idx]
                * features[layer]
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
        ) = self.fuse_features(
            features
        )

        logits_low = (
            self.head(
                fused
            )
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

                "features":
                    features,
            }

        return logits