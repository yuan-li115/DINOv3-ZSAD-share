import torch
import torch.nn as nn

from transformers import AutoModel

from peft import (
    LoraConfig,
    get_peft_model,
)


class LoRADINOv3(nn.Module):

    def __init__(
        self,
        model_path,
        rank=8,
        lora_alpha=16,
    ):

        super().__init__()

        base = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
        )

        # ----------------------------------------------------
        # Freeze original DINOv3 parameters
        # ----------------------------------------------------

        for p in base.parameters():
            p.requires_grad = False

        self.hidden_size = (
            base.config.hidden_size
        )

        self.patch_size = (
            base.config.patch_size
        )

        self.num_register_tokens = getattr(
            base.config,
            "num_register_tokens",
            0,
        )

        # ----------------------------------------------------
        # LoRA
        # ----------------------------------------------------

        lora_config = LoraConfig(
            r=rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=[
                "q_proj",
                "v_proj",
            ],
        )

        self.model = get_peft_model(
            base,
            lora_config,
        )

    # ========================================================
    # Convert tokens to 2D patch feature
    # ========================================================

    def _tokens_to_feature(
        self,
        tokens,
        x,
    ):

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

        assert (
            N == H * W
        ), (
            f"Patch token number mismatch: "
            f"N={N}, H*W={H*W}"
        )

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

    # ========================================================
    # Adapted feature: LoRA ON
    # ========================================================

    def forward(
        self,
        x,
    ):

        outputs = self.model(
            pixel_values=x
        )

        return self._tokens_to_feature(
            outputs.last_hidden_state,
            x,
        )

    # ========================================================
    # Frozen original DINOv3 feature: LoRA OFF
    #
    # Used only as stable normal reference.
    # No gradient.
    # ========================================================

    @torch.no_grad()
    def forward_base(
        self,
        x,
    ):

        was_training = (
            self.model.training
        )

        # Stable reference
        self.model.eval()

        with self.model.disable_adapter():

            outputs = self.model(
                pixel_values=x
            )

        feature = (
            self._tokens_to_feature(
                outputs.last_hidden_state,
                x,
            )
        )

        if was_training:
            self.model.train()

        return feature