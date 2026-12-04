import torch
import torch.nn as nn


class ResidualBottleneckAdapter(nn.Module):

    def __init__(
        self,
        dim=1024,
        bottleneck_dim=64,
        dropout=0.0,
    ):
        super().__init__()

        self.dim = dim
        self.bottleneck_dim = bottleneck_dim

        self.down = nn.Linear(
            dim,
            bottleneck_dim,
        )

        self.act = nn.GELU()

        self.dropout = nn.Dropout(
            dropout
        )

        self.up = nn.Linear(
            bottleneck_dim,
            dim,
        )

        # Zero initialization:
        # Initially, the adapter behaves as identity mapping.
        nn.init.zeros_(
            self.up.weight
        )

        nn.init.zeros_(
            self.up.bias
        )

    def forward(self, x):

        # BCHW feature map
        if x.ndim == 4:

            if x.shape[1] != self.dim:
                raise ValueError(
                    f"Expected {self.dim} channels, "
                    f"got {x.shape[1]}"
                )

            residual = x.permute(
                0, 2, 3, 1
            )

            residual = self.down(
                residual
            )

            residual = self.act(
                residual
            )

            residual = self.dropout(
                residual
            )

            residual = self.up(
                residual
            )

            residual = residual.permute(
                0, 3, 1, 2
            )

            return x + residual

        # BNC or NC token features
        elif x.ndim in (2, 3):

            if x.shape[-1] != self.dim:
                raise ValueError(
                    f"Expected feature dimension "
                    f"{self.dim}, got {x.shape[-1]}"
                )

            residual = self.down(x)

            residual = self.act(
                residual
            )

            residual = self.dropout(
                residual
            )

            residual = self.up(
                residual
            )

            return x + residual

        else:

            raise ValueError(
                f"Unsupported input shape: {x.shape}"
            )
