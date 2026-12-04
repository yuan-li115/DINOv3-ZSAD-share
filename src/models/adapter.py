import torch
import torch.nn as nn


class ResidualBottleneckAdapter(nn.Module):

    def __init__(
        self,
        dim=1024,
        bottleneck_dim=64,
    ):

        super().__init__()

        self.down = nn.Conv2d(
            dim,
            bottleneck_dim,
            kernel_size=1,
            bias=True,
        )

        self.act = nn.GELU()

        self.up = nn.Conv2d(
            bottleneck_dim,
            dim,
            kernel_size=1,
            bias=True,
        )

        # ----------------------------------------------------
        # Zero initialization
        #
        # Initial Adapter output = 0
        # Therefore:
        #
        # F' = F + Adapter(F) = F
        #
        # A1 starts from exactly the original DINO feature.
        # ----------------------------------------------------

        nn.init.zeros_(
            self.up.weight
        )

        nn.init.zeros_(
            self.up.bias
        )


    def forward(self, x):

        residual = self.down(
            x
        )

        residual = self.act(
            residual
        )

        residual = self.up(
            residual
        )

        return (
            x + residual
        )