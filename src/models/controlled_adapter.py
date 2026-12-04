import torch
import torch.nn as nn


class ControlledResidualAdapter(nn.Module):

    def __init__(
        self,
        dim=1024,
        bottleneck_dim=64,
        alpha=0.1,
    ):

        super().__init__()

        self.alpha = alpha

        self.down = nn.Conv2d(
            dim,
            bottleneck_dim,
            kernel_size=1,
        )

        self.act = nn.GELU()

        self.up = nn.Conv2d(
            bottleneck_dim,
            dim,
            kernel_size=1,
        )

        nn.init.zeros_(
            self.up.weight
        )

        nn.init.zeros_(
            self.up.bias
        )


    def forward(self, x):

        delta = self.down(x)

        delta = self.act(delta)

        delta = self.up(delta)

        return (
            x
            + self.alpha
            * delta
        )