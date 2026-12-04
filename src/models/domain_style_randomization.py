import torch
import torch.nn as nn


class FeatureStyleRandomization(nn.Module):
    """
    MixStyle-like feature-statistics randomization for BCHW features.

    The spatially normalized content of each sample is retained, while
    per-channel spatial mean/std are mixed with a randomly permuted
    sample from the same mini-batch. This module is training-only.
    """

    def __init__(
        self,
        p=0.5,
        alpha=0.3,
        eps=1e-6,
    ):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)

        if not (0.0 <= self.p <= 1.0):
            raise ValueError("p must be in [0, 1]")
        if self.alpha <= 0:
            raise ValueError("alpha must be > 0")

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                f"Expected BCHW feature map, got {tuple(x.shape)}"
            )

        if (not self.training) or x.shape[0] < 2:
            return x, False

        if torch.rand((), device=x.device).item() > self.p:
            return x, False

        dtype = x.dtype
        z = x.float()

        mu = z.mean(dim=(2, 3), keepdim=True)
        var = z.var(dim=(2, 3), keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()

        normalized = (z - mu) / sigma

        perm = torch.randperm(
            z.shape[0],
            device=z.device,
        )

        alpha_t = torch.tensor(
            self.alpha,
            device=z.device,
            dtype=torch.float32,
        )
        beta_dist = torch.distributions.Beta(
            alpha_t,
            alpha_t,
        )
        lam = beta_dist.sample(
            (z.shape[0], 1, 1, 1)
        )

        mu_mix = (
            lam * mu
            + (1.0 - lam) * mu[perm]
        )
        sigma_mix = (
            lam * sigma
            + (1.0 - lam) * sigma[perm]
        )

        mixed = (
            normalized * sigma_mix
            + mu_mix
        )

        return mixed.to(dtype=dtype), True
