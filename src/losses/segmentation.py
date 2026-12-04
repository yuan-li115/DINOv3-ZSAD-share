import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(
        self,
        eps=1e-6,
    ):

        super().__init__()

        self.eps = eps


    def forward(
        self,
        logits,
        targets,
    ):

        probs = torch.sigmoid(
            logits
        )

        probs = probs.flatten(1)
        targets = targets.flatten(1)

        intersection = (
            probs * targets
        ).sum(dim=1)

        denominator = (
            probs.sum(dim=1)
            + targets.sum(dim=1)
        )

        dice = (
            2 * intersection
            + self.eps
        ) / (
            denominator
            + self.eps
        )

        return (
            1 - dice
        ).mean()


class SegmentationLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.bce = (
            nn.BCEWithLogitsLoss()
        )

        self.dice = DiceLoss()


    def forward(
        self,
        logits,
        masks,
    ):

        bce = self.bce(
            logits,
            masks,
        )

        dice = self.dice(
            logits,
            masks,
        )

        total = bce + dice

        return (
            total,
            {
                "bce": bce.item(),
                "dice": dice.item(),
            },
        )