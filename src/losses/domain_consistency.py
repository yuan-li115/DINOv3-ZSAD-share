import torch
import torch.nn.functional as F


def _resize_binary_mask(mask, size):
    return (
        F.interpolate(
            mask.float(),
            size=size,
            mode="nearest",
        )
        > 0.5
    ).long()


def balanced_competition_consistency(
    reference_logits,
    perturbed_logits,
    mask,
):
    """
    Balanced L1 consistency between normal/anomaly prototype
    competition probabilities from the original and style-randomized
    feature streams.

    The reference branch is detached so this regularizer teaches the
    perturbed branch to preserve the supervised original decision.
    Normal and anomaly pixels are averaged separately to avoid the
    normal background dominating the loss.
    """
    if reference_logits.shape != perturbed_logits.shape:
        raise ValueError(
            "Logit shape mismatch: "
            f"{tuple(reference_logits.shape)} vs "
            f"{tuple(perturbed_logits.shape)}"
        )

    target = _resize_binary_mask(
        mask,
        reference_logits.shape[-2:],
    ).squeeze(1)

    ref_prob = torch.softmax(
        reference_logits.detach().float(),
        dim=1,
    )
    pert_prob = torch.softmax(
        perturbed_logits.float(),
        dim=1,
    )

    loss_map = (
        pert_prob - ref_prob
    ).abs().mean(dim=1)

    normal = target == 0
    anomaly = target == 1

    parts = []
    if normal.any():
        parts.append(loss_map[normal].mean())
    if anomaly.any():
        parts.append(loss_map[anomaly].mean())

    if not parts:
        return loss_map.mean()

    return torch.stack(parts).mean()
