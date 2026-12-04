import torch
import torch.nn.functional as F


def normal_feature_keep_loss(
    base_feature,
    adapted_feature,
    masks,
    eps=1e-6,
):
    """
    base_feature:
        [B, C, Hf, Wf]

    adapted_feature:
        [B, C, Hf, Wf]

    masks:
        [B, 1, H, W]

    Only preserve normal-region features.
    """

    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    # --------------------------------------------------
    # 1. Build conservative anomaly mask
    # --------------------------------------------------

    anomaly_mask = F.adaptive_max_pool2d(
        (masks.float() > 0.5).float(),
        output_size=base_feature.shape[-2:],
    )

    normal_mask = 1.0 - anomaly_mask

    # --------------------------------------------------
    # 2. Normalize features
    # --------------------------------------------------

    base_norm = F.normalize(
        base_feature.detach().float(),
        p=2,
        dim=1,
        eps=eps,
    )

    adapted_norm = F.normalize(
        adapted_feature.float(),
        p=2,
        dim=1,
        eps=eps,
    )

    # --------------------------------------------------
    # 3. Cosine distance
    # --------------------------------------------------

    cosine_similarity = (
        base_norm * adapted_norm
    ).sum(
        dim=1,
        keepdim=True,
    )

    loss_map = (
        1.0 - cosine_similarity
    ).clamp_min(0.0)

    # --------------------------------------------------
    # 4. Normal-region preservation
    # --------------------------------------------------

    numerator = (
        loss_map * normal_mask
    ).sum()

    denominator = (
        normal_mask.sum().clamp_min(1.0)
    )

    loss = numerator / denominator

    return loss