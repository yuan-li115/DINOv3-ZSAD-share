import torch
import torch.nn.functional as F


def region_evidence_consistency_loss(
    base_feature,
    adapted_feature,
    masks,
    normal_threshold=0.05,
    core_threshold=0.50,
    support_threshold=0.25,
    eps=1e-6,
):
    """
    Reliable Region Evidence Consistency (RREC)

    ----------------------------------------------------------
    base_feature:
        Frozen DINOv3 feature
        [B, C, Hf, Wf]

    adapted_feature:
        LoRA-adapted feature
        [B, C, Hf, Wf]

    masks:
        binary anomaly GT
        [B, 1, H, W]

    ----------------------------------------------------------
    Main idea:

    1. Build a frozen per-image normal anchor.

    2. Define anomaly evidence:
           e_i = 1 - cos(z_i, p_N)

    3. Only regularize local pairs where:
           both patches are anomaly-support patches
           AND
           at least one patch is a reliable anomaly core.

    This encourages anomaly evidence to remain spatially
    coherent without smoothing normal background.
    """

    B, C, Hf, Wf = (
        adapted_feature.shape
    )

    # ========================================================
    # 1. Patch anomaly ratio
    # ========================================================

    binary_mask = (
        masks.float() > 0.5
    ).float()

    patch_ratio = F.adaptive_avg_pool2d(
        binary_mask,
        output_size=(
            Hf,
            Wf,
        ),
    )

    reliable_normal = (
        patch_ratio
        <= normal_threshold
    )

    core_anomaly = (
        patch_ratio
        >= core_threshold
    )

    support_anomaly = (
        patch_ratio
        >= support_threshold
    )

    # ========================================================
    # 2. Normalize features
    # ========================================================

    base_feature = F.normalize(
        base_feature.detach().float(),
        p=2,
        dim=1,
        eps=eps,
    )

    adapted_feature = F.normalize(
        adapted_feature.float(),
        p=2,
        dim=1,
        eps=eps,
    )

    # ========================================================
    # 3. Build frozen per-image normal anchor
    # ========================================================

    normal_weight = (
        reliable_normal.float()
    )

    normal_count = (
        normal_weight.sum(
            dim=(2, 3),
            keepdim=True,
        )
    )

    valid_anchor = (
        normal_count.flatten()
        > 0
    )

    anchor = (
        base_feature
        * normal_weight
    ).sum(
        dim=(2, 3),
        keepdim=True,
    )

    anchor = (
        anchor
        / normal_count.clamp_min(1.0)
    )

    anchor = F.normalize(
        anchor,
        p=2,
        dim=1,
        eps=eps,
    )

    # ========================================================
    # 4. Anomaly evidence
    #
    # low  = normal-like
    # high = anomaly-like
    # ========================================================

    similarity = (
        adapted_feature
        * anchor
    ).sum(
        dim=1,
        keepdim=True,
    )

    evidence = (
        1.0 - similarity
    )

    # ========================================================
    # Pair statistics
    # ========================================================

    total_loss = (
        adapted_feature.sum()
        * 0.0
    )

    total_weight = (
        adapted_feature.sum()
        * 0.0
    )

    total_pairs = 0

    # ========================================================
    # Helper for one spatial direction
    # ========================================================

    def accumulate_pairs(
        e1,
        e2,
        ratio1,
        ratio2,
        support1,
        support2,
        core1,
        core2,
        valid_image_mask,
    ):

        nonlocal total_loss
        nonlocal total_weight
        nonlocal total_pairs

        # Both belong to support anomaly region
        pair_support = (
            support1
            & support2
        )

        # At least one is reliable anomaly core
        pair_core = (
            core1
            | core2
        )

        pair_mask = (
            pair_support
            & pair_core
        ).float()

        # Remove images without valid normal anchor
        valid = (
            valid_image_mask
            .view(
                B,
                1,
                1,
                1,
            )
            .float()
        )

        pair_mask = (
            pair_mask
            * valid
        )

        # Confidence weight
        confidence = torch.minimum(
            ratio1,
            ratio2,
        )

        pair_weight = (
            pair_mask
            * confidence.detach()
        )

        # Smooth-L1 is more stable than plain L1
        difference = F.smooth_l1_loss(
            e1,
            e2,
            reduction="none",
            beta=0.1,
        )

        total_loss = (
            total_loss
            + (
                difference
                * pair_weight
            ).sum()
        )

        total_weight = (
            total_weight
            + pair_weight.sum()
        )

        total_pairs += int(
            pair_mask.sum()
            .detach()
            .item()
        )

    # ========================================================
    # 5. Horizontal neighbours
    # ========================================================

    accumulate_pairs(
        evidence[:, :, :, :-1],
        evidence[:, :, :, 1:],

        patch_ratio[:, :, :, :-1],
        patch_ratio[:, :, :, 1:],

        support_anomaly[:, :, :, :-1],
        support_anomaly[:, :, :, 1:],

        core_anomaly[:, :, :, :-1],
        core_anomaly[:, :, :, 1:],

        valid_anchor,
    )

    # ========================================================
    # 6. Vertical neighbours
    # ========================================================

    accumulate_pairs(
        evidence[:, :, :-1, :],
        evidence[:, :, 1:, :],

        patch_ratio[:, :, :-1, :],
        patch_ratio[:, :, 1:, :],

        support_anomaly[:, :, :-1, :],
        support_anomaly[:, :, 1:, :],

        core_anomaly[:, :, :-1, :],
        core_anomaly[:, :, 1:, :],

        valid_anchor,
    )

    # ========================================================
    # 7. Down-right diagonal
    # ========================================================

    accumulate_pairs(
        evidence[:, :, :-1, :-1],
        evidence[:, :, 1:, 1:],

        patch_ratio[:, :, :-1, :-1],
        patch_ratio[:, :, 1:, 1:],

        support_anomaly[:, :, :-1, :-1],
        support_anomaly[:, :, 1:, 1:],

        core_anomaly[:, :, :-1, :-1],
        core_anomaly[:, :, 1:, 1:],

        valid_anchor,
    )

    # ========================================================
    # 8. Down-left diagonal
    # ========================================================

    accumulate_pairs(
        evidence[:, :, :-1, 1:],
        evidence[:, :, 1:, :-1],

        patch_ratio[:, :, :-1, 1:],
        patch_ratio[:, :, 1:, :-1],

        support_anomaly[:, :, :-1, 1:],
        support_anomaly[:, :, 1:, :-1],

        core_anomaly[:, :, :-1, 1:],
        core_anomaly[:, :, 1:, :-1],

        valid_anchor,
    )

    # ========================================================
    # 9. Final loss
    # ========================================================

    if total_pairs > 0:

        loss = (
            total_loss
            / total_weight.clamp_min(
                eps
            )
        )

    else:

        loss = (
            adapted_feature.sum()
            * 0.0
        )

    # ========================================================
    # Diagnostic statistics
    # ========================================================

    with torch.no_grad():

        core_count = int(
            core_anomaly.sum().item()
        )

        support_count = int(
            support_anomaly.sum().item()
        )

        if core_count > 0:

            mean_core_evidence = (
                evidence[
                    core_anomaly
                ]
                .mean()
                .item()
            )

        else:

            mean_core_evidence = 0.0

    info = {
        "region_loss":
            loss.detach(),

        "pair_count":
            total_pairs,

        "core_count":
            core_count,

        "support_count":
            support_count,

        "mean_core_evidence":
            mean_core_evidence,
    }

    return (
        loss,
        info,
    )