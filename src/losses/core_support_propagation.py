import torch
import torch.nn.functional as F


def core_support_propagation_loss(
    base_feature,
    adapted_feature,
    masks,
    normal_threshold=0.05,
    core_threshold=0.50,
    support_threshold=0.25,
    evidence_margin=0.10,
    min_core_evidence=0.35,
    eps=1e-6,
):
    """
    Core-to-Support Evidence Propagation (CSEP)

    Core:
        patch anomaly ratio >= core_threshold

    Support:
        support_threshold <= ratio < core_threshold

    Only propagate:
        Core -> neighboring Support

    Core evidence is detached, so support cannot
    pull the reliable anomaly core downward.
    """

    B, C, Hf, Wf = adapted_feature.shape

    # ========================================================
    # 1. Patch-level anomaly ratio
    # ========================================================

    binary_mask = (
        masks.float() > 0.5
    ).float()

    patch_ratio = F.adaptive_avg_pool2d(
        binary_mask,
        output_size=(Hf, Wf),
    )

    reliable_normal = (
        patch_ratio <= normal_threshold
    )

    core_mask = (
        patch_ratio >= core_threshold
    )

    support_mask = (
        (patch_ratio >= support_threshold)
        &
        (patch_ratio < core_threshold)
    )

    # ========================================================
    # 2. Normalize feature
    # ========================================================

    base = F.normalize(
        base_feature.detach().float(),
        p=2,
        dim=1,
        eps=eps,
    )

    adapted = F.normalize(
        adapted_feature.float(),
        p=2,
        dim=1,
        eps=eps,
    )

    # ========================================================
    # 3. Frozen normal anchor
    # ========================================================

    normal_weight = reliable_normal.float()

    normal_count = normal_weight.sum(
        dim=(2, 3),
        keepdim=True,
    )

    valid_anchor = (
        normal_count.flatten() > 0
    )

    anchor = (
        base * normal_weight
    ).sum(
        dim=(2, 3),
        keepdim=True,
    )

    anchor = (
        anchor
        /
        normal_count.clamp_min(1.0)
    )

    anchor = F.normalize(
        anchor,
        p=2,
        dim=1,
        eps=eps,
    )

    # ========================================================
    # 4. Anomaly evidence
    # ========================================================

    similarity = (
        adapted * anchor
    ).sum(
        dim=1,
        keepdim=True,
    )

    evidence = (
        1.0 - similarity
    )

    # ========================================================
    # Statistics
    # ========================================================

    total_loss = (
        adapted_feature.sum() * 0.0
    )

    total_weight = (
        adapted_feature.sum() * 0.0
    )

    pair_count = 0
    active_pair_count = 0

    source_evidence_sum = 0.0
    target_evidence_sum = 0.0

    # ========================================================
    # One directed propagation
    # ========================================================

    def propagate(
        source_e,
        target_e,
        source_core,
        target_support,
        source_ratio,
        target_ratio,
    ):

        nonlocal total_loss
        nonlocal total_weight

        nonlocal pair_count
        nonlocal active_pair_count

        nonlocal source_evidence_sum
        nonlocal target_evidence_sum

        # --------------------------------------------
        # Only confident core may propagate
        # --------------------------------------------

        confident_core = (
            source_core
            &
            (
                source_e.detach()
                >= min_core_evidence
            )
        )

        pair_mask = (
            confident_core
            &
            target_support
        )

        valid = (
            valid_anchor
            .view(B, 1, 1, 1)
        )

        pair_mask = (
            pair_mask
            &
            valid
        )

        pair_mask_float = (
            pair_mask.float()
        )

        # No pair
        n_pairs = int(
            pair_mask.sum()
            .detach()
            .item()
        )

        if n_pairs == 0:
            return

        # --------------------------------------------
        # Confidence weighting
        #
        # Target patch anomaly ratio is used as
        # support reliability.
        # --------------------------------------------

        weight = (
            pair_mask_float
            *
            target_ratio.detach()
        )

        # --------------------------------------------
        # Core is DETACHED.
        #
        # Requirement:
        #
        # target >= core - margin
        # --------------------------------------------

        target_required = (
            source_e.detach()
            - evidence_margin
        )

        raw_loss = F.relu(
            target_required
            - target_e
        )

        total_loss = (
            total_loss
            +
            (
                raw_loss * weight
            ).sum()
        )

        total_weight = (
            total_weight
            +
            weight.sum()
        )

        pair_count += n_pairs

        active_pair_count += int(
            (
                (raw_loss > 0)
                &
                pair_mask
            )
            .sum()
            .detach()
            .item()
        )

        source_evidence_sum += float(
            source_e[
                pair_mask
            ]
            .detach()
            .sum()
            .item()
        )

        target_evidence_sum += float(
            target_e[
                pair_mask
            ]
            .detach()
            .sum()
            .item()
        )

    # ========================================================
    # 5. Horizontal pairs
    #
    # left -> right
    # right -> left
    # ========================================================

    propagate(
        evidence[:, :, :, :-1],
        evidence[:, :, :, 1:],

        core_mask[:, :, :, :-1],
        support_mask[:, :, :, 1:],

        patch_ratio[:, :, :, :-1],
        patch_ratio[:, :, :, 1:],
    )

    propagate(
        evidence[:, :, :, 1:],
        evidence[:, :, :, :-1],

        core_mask[:, :, :, 1:],
        support_mask[:, :, :, :-1],

        patch_ratio[:, :, :, 1:],
        patch_ratio[:, :, :, :-1],
    )

    # ========================================================
    # 6. Vertical pairs
    #
    # top -> bottom
    # bottom -> top
    # ========================================================

    propagate(
        evidence[:, :, :-1, :],
        evidence[:, :, 1:, :],

        core_mask[:, :, :-1, :],
        support_mask[:, :, 1:, :],

        patch_ratio[:, :, :-1, :],
        patch_ratio[:, :, 1:, :],
    )

    propagate(
        evidence[:, :, 1:, :],
        evidence[:, :, :-1, :],

        core_mask[:, :, 1:, :],
        support_mask[:, :, :-1, :],

        patch_ratio[:, :, 1:, :],
        patch_ratio[:, :, :-1, :],
    )

    # ========================================================
    # 7. Final loss
    # ========================================================

    if pair_count > 0:

        loss = (
            total_loss
            /
            total_weight.clamp_min(eps)
        )

        mean_source_evidence = (
            source_evidence_sum
            / pair_count
        )

        mean_target_evidence = (
            target_evidence_sum
            / pair_count
        )

    else:

        loss = (
            adapted_feature.sum() * 0.0
        )

        mean_source_evidence = 0.0
        mean_target_evidence = 0.0

    info = {
        "propagation_loss":
            loss.detach(),

        "pair_count":
            pair_count,

        "active_pair_count":
            active_pair_count,

        "mean_core_evidence":
            mean_source_evidence,

        "mean_support_evidence":
            mean_target_evidence,
    }

    return (
        loss,
        info,
    )