import math

import torch
import torch.nn.functional as F


def asymmetric_normal_anchor_loss(
    base_feature,
    adapted_feature,
    logits,
    masks,
    normal_threshold=0.05,
    anomaly_threshold=0.50,
    hard_normal_ratio=0.10,
    margin=0.30,
    beta=1.0,
):
    """
    Reliable Asymmetric Normal-Anomaly Contrastive Loss

    ----------------------------------------------------------
    Inputs
    ----------------------------------------------------------

    base_feature:
        Frozen DINO feature
        [B, C, Hf, Wf]

    adapted_feature:
        LoRA-adapted feature
        [B, C, Hf, Wf]

    logits:
        Segmentation logits
        [B, 1, H, W]

    masks:
        Binary GT masks
        [B, 1, H, W]

    ----------------------------------------------------------
    Design
    ----------------------------------------------------------

    Reliable Normal:
        patch anomaly ratio <= normal_threshold

    Reliable Anomaly:
        patch anomaly ratio >= anomaly_threshold

    Hard Normal:
        highest predicted anomaly-score patches
        among Reliable Normal.

    Hard Normal Pull:
        hard normals -> frozen per-image normal anchor

    Reliable Anomaly Push:
        ALL reliable anomaly patches are pushed away
        from the normal anchor.

    Important:
        anomaly patches are NOT pulled together.
    """

    device = (
        adapted_feature.device
    )

    B, C, Hf, Wf = (
        adapted_feature.shape
    )

    # ========================================================
    # 1. Patch anomaly ratio
    #
    # Adaptive average pooling directly computes the fraction
    # of anomalous pixels inside each feature patch.
    # ========================================================

    binary_mask = (
        masks.float()
        > 0.5
    ).float()

    patch_ratio = (
        F.adaptive_avg_pool2d(
            binary_mask,
            output_size=(
                Hf,
                Wf,
            ),
        )
    )

    reliable_normal = (
        patch_ratio
        <= normal_threshold
    )

    reliable_anomaly = (
        patch_ratio
        >= anomaly_threshold
    )

    # ========================================================
    # 2. Patch-level anomaly prediction
    #
    # Used only for selecting Hard Normal.
    # Selection is detached.
    # ========================================================

    patch_score = (
        F.adaptive_avg_pool2d(
            torch.sigmoid(
                logits.detach().float()
            ),
            output_size=(
                Hf,
                Wf,
            ),
        )
    )

    # ========================================================
    # 3. Flatten features
    # ========================================================

    base_flat = (
        base_feature
        .detach()
        .float()
        .flatten(2)
        .transpose(1, 2)
    )
    # [B, N, C]

    adapted_flat = (
        adapted_feature
        .float()
        .flatten(2)
        .transpose(1, 2)
    )

    adapted_norm = F.normalize(
        adapted_flat,
        p=2,
        dim=-1,
        eps=1e-6,
    )

    normal_flat = (
        reliable_normal
        .flatten(1)
    )

    anomaly_flat = (
        reliable_anomaly
        .flatten(1)
    )

    score_flat = (
        patch_score
        .flatten(1)
    )

    # ========================================================
    # 4. Per-image losses
    # ========================================================

    hard_normal_losses = []

    anomaly_losses = []

    total_hard_normal = 0
    total_anomaly = 0
    valid_anchor_images = 0

    for b in range(B):

        normal_mask_b = (
            normal_flat[b]
        )

        # No reliable normal -> skip
        if (
            normal_mask_b.sum()
            == 0
        ):
            continue

        valid_anchor_images += 1

        # ----------------------------------------------------
        # Frozen per-image normal anchor
        # ----------------------------------------------------

        normal_base = (
            base_flat[b][
                normal_mask_b
            ]
        )

        anchor = (
            normal_base.mean(
                dim=0
            )
        )

        anchor = F.normalize(
            anchor,
            p=2,
            dim=0,
            eps=1e-6,
        )

        # ====================================================
        # A. Hard Normal Pull
        # ====================================================

        normal_indices = torch.nonzero(
            normal_mask_b,
            as_tuple=False,
        ).squeeze(1)

        n_normal = (
            normal_indices.numel()
        )

        if n_normal > 0:

            k = max(
                1,
                int(
                    math.ceil(
                        n_normal
                        * hard_normal_ratio
                    )
                ),
            )

            k = min(
                k,
                n_normal,
            )

            normal_scores = (
                score_flat[b][
                    normal_indices
                ]
            )

            _, local_top_indices = (
                torch.topk(
                    normal_scores,
                    k=k,
                    largest=True,
                )
            )

            hard_indices = (
                normal_indices[
                    local_top_indices
                ]
            )

            hard_features = (
                adapted_norm[b][
                    hard_indices
                ]
            )

            hard_similarity = (
                hard_features
                * anchor.unsqueeze(0)
            ).sum(
                dim=-1
            )

            hard_normal_loss = (
                1.0
                - hard_similarity
            ).mean()

            hard_normal_losses.append(
                hard_normal_loss
            )

            total_hard_normal += k

        # ====================================================
        # B. Reliable Anomaly Push
        #
        # IMPORTANT:
        # use ALL reliable anomaly patches,
        # not only top-k hard anomalies.
        # ====================================================

        anomaly_mask_b = (
            anomaly_flat[b]
        )

        anomaly_indices = torch.nonzero(
            anomaly_mask_b,
            as_tuple=False,
        ).squeeze(1)

        n_anomaly = (
            anomaly_indices.numel()
        )

        if n_anomaly > 0:

            anomaly_features = (
                adapted_norm[b][
                    anomaly_indices
                ]
            )

            anomaly_similarity = (
                anomaly_features
                * anchor.unsqueeze(0)
            ).sum(
                dim=-1
            )

            # Similarity should be <= margin
            anomaly_loss = (
                F.relu(
                    anomaly_similarity
                    - margin
                )
            ).mean()

            anomaly_losses.append(
                anomaly_loss
            )

            total_anomaly += (
                n_anomaly
            )

    # ========================================================
    # 5. Aggregate
    # ========================================================

    zero = (
        adapted_feature.sum()
        * 0.0
    )

    if len(
        hard_normal_losses
    ) > 0:

        loss_hn = torch.stack(
            hard_normal_losses
        ).mean()

    else:

        loss_hn = zero

    if len(
        anomaly_losses
    ) > 0:

        loss_anomaly = torch.stack(
            anomaly_losses
        ).mean()

    else:

        loss_anomaly = zero

    loss = (
        loss_hn
        + beta
        * loss_anomaly
    )

    info = {
        "loss_hard_normal":
            loss_hn.detach(),

        "loss_anomaly":
            loss_anomaly.detach(),

        "hard_normal_count":
            total_hard_normal,

        "reliable_anomaly_count":
            total_anomaly,

        "valid_anchor_images":
            valid_anchor_images,
    }

    return (
        loss,
        info,
    )