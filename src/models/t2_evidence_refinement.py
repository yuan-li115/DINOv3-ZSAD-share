import torch
import torch.nn.functional as F


def topk_mean_tensor(x, ratio):
    """
    x: [B, 1, H, W] or [B, H, W]
    returns: [B]
    """
    if x.ndim == 3:
        x = x.unsqueeze(1)
    flat = x.flatten(1)
    k = max(1, int(round(flat.shape[1] * float(ratio))))
    return torch.topk(flat, k=k, dim=1).values.mean(dim=1)


def local_contrast_refine(
    logits_low,
    side_feature,
    proto_margin,
    weight=0.0,
    gate_temp=0.10,
    kernel_size=3,
):
    """
    Prototype-gated local contrast refinement.

    weight=0 gives the original T2 low-resolution logits exactly.

    Local contrast is computed from cosine discrepancy between each
    normalized side feature and the normalized mean of its local neighborhood.
    A prototype anomaly-probability gate suppresses ordinary texture edges.
    """
    weight = float(weight)
    if weight == 0.0:
        zero = torch.zeros_like(logits_low, dtype=torch.float32)
        return logits_low.float(), zero, zero

    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd")

    z = F.normalize(side_feature.float(), p=2, dim=1, eps=1e-6)
    pad = kernel_size // 2

    neigh = F.avg_pool2d(
        z,
        kernel_size=kernel_size,
        stride=1,
        padding=pad,
        count_include_pad=False,
    )
    neigh = F.normalize(neigh, p=2, dim=1, eps=1e-6)

    contrast = (1.0 - (z * neigh).sum(dim=1, keepdim=True)).clamp_min(0.0)

    # Per-image robust normalization. This avoids a target-specific scale.
    flat = contrast.flatten(1)
    q95 = torch.quantile(flat, 0.95, dim=1, keepdim=True).clamp_min(1e-6)
    contrast_norm = (
        contrast / q95.view(-1, 1, 1, 1)
    ).clamp(0.0, 1.0)

    gate_temp = max(float(gate_temp), 1e-4)
    gate = torch.sigmoid(proto_margin.float() / gate_temp)

    lcr_residual = weight * gate * contrast_norm
    refined = logits_low.float() + lcr_residual
    return refined, contrast_norm, gate


def image_evidence_features(model, out, image_size, lcr_weight=0.0, gate_temp=0.10):
    """
    Returns five bounded scalar evidences per image:
      0 T2/LCR top-1%
      1 T2/LCR top-5%
      2 prototype-map top-1%
      3 global prototype anomaly probability
      4 frozen base-path top-1%
    """
    refined_low, _, _ = local_contrast_refine(
        logits_low=out["logits_low"],
        side_feature=out["side_feature"],
        proto_margin=out["proto_margin"],
        weight=lcr_weight,
        gate_temp=gate_temp,
    )
    refined = F.interpolate(
        refined_low,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    refined_prob = torch.sigmoid(refined)

    proto_prob = torch.softmax(
        out["proto_class_logits"].float(),
        dim=1,
    )[:, 1:2]

    global_side = F.adaptive_avg_pool2d(
        out["side_feature"].float(), 1
    ).flatten(1)
    global_proto_logits = model.prototype_scores_vectors(global_side)
    global_proto_prob = torch.softmax(
        global_proto_logits.float(), dim=1
    )[:, 1]

    base = F.interpolate(
        out["base_logits_low"].float(),
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    base_prob = torch.sigmoid(base)

    feats = torch.stack(
        [
            topk_mean_tensor(refined_prob, 0.01),
            topk_mean_tensor(refined_prob, 0.05),
            topk_mean_tensor(proto_prob, 0.01),
            global_proto_prob,
            topk_mean_tensor(base_prob, 0.01),
        ],
        dim=1,
    )
    return feats
