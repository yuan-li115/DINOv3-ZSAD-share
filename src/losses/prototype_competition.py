import torch
import torch.nn.functional as F



def resize_binary_mask(mask, size):
    mask_low = F.interpolate(
        mask.float(),
        size=size,
        mode="nearest",
    )
    return (
        mask_low > 0.5
    ).long()



def balanced_prototype_ce(
    class_logits,
    mask,
):
    """
    Balanced normal/anomaly patch competition.

    class_logits: [B, 2, H, W]
    mask: [B, 1, H0, W0]
    """
    target = resize_binary_mask(
        mask,
        class_logits.shape[-2:],
    ).squeeze(1)

    loss_map = F.cross_entropy(
        class_logits.float(),
        target,
        reduction="none",
    )

    normal = (
        target == 0
    )
    anomaly = (
        target == 1
    )

    parts = []

    if normal.any():
        parts.append(
            loss_map[normal].mean()
        )

    if anomaly.any():
        parts.append(
            loss_map[anomaly].mean()
        )

    if not parts:
        return loss_map.mean()

    return torch.stack(parts).mean()



def prototype_diversity_loss(
    normal_prototypes,
    anomaly_prototypes,
):
    """
    Encourage each bank to cover multiple modes rather than collapse.
    """
    losses = []

    for p in [
        normal_prototypes,
        anomaly_prototypes,
    ]:
        p = F.normalize(
            p.float(),
            p=2,
            dim=1,
            eps=1e-6,
        )

        gram = p @ p.t()
        eye = torch.eye(
            gram.shape[0],
            device=gram.device,
            dtype=gram.dtype,
        )

        off = gram - eye
        losses.append(
            off.pow(2).mean()
        )

    return torch.stack(losses).mean()



def synthesize_boundary_outliers(
    side_feature,
    mask,
    normal_prototypes,
    max_samples=2048,
    rho=0.35,
    noise_std=0.05,
):
    """
    Feature-space boundary synthesis.

    Starting from normal patches, move them away from their nearest
    normal prototype and add small isotropic noise. The resulting
    vectors approximate low-density samples just outside the normal
    manifold and are trained as virtual anomalies.

    The synthetic feature construction is detached on purpose for
    stability; gradients from the boundary classification loss flow
    into the prototype banks, not through the synthesis trajectory.
    """
    B, C, H, W = side_feature.shape

    mask_low = resize_binary_mask(
        mask,
        (H, W),
    ).squeeze(1)

    z = (
        side_feature
        .permute(0, 2, 3, 1)
        .reshape(-1, C)
    )

    normal_mask = (
        mask_low.reshape(-1) == 0
    )

    z = z[normal_mask]

    if z.numel() == 0:
        return None

    if z.shape[0] > max_samples:
        idx = torch.randperm(
            z.shape[0],
            device=z.device,
        )[:max_samples]
        z = z[idx]

    with torch.no_grad():
        z = F.normalize(
            z.float(),
            p=2,
            dim=1,
            eps=1e-6,
        )

        p = F.normalize(
            normal_prototypes.detach().float(),
            p=2,
            dim=1,
            eps=1e-6,
        )

        sim = z @ p.t()
        nearest_idx = sim.argmax(dim=1)
        nearest = p[nearest_idx]

        direction = F.normalize(
            z - nearest,
            p=2,
            dim=1,
            eps=1e-6,
        )

        noise = torch.randn_like(z)
        noise = F.normalize(
            noise,
            p=2,
            dim=1,
            eps=1e-6,
        )

        virtual = (
            z
            + float(rho) * direction
            + float(noise_std) * noise
        )

        virtual = F.normalize(
            virtual,
            p=2,
            dim=1,
            eps=1e-6,
        )

    return virtual



def boundary_anomaly_loss(
    model,
    side_feature,
    mask,
    max_samples=2048,
    rho=0.35,
    noise_std=0.05,
):
    virtual = synthesize_boundary_outliers(
        side_feature=side_feature,
        mask=mask,
        normal_prototypes=model.normal_prototypes,
        max_samples=max_samples,
        rho=rho,
        noise_std=noise_std,
    )

    if virtual is None:
        return side_feature.sum() * 0.0

    class_logits = (
        model.prototype_scores_vectors(
            virtual
        )
    )

    target = torch.ones(
        class_logits.shape[0],
        device=class_logits.device,
        dtype=torch.long,
    )

    return F.cross_entropy(
        class_logits.float(),
        target,
    )
