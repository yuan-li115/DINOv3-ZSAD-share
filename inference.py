from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from src.models.t0b_projection_free import (
    T0BProjectionFreeDINO,
)
from src.models.t2_side_prototype import (
    T2SidePrototypeDINO,
)
from src.datasets.anomaly_dataset import MEAN, STD


# =====================================================
# Load trained model
# =====================================================

def load_model(
    backbone_path,
    checkpoint_path,
    device="cuda",
):

    ck = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    cfg = ck["args"]
    model_type = ck["model_type"]
    layers = tuple(ck["layers"])

    image_size = int(cfg["image_size"])

    if image_size != 448:
        raise RuntimeError("Expected image size 448")

    if model_type == "T0B_PROJECTION_FREE":

        model = T0BProjectionFreeDINO(
            model_path=str(backbone_path),
            layers=layers,
            image_size=image_size,
            fusion_mode="equal",
        )

    elif model_type == "T2_SIDE_PROTO":

        model = T2SidePrototypeDINO(
            model_path=str(backbone_path),
            layers=layers,
            image_size=image_size,
            side_dim=int(cfg.get("side_dim", 128)),
            side_dropout=float(
                cfg.get("side_dropout", 0.0)
            ),
            num_prototypes=int(
                cfg.get("num_prototypes", 4)
            ),
            prototype_agg_temp=float(
                cfg.get("prototype_agg_temp", 0.10)
            ),
            prototype_ce_temp=float(
                cfg.get("prototype_ce_temp", 0.07)
            ),
            prototype_logit_weight=float(
                cfg.get("prototype_logit_weight", 1.0)
            ),
            residual_bound=float(
                cfg.get("residual_bound", 2.0)
            ),
            residual_scale=float(
                cfg["residual_scale"]
            ),
            use_prototypes=not bool(
                cfg.get("disable_prototypes", False)
            ),
        )

    else:
        raise RuntimeError(
            f"Unknown model type: {model_type}"
        )

    # Restore trained non-backbone parameters
    result = model.load_state_dict(
        ck["trainable_state"],
        strict=False,
    )

    missing = [
        k for k in result.missing_keys
        if not k.startswith("backbone.")
    ]

    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Missing keys: {missing}\n"
            f"Unexpected keys: {result.unexpected_keys}"
        )

    model = model.to(device)
    model.eval()
    model.requires_grad_(False)

    print("Model type:", model_type)
    print("Layers:", layers)
    print("Epoch:", ck.get("epoch"))
    print("Checkpoint loaded successfully")

    return model


# =====================================================
# Image preprocessing
# =====================================================

def preprocess(image):

    if isinstance(image, (str, Path)):
        image = Image.open(image)

    image = image.convert("RGB")

    image = TF.resize(
        image,
        [448, 448],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )

    image = TF.to_tensor(image)

    image = TF.normalize(
        image,
        MEAN,
        STD,
    )

    return image


# =====================================================
# Batch inference
# =====================================================

@torch.inference_mode()
def predict(
    model,
    images,
    top_ratio=0.01,
):

    if not 0 < top_ratio <= 1:
        raise ValueError("Invalid top_ratio")

    device = next(model.parameters()).device

    images = images.to(device)

    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        logits = model(images)

    logits = logits.float()

    anomaly_maps = torch.sigmoid(logits)

    flat = anomaly_maps.flatten(1)

    k = max(
        1,
        int(flat.shape[1] * top_ratio),
    )

    image_scores = flat.topk(
        k,
        dim=1,
    ).values.mean(dim=1)

    return {
        "logits": logits,
        "anomaly_maps": anomaly_maps,
        "image_scores": image_scores,
    }


# =====================================================
# Single-image inference
# =====================================================

@torch.inference_mode()
def predict_image(
    model,
    image_path,
    top_ratio=0.01,
):

    image = preprocess(image_path)
    image = image.unsqueeze(0)

    result = predict(
        model,
        image,
        top_ratio=top_ratio,
    )

    return {
        "logits":
            result["logits"][0, 0].cpu().numpy(),

        "anomaly_map":
            result["anomaly_maps"][0, 0].cpu().numpy(),

        "image_score":
            float(result["image_scores"][0].item()),
    }
