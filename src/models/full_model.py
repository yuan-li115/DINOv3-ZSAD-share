from src.models.c1_model import (
    C1Model,
)


class FullModel(C1Model):
    """
    Full model inference architecture is identical to C1:

        DINOv3
          +
        q/v LoRA
          +
        Linear anomaly head

    The difference is only in the training objectives:

        segmentation loss
        + asymmetric normal-anchor loss
        + region evidence consistency loss
    """

    pass