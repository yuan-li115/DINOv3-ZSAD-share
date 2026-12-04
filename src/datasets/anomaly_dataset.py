from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from torch.utils.data import Dataset

from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class AnomalyDataset(Dataset):

    def __init__(
        self,
        manifest,
        image_size=448,
    ):

        self.df = (
            pd.read_csv(manifest)
            .fillna("")
            .reset_index(drop=True)
        )

        self.image_size = image_size


    def __len__(self):

        return len(self.df)


    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_path = row["image"]
        mask_path = row["mask"]

        label = int(
            row["label"]
        )

        # ====================================================
        # Image
        # ====================================================

        image = Image.open(
            image_path
        ).convert("RGB")

        image = TF.resize(
            image,
            [
                self.image_size,
                self.image_size,
            ],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )

        image = TF.to_tensor(
            image
        )

        image = TF.normalize(
            image,
            MEAN,
            STD,
        )

        # ====================================================
        # Mask
        #
        # IMPORTANT:
        # Some datasets store masks as {0, 255};
        # others may store masks as {0, 1}.
        #
        # Therefore:
        # binary mask = raw pixel > 0
        #
        # Do NOT:
        # ToTensor -> > 0.5
        # ====================================================

        if label == 1:

            if not mask_path:

                raise RuntimeError(
                    f"Anomaly sample has no mask: "
                    f"{image_path}"
                )

            mask = Image.open(
                mask_path
            ).convert("L")

            mask = TF.resize(
                mask,
                [
                    self.image_size,
                    self.image_size,
                ],
                interpolation=InterpolationMode.NEAREST,
            )

            mask_np = np.asarray(
                mask,
                dtype=np.uint8,
            )

            mask_np = (
                mask_np > 0
            ).astype(
                np.float32
            )

            mask = torch.from_numpy(
                mask_np
            ).unsqueeze(0)

        else:

            mask = torch.zeros(
                1,
                self.image_size,
                self.image_size,
                dtype=torch.float32,
            )

        return {
            "image": image,

            "mask": mask,

            "label": torch.tensor(
                label,
                dtype=torch.long,
            ),

            "category": (
                row["category"]
            ),

            "defect": (
                row["defect"]
            ),

            "path": image_path,
        }