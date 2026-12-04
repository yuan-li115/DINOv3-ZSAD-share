# DINOv3-ZSAD Private Evaluation

本项目仅用于内部独立实验验证，请勿公开传播。

## Models

- checkpoints/T2_final.pt: 完整模型
- checkpoints/T0B_final.pt: 多层特征融合基线
- checkpoints/DINOv3_linear.pt: 单层线性基线

三个模型均使用 VisA 辅助数据进行监督训练，
DINOv3-Large backbone 保持冻结。

## Backbone

请使用与原实验一致的 DINOv3-Large 预训练权重。
通过 load_model 指定本地权重路径。

## Input

RGB image
448 x 448
使用 inference.py 中的 preprocess 进行预处理。

## Output

logits: B x 1 x 448 x 448
anomaly_maps: B x 1 x 448 x 448
image_scores: B

异常分数越大表示越异常。

默认图像级异常分数为 Top 1% 像素异常分数均值。
可根据自己的评估协议重新计算。

## Evaluation

请使用自己的数据集和评估程序。

VisA 为辅助训练数据集，不应作为该权重的
严格零样本测试数据集。

请记录输入分辨率、图像级评分方式、Macro/Global
统计方式及 AUPRO 计算协议。

## Updated Model: T2-L24

The updated model uses only Layer 24 patch features
of the frozen DINOv3-Large backbone.

All proposed modules are retained:

- Side Anomaly Adaptation
- Normal/Anomaly Prototype Competition
- Boundary Virtual Anomaly Synthesis
- Controlled Residual Fusion

### Checkpoints

| Model | Checkpoint | Feature Layers |
|---|---|---|
| DINOv3-Linear | checkpoints/DINOv3_linear.pt | 24 |
| T0-B | checkpoints/T0B_final.pt | 6, 12, 18, 24 |
| T2-Multi | checkpoints/T2_final.pt | 6, 12, 18, 24 |
| T2-L24 | checkpoints/T2_L24_final.pt | 24 |

### Configuration

- Backbone: Frozen DINOv3-Large
- Auxiliary training dataset: VisA
- Input resolution: 448 x 448
- Training epochs: 20
- Residual scale: 0.25

### Usage

    from inference import load_model, predict_image

    model = load_model(
        backbone_path="./weights/DINOv3-Large",
        checkpoint_path="./checkpoints/T2_L24_final.pt",
        device="cuda",
    )

    result = predict_image(model, "./test.png")

    anomaly_map = result["anomaly_map"]
    image_score = result["image_score"]

The existing inference.py supports all four checkpoints.

### Evaluation Datasets

- MVTec-AD
- BTAD
- DTD-Synthetic
- KSDD
- DAGM
- MPDD

Note that KSDD and KSDD2 are different datasets.

Please use identical dataset splits and evaluation
protocols when comparing different models.

For private evaluation only. Do not redistribute.
