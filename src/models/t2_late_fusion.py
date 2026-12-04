import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.t2_side_prototype import T2SidePrototypeDINO


class T2LateFusionDINO(T2SidePrototypeDINO):
    """
    Frozen T0-B base path + late fusion of layer-specific anomaly evidence.

    Base path (unchanged):
        {F_l} -> equal feature fusion -> frozen T0-B head

    Side path (changed):
        F_l -> shared side branch/head/prototypes -> residual R_l
        {R_l} -> late fusion -> controlled residual -> final logits

    late_fusion_mode:
        equal   : fixed 1/L weights
        learned : source-trained softmax weights (only L scalar logits)
    """

    def __init__(
        self,
        model_path,
        layers=(6, 12, 18, 24),
        image_size=448,
        side_dim=128,
        side_dropout=0.0,
        num_prototypes=4,
        prototype_agg_temp=0.10,
        prototype_ce_temp=0.07,
        prototype_logit_weight=1.0,
        residual_bound=2.0,
        residual_scale=0.25,
        use_prototypes=True,
        late_fusion_mode="equal",
    ):
        if late_fusion_mode not in {"equal", "learned"}:
            raise ValueError(late_fusion_mode)

        parent_kwargs = dict(
            model_path=model_path,
            layers=layers,
            image_size=image_size,
            side_dim=side_dim,
            side_dropout=side_dropout,
            num_prototypes=num_prototypes,
            prototype_agg_temp=prototype_agg_temp,
            prototype_ce_temp=prototype_ce_temp,
            prototype_logit_weight=prototype_logit_weight,
            residual_bound=residual_bound,
            use_prototypes=use_prototypes,
        )

        # Compatible with both local T2 versions (with/without residual_scale arg).
        sig = inspect.signature(T2SidePrototypeDINO.__init__)
        if "residual_scale" in sig.parameters:
            parent_kwargs["residual_scale"] = residual_scale

        super().__init__(**parent_kwargs)

        self.residual_scale = float(residual_scale)
        self.late_fusion_mode = str(late_fusion_mode)

        if self.late_fusion_mode == "learned":
            self.layer_evidence_logits = nn.Parameter(
                torch.zeros(len(self.layers), dtype=torch.float32)
            )
        else:
            self.register_buffer(
                "layer_evidence_equal",
                torch.ones(len(self.layers), dtype=torch.float32)
                / len(self.layers),
            )

    def get_evidence_weights(self):
        if self.late_fusion_mode == "learned":
            return torch.softmax(self.layer_evidence_logits, dim=0)
        return self.layer_evidence_equal

    def _bound(self, raw):
        if self.residual_bound > 0:
            b = float(self.residual_bound)
            return b * torch.tanh(raw / b)
        return raw

    def forward(self, x, return_aux=False):
        features = self.extract_features(x)

        # 1) Generic frozen path stays identical to T0-B/T2.
        base_fused, base_weights = self.fuse_features(features)
        base_logits_low = self.head(base_fused)

        # 2) Each DINO level first produces its own anomaly evidence.
        evidence_weights = self.get_evidence_weights()
        side_features = {}
        proto_logits = {}
        raw_residuals = {}
        bounded_residuals = {}

        fused_side_residual = None
        fused_side_feature = None
        fused_proto_logits = None

        for idx, layer in enumerate(self.layers):
            f = features[layer]
            sf = self.side_branch(f)
            side_logit = self.side_head(sf)

            if self.use_prototypes:
                _, _, pcl, proto_margin = self.prototype_scores_map(sf)
                proto_residual = self.prototype_logit_weight * proto_margin
            else:
                B, _, H, W = f.shape
                pcl = torch.zeros(B, 2, H, W, device=f.device, dtype=f.dtype)
                proto_residual = torch.zeros_like(side_logit)

            raw = side_logit + proto_residual
            bounded = self._bound(raw)

            side_features[layer] = sf
            proto_logits[layer] = pcl
            raw_residuals[layer] = raw
            bounded_residuals[layer] = bounded

            w = evidence_weights[idx]
            term = w * bounded
            fused_side_residual = (
                term if fused_side_residual is None
                else fused_side_residual + term
            )

            sf_term = w * sf
            pcl_term = w * pcl
            fused_side_feature = (
                sf_term if fused_side_feature is None
                else fused_side_feature + sf_term
            )
            fused_proto_logits = (
                pcl_term if fused_proto_logits is None
                else fused_proto_logits + pcl_term
            )

        fused_side_residual = self.residual_scale * fused_side_residual
        logits_low = base_logits_low + fused_side_residual
        logits = F.interpolate(
            logits_low,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        if return_aux:
            return {
                "logits": logits,
                "logits_low": logits_low,
                "base_logits_low": base_logits_low,
                "base_fused_feature": base_fused,
                "base_layer_weights": base_weights,
                "fused_side_residual": fused_side_residual,
                "evidence_weights": evidence_weights,
                "side_feature": fused_side_feature,
                "proto_class_logits": fused_proto_logits,
                "side_features_by_layer": side_features,
                "proto_class_logits_by_layer": proto_logits,
                "raw_residuals_by_layer": raw_residuals,
                "bounded_residuals_by_layer": bounded_residuals,
                "features": features,
            }

        return logits
