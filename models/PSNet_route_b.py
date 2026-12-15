"""
Route B PSNet (`PSNetRouteB`): End-to-End Camera-Sonar Plane Sweeping Network with
Exact Spherical Inverse Plane Sweeping.

Supports clean ablations across all dimensions in `idea/exact_spherical_sonarsweep_route_b.md`:
  1. Projection model: Exact Spherical (`projection_mode="spherical"`) vs Orthographic (`"orthographic"`)
     or Original Linear-Solve Baseline (`warp_backend="legacy_solve"`).
  2. Sonar feature domain: Polar (`sonar_mode="polar"`) vs Cartesian Fan (`sonar_mode="cartesian"`).
  3. 3D Frustum Mask & Beam-Pattern Elevation Prior (`use_frustum_mask`, `use_geo_prior`).
  4. Candidate Plane Families (`plane_family`: `"legacy_tilted"`, `"fronto_parallel"`, `"hybrid_hv"`).
  5. Depth Regression Mode (`regression_mode`):
     - `"direct_plane_depth"`: Exact expectation over per-plane ray intersection depth
       D(u, v) = sum_i P_i(u, v) * d_ray_i(u, v) (works seamlessly for ANY plane family, including
       hybrid multi-orientation planes where plane index i is non-monotonic in angle!).
     - `"legacy_index"`: Original SonarSweep index regression `mindepth * factor**E[i]` (only valid
       for single-normal exponential family).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .exact_spherical_warper import (
    ExactSphericalWarper,
    build_candidate_planes,
    extrinsics_cs_to_sc,
)
from .inverse_warp import warp_camera_to_sonar
from .plane_geometry import sonar_plane_normal
from .recover_depth import compute_depth_norm_from_plane
from .submodule import DisparityRegression, convbn_3d, feature_extraction


def convtext(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, dilation: int = 1):
    return nn.Sequential(
        nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=kernel_size,
            stride=stride,
            dilation=dilation,
            padding=((kernel_size - 1) * dilation) // 2,
            bias=False,
        ),
        nn.LeakyReLU(0.1, inplace=True),
    )


class PSNetRouteB(nn.Module):
    def __init__(
        self,
        nlabel: int = 48,
        mindepth: float = 0.5,
        label_factor: float = 1.05,
        alpha: float = np.deg2rad(45.0),
        d_max: float = 5.0,
        hfov_deg: float = 60.0,
        vfov_deg: float = 12.0,
        z_cam_range: Tuple[float, float] = (0.1, 15.0),
        warp_backend: str = "route_b",          # "route_b" | "legacy_solve"
        projection_mode: str = "spherical",     # "spherical" | "orthographic"
        sonar_mode: str = "polar",              # "polar" | "cartesian"
        use_frustum_mask: bool = True,
        use_geo_prior: bool = True,
        plane_family: str = "legacy_tilted",    # "legacy_tilted" | "fronto_parallel" | "hybrid_hv" | "tilted_perp"
        regression_mode: str = "direct_plane_depth",  # "direct_plane_depth" | "legacy_index"
        output_depth_type: str = "euclidean",   # "euclidean" (matches SonarSweep GT) | "z_cam"
        enable_cache: bool = False,
        feat_channels: int = 32,
    ):
        super().__init__()
        self.nlabel = int(nlabel)
        self.warp_backend = warp_backend
        self.projection_mode = projection_mode
        self.sonar_mode = sonar_mode
        self.use_frustum_mask = bool(use_frustum_mask)
        self.use_geo_prior = bool(use_geo_prior) and (warp_backend == "route_b")
        self.plane_family = plane_family
        self.regression_mode = regression_mode
        self.output_depth_type = output_depth_type
        self.feat_channels = int(feat_channels)

        if plane_family == "hybrid_hv" and regression_mode == "legacy_index":
            raise ValueError("hybrid_hv plane family requires regression_mode='direct_plane_depth'")

        self.register_buffer("mindepth", torch.tensor(mindepth, dtype=torch.float32))
        self.register_buffer("label_factor", torch.tensor(label_factor, dtype=torch.float32))
        depths = torch.tensor([mindepth * (label_factor ** i) for i in range(nlabel)], dtype=torch.float32)
        self.register_buffer("depths", depths)
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32))
        self.register_buffer("legacy_n_s", sonar_plane_normal(self.alpha).unsqueeze(-1))

        n_s, d_planes = build_candidate_planes(
            depths=depths,
            alpha_rad=float(alpha),
            plane_family=plane_family,
        )
        self.register_buffer("n_s", n_s)            # [1, N, 3]
        self.register_buffer("d_planes", d_planes)  # [1, N]

        self.warper = ExactSphericalWarper(
            d_min=0.0,
            d_max=d_max,
            hfov_deg=hfov_deg,
            vfov_deg=vfov_deg,
            z_cam_range=z_cam_range,
            projection_mode=projection_mode,
            sonar_mode=sonar_mode,
            use_frustum_mask=use_frustum_mask,
            enable_cache=enable_cache,
        )

        self.rgb_feature_extraction = feature_extraction()
        self.sonar_feature_extraction = feature_extraction()

        # Cost volume channels: C_cam (32) + C_sonar (32) [+ 4 geo_prior if enabled]
        in_cost_ch = self.feat_channels * 2 + (4 if self.use_geo_prior else 0)

        self.convs = nn.Sequential(
            convtext(self.feat_channels + 1, 128, 3, 1, 1),
            convtext(128, 128, 3, 1, 2),
            convtext(128, 128, 3, 1, 4),
            convtext(128, 96, 3, 1, 8),
            convtext(96, 64, 3, 1, 16),
            convtext(64, 32, 3, 1, 1),
            convtext(32, 1, 3, 1, 1),
        )

        self.dres0 = nn.Sequential(
            convbn_3d(in_cost_ch, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            convbn_3d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
        )
        self.dres1 = nn.Sequential(
            convbn_3d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            convbn_3d(32, 32, 3, 1, 1),
        )
        self.dres2 = nn.Sequential(
            convbn_3d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            convbn_3d(32, 32, 3, 1, 1),
        )
        self.dres3 = nn.Sequential(
            convbn_3d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            convbn_3d(32, 32, 3, 1, 1),
        )
        self.dres4 = nn.Sequential(
            convbn_3d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            convbn_3d(32, 32, 3, 1, 1),
        )
        self.classify = nn.Sequential(
            convbn_3d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, kernel_size=3, padding=1, stride=1, bias=False),
        )

        self._reset_parameters()

    def _reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.Conv3d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear) and m.bias is not None:
                m.bias.data.zero_()

    def load_compatible_pretrained(self, checkpoint_path: str, device: torch.device):
        """Load pretrained SonarSweep weights, adapting `dres0.0.0.weight` when 4 geo_prior channels are added."""
        weights = torch.load(checkpoint_path, map_location=device)
        state_dict = weights["state_dict"] if "state_dict" in weights else weights
        own_state = self.state_dict()
        adapted = {}
        for k, v in state_dict.items():
            if k not in own_state:
                continue
            if own_state[k].shape == v.shape:
                adapted[k] = v
            elif k == "dres0.0.0.weight" and v.shape[1] == 64 and own_state[k].shape[1] == 68:
                # Copy pretrained 64-ch weights and zero-init the 4 new geometry prior channels
                new_w = torch.zeros_like(own_state[k])
                new_w[:, :64] = v
                adapted[k] = new_w
        missing, unexpected = self.load_state_dict(adapted, strict=False)
        return missing, unexpected

    def _compute_fullres_plane_depths(
        self,
        K_full: torch.Tensor,
        R_sc: torch.Tensor,
        t_sc: torch.Tensor,
        full_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """Compute full-resolution per-plane depth table [B, N, H, W] for direct expectation regression."""
        B = K_full.shape[0]
        H, W = full_hw
        device, dtype = K_full.device, K_full.dtype

        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij",
        )
        pix_hom = torch.stack([xx, yy, torch.ones_like(xx)], dim=0).reshape(1, 3, -1)
        K_inv = torch.linalg.inv(K_full)
        rays_c = torch.bmm(K_inv, pix_hom.expand(B, -1, -1))  # [B, 3, HW]

        n_s = self.n_s.expand(B, -1, -1) if self.n_s.shape[0] == 1 else self.n_s
        d_planes = self.d_planes.expand(B, -1) if self.d_planes.shape[0] == 1 else self.d_planes

        n_c = torch.bmm(n_s, R_sc)                            # [B, N, 3]
        d_tilde = d_planes - torch.bmm(n_s, t_sc).squeeze(-1) # [B, N]

        denom = torch.bmm(n_c, rays_c)                        # [B, N, HW]
        eps = 1e-6
        safe_denom = torch.where(
            denom.abs() < eps,
            torch.where(denom >= 0, torch.full_like(denom, eps), torch.full_like(denom, -eps)),
            denom,
        )
        z_i = d_tilde.unsqueeze(-1) / safe_denom              # [B, N, HW]
        # Clamp extreme/negative intersections (when ray is nearly parallel to horizontal plane) to positive range
        z_i = z_i.clamp(min=0.05, max=20.0)

        if self.output_depth_type == "euclidean":
            ray_norm = torch.linalg.norm(rays_c, ord=2, dim=1, keepdim=True)  # [B, 1, HW]
            depth_i = z_i * ray_norm
        else:
            depth_i = z_i

        return depth_i.reshape(B, self.nlabel, H, W)

    def _regress_depth_from_prob(
        self,
        prob: torch.Tensor,
        K_full: torch.Tensor,
        T_cs: torch.Tensor,
        R_sc: torch.Tensor,
        t_sc: torch.Tensor,
        plane_depths_full: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert probability volume [B, N, H, W] to depth [B, 1, H, W] and variance [B, H, W]."""
        if self.regression_mode == "direct_plane_depth":
            assert plane_depths_full is not None
            exp_depth = torch.sum(prob * plane_depths_full, dim=1, keepdim=True)  # [B, 1, H, W]
            exp_depth_sq = torch.sum(prob * (plane_depths_full ** 2), dim=1, keepdim=True)
            variance = (exp_depth_sq - exp_depth ** 2).clamp(min=0.0).squeeze(1)  # metric variance (m^2)
            return exp_depth, variance
        else:
            pred_idx, variance = DisparityRegression(self.nlabel, device=prob.device)(prob)
            pseudo_plane = self.mindepth * (self.label_factor ** pred_idx.unsqueeze(1))
            depth = compute_depth_norm_from_plane(
                pseudo_plane, K_full, T_cs, self.legacy_n_s, self.alpha
            )
            return depth, variance

    def forward(
        self,
        cam_img_var: torch.Tensor,
        sonar_img_var: torch.Tensor,
        K_var: torch.Tensor,
        T_sonar_from_cam_var: torch.Tensor,
        distance_range_var: Optional[torch.Tensor] = None,
        theta_range_var: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            cam_img_var:          [B, 1, H, W] grayscale camera image
            sonar_img_var:        [B, 1, H_s, W_s] polar or cartesian fan sonar image
            K_var:                [B, 3, 3] full-resolution camera intrinsics
            T_sonar_from_cam_var: [B, 4, 4] Sonar -> Camera transform (P_c = R_cs P_s + t_cs)
            distance_range_var:   [B, 1] optional max sonar range
            theta_range_var:      [B, 1] optional horizontal FOV in degrees
        """
        scale_factor = 2
        K_cam_scaled = K_var.clone()
        K_cam_scaled[:, :2, :] /= scale_factor

        rgb_feat = self.rgb_feature_extraction(cam_img_var)      # [B, 32, H/2, W/2]
        sonar_feat = self.sonar_feature_extraction(sonar_img_var)  # [B, 32, H_s/2, W_s/2]

        B, C, H_c, W_c = rgb_feat.shape
        H_full, W_full = cam_img_var.shape[2], cam_img_var.shape[3]
        R_sc, t_sc = extrinsics_cs_to_sc(T_sonar_from_cam_var)

        if self.warp_backend == "route_b":
            warped_sonar, geo_prior, _, _ = self.warper(
                sonar_feat=sonar_feat,
                K_c=K_cam_scaled,
                R_sc=R_sc,
                t_sc=t_sc,
                n_s=self.n_s,
                d_planes=self.d_planes,
                cam_hw=(H_c, W_c),
                d_max_batch=distance_range_var,
                hfov_deg_batch=theta_range_var,
            )  # warped_sonar: [B, 32, N, H_c, W_c], geo_prior: [B, 4, N, H_c, W_c]

            rgb_expanded = rgb_feat.unsqueeze(2).expand(-1, -1, self.nlabel, -1, -1)
            if self.use_geo_prior:
                cost = torch.cat([rgb_expanded, warped_sonar, geo_prior], dim=1)
            else:
                cost = torch.cat([rgb_expanded, warped_sonar], dim=1)
        elif self.warp_backend == "legacy_solve":
            cost = rgb_feat.new_zeros((B, C * 2, self.nlabel, H_c, W_c))
            for i, depth in enumerate(self.depths):
                warped_i = warp_camera_to_sonar(
                    sonar_feat,
                    K_cam_scaled,
                    T_sonar_from_cam_var,
                    rgb_feat.size(),
                    depth,
                    distance_range_var,
                    theta_range_var,
                    self.alpha,
                )
                cost[:, :C, i, :, :] = rgb_feat
                cost[:, C:, i, :, :] = warped_i
        else:
            raise ValueError(f"Unknown warp_backend: {self.warp_backend}")

        cost = cost.contiguous()
        cost0 = self.dres0(cost)
        cost0 = self.dres1(cost0) + cost0
        cost0 = self.dres2(cost0) + cost0
        cost0 = self.dres3(cost0) + cost0
        cost0 = self.dres4(cost0) + cost0
        costs = self.classify(cost0)  # [B, 1, N, H_c, W_c]

        # Context refinement across all N planes (batched over B*N for speed!)
        rgb_rep = rgb_feat.unsqueeze(2).expand(-1, -1, self.nlabel, -1, -1)  # [B, C, N, H_c, W_c]
        refine_in = torch.cat([rgb_rep, costs], dim=1).permute(0, 2, 1, 3, 4).reshape(
            B * self.nlabel, C + 1, H_c, W_c
        )
        refined_delta = self.convs(refine_in).reshape(B, self.nlabel, 1, H_c, W_c).permute(0, 2, 1, 3, 4)
        costss = costs + refined_delta

        costs_up = F.interpolate(
            costs, size=[self.nlabel, H_full, W_full], mode="trilinear", align_corners=False
        ).squeeze(1)
        pred0_prob = F.softmax(costs_up, dim=1, dtype=torch.float32)

        costss_up = F.interpolate(
            costss, size=[self.nlabel, H_full, W_full], mode="trilinear", align_corners=False
        ).squeeze(1)
        pred_prob = F.softmax(costss_up, dim=1, dtype=torch.float32)

        plane_depths_full = None
        if self.regression_mode == "direct_plane_depth":
            plane_depths_full = self._compute_fullres_plane_depths(
                K_var, R_sc, t_sc, (H_full, W_full)
            )

        depth, variance = self._regress_depth_from_prob(
            pred_prob, K_var, T_sonar_from_cam_var, R_sc, t_sc, plane_depths_full
        )

        if self.training:
            depth0, _ = self._regress_depth_from_prob(
                pred0_prob, K_var, T_sonar_from_cam_var, R_sc, t_sc, plane_depths_full
            )
            return depth0, depth
        else:
            return depth, variance
