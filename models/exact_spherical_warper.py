"""
Exact Spherical Inverse Plane Sweeping (Route B) Warper and Baseline Comparison Warper.

Implements the end-to-end differentiable camera-to-sonar inverse plane sweeping module
described in `idea/exact_spherical_sonarsweep_route_b.md`, carefully aligned with
SonarSweep's coordinate conventions:

1. Extrinsic convention in SonarSweep (`T_camright2sonar.txt`):
   Despite the legacy filename, `T_cs` maps points from Sonar frame (S) to Camera frame (C):
       P_c = R_cs @ P_s + t_cs
   Therefore, transforming from Camera frame (C) to Sonar frame (S) is:
       P_s = R_sc @ P_c + t_sc,   where R_sc = R_cs^T,  t_sc = -R_cs^T @ t_cs.

2. Plane parameterization in Sonar frame (S):
   General unit-normal planes:
       n_s^T @ P_s = d_plane,   ||n_s||_2 = 1.
   Note: In original SonarSweep, tilted planes parameterized by (alpha, depth_param) use:
       n_s = [0, sin(alpha), cos(alpha)]^T,   d_plane = depth_param * sin(alpha).
   Notice that at alpha = 0 deg (fronto-parallel plane n_s = [0, 0, 1]^T), original SonarSweep's
   `d_plane = depth_param * sin(0) = 0` degenerates to zero!
   Route B decouples `n_s` and true perpendicular plane offset `d_plane` (or supports both
   legacy `depth_param * sin(alpha)` for tilted planes AND direct perpendicular distance `d_plane`
   for arbitrary / fronto-parallel / multi-family planes without any singularity).

3. Sonar image pixel conventions in SonarSweep (`sonar_rect.png` & `sonar.png`):
   - Polar image (`sonar_rect`, shape [H_s, W_s], e.g. 1000 x 150):
        horizontal axis u_s in [0, W_s]: bearing theta in [-theta_fov/2, +theta_fov/2]
       vertical axis   v_s in [0, H_s]: 3D spherical range d in [0, d_max]
   - Cartesian fan image (`sonar`, shape [H_f, W_f], e.g. 1000 x 1000):
       x_img = d * sin(theta) in [-d_max, +d_max]  (origin at W_f / 2)
       z_img = d * cos(theta) in [0, d_max]        (origin at top row v = 0)
       Crucially, because the fan image is expanded from polar (d, theta), a 3D point
       P_s = (X_s, Y_s, Z_s) projects to (x_img, z_img) = (d / r_xz) * (X_s, Z_s) = (1 / cos(phi)) * (X_s, Z_s),
       whereas the orthographic approximation uses (X_s, Z_s) directly.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def extrinsics_cs_to_sc(T_cs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert Sonar->Camera transform T_cs [B, 4, 4] to Camera->Sonar (R_sc, t_sc).

    Given P_c = R_cs @ P_s + t_cs:
        P_s = R_cs^T @ (P_c - t_cs) = R_sc @ P_c + t_sc
    Returns:
        R_sc: [B, 3, 3]
        t_sc: [B, 3, 1]
    """
    if T_cs.dim() == 2:
        T_cs = T_cs.unsqueeze(0)
    R_cs = T_cs[:, :3, :3]
    t_cs = T_cs[:, :3, 3:4]
    R_sc = R_cs.transpose(1, 2)
    t_sc = -torch.bmm(R_sc, t_cs)
    return R_sc, t_sc


def build_candidate_planes(
    depths: torch.Tensor,
    alpha_rad: float,
    plane_family: str = "legacy_tilted",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct candidate plane unit normals n_s [1, N, 3] and offsets d_planes [1, N].

    Plane equation in sonar coordinates:
        n_s^T @ P_s = d_plane

    Supported `plane_family` modes:
      - "legacy_tilted": matches original SonarSweep `n_s = [0, sin(alpha), cos(alpha)]`
        and `d_plane = depth * sin(alpha)` so existing checkpoints / plane spacing match 1-to-1
        when alpha = 45 deg.
      - "tilted_perp": `n_s = [0, sin(alpha), cos(alpha)]` with direct perpendicular offset
        `d_plane = depth` (well-defined for ALL alpha in [0, 90] deg, including alpha=0 fronto-parallel).
      - "fronto_parallel": `n_s = [0, 0, 1]` (pure Z_s = depth fronto-parallel planes; corresponds
        to alpha=90 deg in the idea doc's notation `[0, cos(alpha_doc), sin(alpha_doc)]` where
        original SonarSweep's orthographic parameterization had cos(alpha_doc)=0 singularity).
      - "horizontal_ground": `n_s = [0, 1, 0]` (pure horizontal planes Y_s = const, testing extreme tilt).
      - "hybrid_hv": Half tilted seabed-aligned planes (`alpha_rad`, `d = depth * sin(alpha)`) +
        half fronto-parallel vertical-wall planes (`n_s = [0, 0, 1]`, `d = depth`), interleaved
        and sorted by effective forward range so complex underwater scenes with both seafloor
        slopes and vertical structures (pillars/walls/wrecks) are covered simultaneously.
    """
    depths = depths.to(device=device, dtype=dtype)
    N = depths.numel()

    if plane_family == "legacy_tilted":
        a = torch.tensor(alpha_rad, device=depths.device, dtype=dtype)
        n = torch.stack([torch.zeros_like(a), torch.sin(a), torch.cos(a)], dim=-1)  # [3]
        n_s = n.view(1, 1, 3).expand(1, N, 3).contiguous()
        d_planes = (depths * torch.sin(a)).view(1, N)
    elif plane_family == "tilted_perp":
        a = torch.tensor(alpha_rad, device=depths.device, dtype=dtype)
        n = torch.stack([torch.zeros_like(a), torch.sin(a), torch.cos(a)], dim=-1)
        n_s = n.view(1, 1, 3).expand(1, N, 3).contiguous()
        d_planes = depths.view(1, N)
    elif plane_family == "fronto_parallel":
        n = torch.tensor([0.0, 0.0, 1.0], device=depths.device, dtype=dtype)
        n_s = n.view(1, 1, 3).expand(1, N, 3).contiguous()
        d_planes = depths.view(1, N)
    elif plane_family == "hybrid_hv":
        # Interleave N//2 tilted planes and N - N//2 fronto-parallel planes across the same depth range
        n_tilt = N // 2
        n_front = N - n_tilt
        idx_tilt = torch.linspace(0, N - 1, n_tilt, device=depths.device).round().long()
        idx_front = torch.linspace(0, N - 1, n_front, device=depths.device).round().long()

        a = torch.tensor(alpha_rad, device=depths.device, dtype=dtype)
        normal_tilt = torch.stack([torch.zeros_like(a), torch.sin(a), torch.cos(a)], dim=-1)
        normal_front = torch.tensor([0.0, 0.0, 1.0], device=depths.device, dtype=dtype)

        normals_list = []
        d_list = []
        # Interleave so adjacent planes cover progressive depths
        for k in range(max(n_tilt, n_front)):
            if k < n_tilt:
                normals_list.append(normal_tilt)
                d_list.append(depths[idx_tilt[k]] * torch.sin(a))
            if k < n_front:
                normals_list.append(normal_front)
                d_list.append(depths[idx_front[k]])
        n_s = torch.stack(normals_list, dim=0).unsqueeze(0)  # [1, N, 3]
        d_planes = torch.stack(d_list, dim=0).unsqueeze(0)   # [1, N]
    else:
        raise ValueError(f"Unknown plane_family: {plane_family}")

    return n_s, d_planes


class ExactSphericalWarper(nn.Module):
    """
    Route B: Exact Spherical Inverse Plane Sweeping Warper (with optional Orthographic ablation mode).

    Supports:
      - `projection_mode`:
          * "spherical": Exact 3D spherical FLS model d = sqrt(X^2 + Y^2 + Z^2),
            theta = atan2(X, Z), phi = atan2(Y, sqrt(X^2 + Z^2)). Zero cos(phi)=1 error.
          * "orthographic": Baseline approximation cos(phi) ≈ 1, i.e., d_ortho = sqrt(X^2 + Z^2)
            (or Z / cos(theta)), ignoring Y in sonar range projection.
      - `sonar_mode`:
          * "polar": Direct sampling on polar sonar feature map [H_s (range), W_s (azimuth)].
          * "cartesian": Sampling on Cartesian fan sonar feature map [H_f (z_img), W_f (x_img)],
            applying the exact 1/cos(phi) radial stretch factor in spherical mode.
      - `use_frustum_mask`: Apply exact 3D physical frustum mask (z_c, d, theta, phi bounds).
      - `enable_cache`: Cache static sampling grids, masks, geo_priors, and z_planes when
        intrinsics/extrinsics/planes are fixed across frames for O(1) geometry overhead.
    """

    def __init__(
        self,
        d_min: float = 0.0,
        d_max: float = 5.0,
        hfov_deg: float = 60.0,
        vfov_deg: float = 12.0,
        z_cam_range: Tuple[float, float] = (0.1, 15.0),
        projection_mode: str = "spherical",   # "spherical" | "orthographic"
        sonar_mode: str = "polar",            # "polar" | "cartesian"
        use_frustum_mask: bool = True,
        beam_sigma_rad: Optional[float] = None,
        pixel_convention: str = "sonarsweep",
        enable_cache: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        if projection_mode not in ("spherical", "orthographic"):
            raise ValueError(f"Unsupported projection_mode: {projection_mode}")
        if sonar_mode not in ("polar", "cartesian"):
            raise ValueError(f"Unsupported sonar_mode: {sonar_mode}")

        self.d_min = float(d_min)
        self.d_max = float(d_max)
        self.hfov_deg = float(hfov_deg)
        self.vfov_deg = float(vfov_deg)
        self.th_max = math.radians(hfov_deg * 0.5)
        self.th_min = -self.th_max
        self.ph_max = math.radians(vfov_deg * 0.5)
        self.ph_min = -self.ph_max
        self.zc_min, self.zc_max = float(z_cam_range[0]), float(z_cam_range[1])

        self.projection_mode = projection_mode
        self.sonar_mode = sonar_mode
        self.use_frustum_mask = bool(use_frustum_mask)
        # Default Gaussian beam width sigma: half-power (-3dB) near ph_max => sigma ≈ ph_max / 1.18, or ~0.6 * ph_max
        self.beam_sigma = (
            float(beam_sigma_rad)
            if beam_sigma_rad is not None
            else max(self.ph_max * 0.65, 1e-3)
        )
        self.pixel_convention = pixel_convention
        self.enable_cache = bool(enable_cache)
        self.eps = float(eps)

        self._cache_key = None
        self._cached_calib = None
        self._cached_tensors = None

    def clear_cache(self):
        self._cache_key = None
        self._cached_calib = None
        self._cached_tensors = None

    def _compute_geometry(
        self,
        B: int,
        sonar_hw: Tuple[int, int],
        cam_hw: Tuple[int, int],
        K_c: torch.Tensor,
        R_sc: torch.Tensor,
        t_sc: torch.Tensor,
        n_s: torch.Tensor,
        d_planes: torch.Tensor,
        d_max_batch: Optional[torch.Tensor],
        hfov_deg_batch: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ):
        H_s, W_s = sonar_hw
        H_c, W_c = cam_hw
        N = d_planes.shape[1]

        # 1. Camera homogeneous pixel grid [1, 3, H_c * W_c]
        yy, xx = torch.meshgrid(
            torch.arange(H_c, device=device, dtype=dtype),
            torch.arange(W_c, device=device, dtype=dtype),
            indexing="ij",
        )
        ones = torch.ones_like(xx)
        pix_hom = torch.stack([xx, yy, ones], dim=0).reshape(1, 3, -1)  # [1, 3, HW]

        # Camera ray directions r_c = K_c^{-1} p_c -> [B, 3, HW]
        K_inv = torch.linalg.inv(K_c)
        rays_c = torch.bmm(K_inv, pix_hom.expand(B, -1, -1))            # [B, 3, HW]
        ray_norm = torch.linalg.norm(rays_c, ord=2, dim=1)              # [B, HW]

        # 2. Candidate planes in Camera frame:
        # P_s = R_sc P_c + t_sc  =>  n_s^T (R_sc P_c + t_sc) = d_i
        # => (R_sc^T n_s)^T P_c = d_i - n_s^T t_sc
        if n_s.shape[0] == 1 and B > 1:
            n_s = n_s.expand(B, -1, -1)
        if d_planes.shape[0] == 1 and B > 1:
            d_planes = d_planes.expand(B, -1)

        n_c = torch.bmm(n_s, R_sc)                                      # [B, N, 3]
        d_tilde = d_planes - torch.bmm(n_s, t_sc).squeeze(-1)           # [B, N]

        # 3. Exact unique linear ray-plane intersection: z_i = d_tilde / (n_c^T r_c)
        denom = torch.bmm(n_c, rays_c)                                  # [B, N, HW]
        safe_denom = torch.where(
            denom.abs() < self.eps,
            torch.where(
                denom >= 0,
                torch.full_like(denom, self.eps),
                torch.full_like(denom, -self.eps),
            ),
            denom,
        )
        z_i = d_tilde.unsqueeze(-1) / safe_denom                        # [B, N, HW] (Z_c)
        euclid_depth_i = z_i * ray_norm.unsqueeze(1)                    # [B, N, HW] (||P_c||_2)

        # Transform 3D intersection points into Sonar frame: P_s = R_sc (z_i * r_c) + t_sc
        P_c = z_i.unsqueeze(2) * rays_c.unsqueeze(1)                    # [B, N, 3, HW]
        P_s = torch.einsum("bij,bnjk->bnik", R_sc, P_c) + t_sc.unsqueeze(1)

        X_s = P_s[:, :, 0, :]                                           # [B, N, HW]
        Y_s = P_s[:, :, 1, :]
        Z_s = P_s[:, :, 2, :]

        # 4. Spherical projection vs Orthographic approximation
        r_xz = torch.sqrt(X_s * X_s + Z_s * Z_s + self.eps)
        d_spherical = torch.sqrt(X_s * X_s + Y_s * Y_s + Z_s * Z_s + self.eps)
        theta_s = torch.atan2(X_s, Z_s)                                 # azimuth in (-pi, pi)
        phi_s = torch.atan2(Y_s, r_xz)                                  # elevation in (-pi/2, pi/2)

        if self.projection_mode == "spherical":
            d_proj = d_spherical
        else:
            # Orthographic approximation (cos(phi) ≈ 1): ignores Y_s in range!
            # Matches original SonarSweep: Z_s / cos(theta) = sign(Z_s) * r_xz
            d_proj = torch.where(Z_s >= 0, r_xz, -r_xz)

        # Support per-batch distance_range / theta_range if passed from dataset
        if d_max_batch is not None:
            d_max_t = d_max_batch.view(B, 1, 1).to(device=device, dtype=dtype)
        else:
            d_max_t = torch.tensor(self.d_max, device=device, dtype=dtype).view(1, 1, 1)

        if hfov_deg_batch is not None:
            hfov_rad_t = torch.deg2rad(hfov_deg_batch.view(B, 1, 1).to(device=device, dtype=dtype))
            th_max_t = 0.5 * hfov_rad_t
            th_min_t = -th_max_t
        else:
            th_max_t = torch.tensor(self.th_max, device=device, dtype=dtype).view(1, 1, 1)
            th_min_t = torch.tensor(self.th_min, device=device, dtype=dtype).view(1, 1, 1)

        # 5. Compute [-1, 1] sampling coordinates for F.grid_sample(align_corners=True)
        if self.sonar_mode == "polar":
            if self.pixel_convention == "sonarsweep":
                # Match SonarSweep's exact pixel indexing in `models/inverse_warp.py`:
                # map_x = (W_s / hfov) * (theta + hfov/2), normalized by (W_s - 1)
                # map_y = (H_s / d_max) * d_proj,          normalized by (H_s - 1)
                map_x = W_s * (theta_s - th_min_t) / (th_max_t - th_min_t)
                map_y = H_s * (d_proj - self.d_min) / (d_max_t - self.d_min)
                u_norm = (map_x / max(W_s - 1, 1)) * 2.0 - 1.0
                v_norm = (map_y / max(H_s - 1, 1)) * 2.0 - 1.0
            else:
                u_norm = 2.0 * (theta_s - th_min_t) / (th_max_t - th_min_t) - 1.0
                v_norm = 2.0 * (d_proj - self.d_min) / (d_max_t - self.d_min) - 1.0
        else:
            # Cartesian fan image `sonar.png`:
            # Verified convention on SonarSweep dataset:
            #   x_px = W_s / 2 + (H_s / d_max) * x_img,  where x_img = d_proj * sin(theta)
            #   y_px = (H_s / d_max) * z_img,            where z_img = d_proj * cos(theta)
            # In spherical mode: d_proj = d_spherical => (x_img, z_img) = (d_spherical / r_xz) * (X_s, Z_s)
            #                    which restores the exact 1 / cos(phi) radial stretch!
            # In orthographic mode: d_proj = r_xz => (x_img, z_img) = (X_s, Z_s).
            scale = d_proj / r_xz
            x_img = X_s * scale
            z_img = Z_s * scale
            map_x = (W_s * 0.5) + (H_s / d_max_t) * x_img
            map_y = (H_s / d_max_t) * z_img
            u_norm = (map_x / max(W_s - 1, 1)) * 2.0 - 1.0
            v_norm = (map_y / max(H_s - 1, 1)) * 2.0 - 1.0

        grid = torch.stack([u_norm, v_norm], dim=-1).reshape(B, N * H_c, W_c, 2)

        # 6. Physical 3D frustum validity mask & elevation beam-pattern prior
        in_z = (z_i > self.zc_min) & (z_i < self.zc_max) & (Z_s > 0.0)
        in_d = (d_proj >= max(self.d_min, 0.05)) & (d_proj <= d_max_t)
        in_th = (theta_s >= th_min_t) & (theta_s <= th_max_t)
        if self.projection_mode == "spherical":
            in_ph = (phi_s >= self.ph_min) & (phi_s <= self.ph_max)
            valid_bool = in_z & in_d & in_th & in_ph
        else:
            # Orthographic approximation ignores elevation bounds phi
            valid_bool = in_z & in_d & in_th

        valid_mask = valid_bool.to(dtype)

        ph_abs_max = max(abs(self.ph_min), abs(self.ph_max), 1e-6)
        norm_phi = (phi_s / ph_abs_max).clamp(-1.5, 1.5)
        cos_phi = torch.cos(phi_s)
        beam_w = torch.exp(-0.5 * (phi_s / self.beam_sigma) ** 2)

        mask_4d = valid_mask.reshape(B, 1, N, H_c, W_c)
        geo_prior = torch.stack(
            [norm_phi, cos_phi, beam_w, valid_mask], dim=1
        ).reshape(B, 4, N, H_c, W_c)

        z_planes = z_i.reshape(B, N, H_c, W_c)
        euclid_depth_planes = euclid_depth_i.reshape(B, N, H_c, W_c)

        return grid, mask_4d, geo_prior, z_planes, euclid_depth_planes

    def forward(
        self,
        sonar_feat: torch.Tensor,
        K_c: torch.Tensor,
        R_sc: torch.Tensor,
        t_sc: torch.Tensor,
        n_s: torch.Tensor,
        d_planes: torch.Tensor,
        cam_hw: Tuple[int, int],
        d_max_batch: Optional[torch.Tensor] = None,
        hfov_deg_batch: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            sonar_feat: [B, C_s, H_s, W_s] sonar feature map (polar or cartesian fan)
            K_c:        [B, 3, 3] camera intrinsics at `cam_hw` resolution
            R_sc:       [B, 3, 3] Camera -> Sonar rotation
            t_sc:       [B, 3, 1] Camera -> Sonar translation
            n_s:        [B, N, 3] or [1, N, 3] unit plane normals in Sonar frame
            d_planes:   [B, N] or [1, N] plane offsets in Sonar frame (n_s^T P_s = d_i)
            cam_hw:     (H_c, W_c) spatial resolution of camera feature map
        Returns:
            warped_feat:         [B, C_s, N, H_c, W_c]
            geo_prior:           [B, 4,   N, H_c, W_c] ([norm_phi, cos_phi, beam_w, valid_mask])
            z_planes:            [B, N, H_c, W_c]      camera Z_c depth per plane
            euclid_depth_planes: [B, N, H_c, W_c]      Euclidean ray distance ||P_c||_2 per plane
        """
        B, C_s, H_s, W_s = sonar_feat.shape
        H_c, W_c = cam_hw
        N = d_planes.shape[1]
        device, dtype = sonar_feat.device, sonar_feat.dtype

        use_cached = False
        if self.enable_cache:
            key = (B, H_s, W_s, H_c, W_c, N, device, dtype)
            if (
                self._cache_key == key
                and self._cached_tensors is not None
                and self._cached_calib is not None
                and torch.equal(K_c, self._cached_calib[0])
                and torch.equal(R_sc, self._cached_calib[1])
                and torch.equal(t_sc, self._cached_calib[2])
            ):
                use_cached = True
            else:
                self._cached_tensors = self._compute_geometry(
                    B, (H_s, W_s), cam_hw, K_c, R_sc, t_sc, n_s, d_planes,
                    d_max_batch, hfov_deg_batch, device, dtype,
                )
                self._cache_key = key
                self._cached_calib = (K_c.detach().clone(), R_sc.detach().clone(), t_sc.detach().clone())
                use_cached = True

        if use_cached:
            grid, mask_4d, geo_prior, z_planes, euclid_depth_planes = self._cached_tensors
        else:
            grid, mask_4d, geo_prior, z_planes, euclid_depth_planes = self._compute_geometry(
                B, (H_s, W_s), cam_hw, K_c, R_sc, t_sc, n_s, d_planes,
                d_max_batch, hfov_deg_batch, device, dtype,
            )

        warped = F.grid_sample(
            sonar_feat,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        warped = warped.reshape(B, C_s, N, H_c, W_c)

        if self.use_frustum_mask:
            warped = warped * mask_4d

        return warped, geo_prior, z_planes, euclid_depth_planes
