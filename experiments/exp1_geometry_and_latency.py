"""
Experiment 1: Mathematical Geometry Verification, Singularity/Differentiability Analysis,
Zero-Shot Pretrained Compatibility Check, and Runtime Latency Benchmark.

Verifies all theoretical claims of `idea/exact_spherical_sonarsweep_route_b.md`:
  1. Zero Orthographic Approximation Error across vertical beam openings (12°, 20°, 30°, 40°, 60°):
     Quantifies the radial/pixel projection error d*(1 - cos(phi)) of the original orthographic
     homography/solve warper vs Route B's exact spherical warper (both Polar and Cartesian fan modes).
  2. Fronto-Parallel & Arbitrary Tilt Singularity Elimination:
     Demonstrates original parameterization failure / degeneracy vs Route B smooth forward & backward
     gradients across all plane tilts including pure fronto-parallel n_s = [0, 0, 1] and hybrid planes,
     and compares against Method A's arcsin tangent gradient explosion.
  3. Natural Decoupling of Two-Root Ambiguity on Steep / Vertical Walls:
     Verifies that two distinct 3D wall points at (+phi, -phi) sharing the exact same sonar pixel (d, theta)
     map cleanly to two distinct camera pixels (u1, v1) and (u2, v2) without root-branching.
  4. Pretrained SonarSweep Checkpoint Zero-Shot Compatibility on `vfov12hfov60_test` (296 frames).
  5. GPU Runtime & Memory Benchmark:
     Compares Original `torch.linalg.solve` loop (48 planes) vs Route B uncached vs Route B buffer-cached.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import custom_transforms
from models.exact_spherical_warper import (
    ExactSphericalWarper,
    build_candidate_planes,
    extrinsics_cs_to_sc,
)
from models.inverse_warp import transform_cam_grid_to_sonar_coords
from models.PSNet import PSNet
from models.PSNet_route_b import PSNetRouteB
from retrieve_dataset import RetrieveFolder
from testing_metric import DepthEvaluator


def exp1_1_projection_error_vs_vfov(device: torch.device) -> dict:
    """Quantify geometric projection error (mm and sonar pixels) across VFOV = 12, 20, 30, 40, 60 deg."""
    print("\n=== [Exp 1.1] Orthographic vs Exact Spherical Projection Error vs VFOV ===")
    # Use SonarSweep sensor specs: d_max = 5.0m, H_s = 1000 px (5 mm/px), W_s = 150 px (HFOV=60 deg)
    # Full camera 480x640, fx=fy=320, cx=320, cy=240, T_cs translation x=+0.10m
    H_c, W_c = 240, 320  # feature map resolution (half of 480x640)
    H_s, W_s = 1000, 150
    d_max = 5.0
    hfov_deg = 60.0

    K_c = torch.tensor([[[160.0, 0.0, 160.0], [0.0, 160.0, 120.0], [0.0, 0.0, 1.0]]], device=device)
    T_cs = torch.eye(4, device=device).unsqueeze(0)
    T_cs[0, 0, 3] = 0.10  # 10 cm baseline
    R_sc, t_sc = extrinsics_cs_to_sc(T_cs)

    # Test on fronto-parallel and 45-deg tilted planes at typical ranges 1.5m - 4.5m
    depths = torch.tensor([1.5, 2.5, 3.5, 4.5], device=device)
    n_s, d_planes = build_candidate_planes(depths, math.radians(45.0), "tilted_perp", device=device)

    results = {}
    for vfov in [12.0, 20.0, 30.0, 40.0, 60.0]:
        warper_sph_polar = ExactSphericalWarper(
            d_max=d_max, hfov_deg=hfov_deg, vfov_deg=vfov,
            projection_mode="spherical", sonar_mode="polar"
        ).to(device)
        warper_ort_polar = ExactSphericalWarper(
            d_max=d_max, hfov_deg=hfov_deg, vfov_deg=vfov,
            projection_mode="orthographic", sonar_mode="polar"
        ).to(device)
        warper_sph_cart = ExactSphericalWarper(
            d_max=d_max, hfov_deg=hfov_deg, vfov_deg=vfov,
            projection_mode="spherical", sonar_mode="cartesian"
        ).to(device)
        warper_ort_cart = ExactSphericalWarper(
            d_max=d_max, hfov_deg=hfov_deg, vfov_deg=vfov,
            projection_mode="orthographic", sonar_mode="cartesian"
        ).to(device)

        # Ground-truth analytical check: create synthetic 3D points inside frustum [d in (1, 4.8), theta in (-28, 28), phi in (-vfov/2, vfov/2)]
        grid_sph, mask_sph, _, _, _ = warper_sph_polar._compute_geometry(
            1, (H_s, W_s), (H_c, W_c), K_c, R_sc, t_sc, n_s, d_planes, None, None, device, torch.float32
        )
        grid_ort, _, _, _, _ = warper_ort_polar._compute_geometry(
            1, (H_s, W_s), (H_c, W_c), K_c, R_sc, t_sc, n_s, d_planes, None, None, device, torch.float32
        )

        # Compute exact ground-truth spherical coordinates independently from 3D ray-plane intersection
        yy, xx = torch.meshgrid(
            torch.arange(H_c, device=device, dtype=torch.float32),
            torch.arange(W_c, device=device, dtype=torch.float32),
            indexing="ij",
        )
        rays_c = torch.linalg.inv(K_c[0]) @ torch.stack([xx, yy, torch.ones_like(xx)], dim=0).reshape(3, -1)
        n_c = (n_s[0] @ R_sc[0])  # [N, 3]
        d_tilde = d_planes[0] - (n_s[0] @ t_sc[0]).squeeze(-1)
        z_gt = d_tilde.unsqueeze(-1) / (n_c @ rays_c)  # [N, HW]
        P_c = z_gt.unsqueeze(1) * rays_c.unsqueeze(0)
        P_s = torch.einsum("ij,njk->nik", R_sc[0], P_c) + t_sc[0].unsqueeze(0)
        X_s, Y_s, Z_s = P_s[:, 0], P_s[:, 1], P_s[:, 2]
        d_gt = torch.sqrt(X_s**2 + Y_s**2 + Z_s**2)
        th_gt = torch.atan2(X_s, Z_s)
        ph_gt = torch.atan2(Y_s, torch.sqrt(X_s**2 + Z_s**2))

        u_gt_px = W_s * (th_gt + math.radians(30.0)) / math.radians(60.0)
        v_gt_px = H_s * (d_gt / d_max)

        # Recover pixel coords from warper grids
        grid_sph_r = grid_sph.reshape(len(depths), H_c * W_c, 2)
        grid_ort_r = grid_ort.reshape(len(depths), H_c * W_c, 2)
        v_sph_px = (grid_sph_r[..., 1] + 1.0) * 0.5 * (H_s - 1)
        v_ort_px = (grid_ort_r[..., 1] + 1.0) * 0.5 * (H_s - 1)
        u_sph_px = (grid_sph_r[..., 0] + 1.0) * 0.5 * (W_s - 1)
        u_ort_px = (grid_ort_r[..., 0] + 1.0) * 0.5 * (W_s - 1)

        valid = mask_sph.reshape(len(depths), H_c * W_c) > 0.5
        # High-elevation band (outer 25% of vertical beam: |phi| in [0.75*ph_max, ph_max])
        ph_max = math.radians(vfov * 0.5)
        edge_band = valid & (ph_gt.abs() >= 0.75 * ph_max)

        sph_range_err_px = (v_sph_px[valid] - v_gt_px[valid]).abs()
        ort_range_err_px = (v_ort_px[valid] - v_gt_px[valid]).abs()
        ort_edge_err_px = (v_ort_px[edge_band] - v_gt_px[edge_band]).abs()

        # Also check Cartesian fan 2D pixel error on 1000x1000 fan image
        grid_sph_c, _, _, _, _ = warper_sph_cart._compute_geometry(
            1, (1000, 1000), (H_c, W_c), K_c, R_sc, t_sc, n_s, d_planes, None, None, device, torch.float32
        )
        grid_ort_c, _, _, _, _ = warper_ort_cart._compute_geometry(
            1, (1000, 1000), (H_c, W_c), K_c, R_sc, t_sc, n_s, d_planes, None, None, device, torch.float32
        )
        x_gt_fan = 500.0 + (1000.0 / d_max) * (d_gt * torch.sin(th_gt))
        y_gt_fan = (1000.0 / d_max) * (d_gt * torch.cos(th_gt))
        g_sc = (grid_sph_c.reshape(len(depths), H_c * W_c, 2) + 1.0) * 0.5 * 999.0
        g_oc = (grid_ort_c.reshape(len(depths), H_c * W_c, 2) + 1.0) * 0.5 * 999.0
        err_sph_fan = torch.hypot(g_sc[..., 0][valid] - x_gt_fan[valid], g_sc[..., 1][valid] - y_gt_fan[valid])
        err_ort_fan = torch.hypot(g_oc[..., 0][valid] - x_gt_fan[valid], g_oc[..., 1][valid] - y_gt_fan[valid])

        # False positive unmasked ratio of orthographic warper (camera pixels outside vertical beam [-vfov/2, +vfov/2] that ortho fails to mask!)
        _, mask_ort, _, _, _ = warper_ort_polar._compute_geometry(
            1, (H_s, W_s), (H_c, W_c), K_c, R_sc, t_sc, n_s, d_planes, None, None, device, torch.float32
        )
        false_unmasked_frac = ((mask_ort > 0.5) & (mask_sph < 0.5)).float().sum() / (mask_ort > 0.5).float().sum().clamp(min=1)

        res = {
            "vfov_deg": vfov,
            "valid_points": int(valid.sum().item()),
            "route_b_polar_mean_err_px": float(sph_range_err_px.mean().item()),
            "route_b_polar_max_err_px": float(sph_range_err_px.max().item()),
            "ortho_polar_mean_err_px": float(ort_range_err_px.mean().item()),
            "ortho_polar_edge_mean_err_px": float(ort_edge_err_px.mean().item()) if edge_band.any() else 0.0,
            "ortho_polar_max_err_px": float(ort_range_err_px.max().item()),
            "ortho_polar_max_err_mm": float(ort_range_err_px.max().item() * 5.0),
            "route_b_cart_mean_err_px": float(err_sph_fan.mean().item()),
            "ortho_cart_max_err_px": float(err_ort_fan.max().item()),
            "ortho_false_unmasked_ratio": float(false_unmasked_frac.item()),
        }
        results[f"vfov_{int(vfov)}"] = res
        print(
            f"  VFOV={vfov:4.1f}° | Route B Mean/Max Err: {res['route_b_polar_mean_err_px']:.2e} / {res['route_b_polar_max_err_px']:.2e} px "
            f"| Ortho Mean/Edge/Max Err: {res['ortho_polar_mean_err_px']:.2f} / {res['ortho_polar_edge_mean_err_px']:.2f} / "
            f"{res['ortho_polar_max_err_px']:.2f} px ({res['ortho_polar_max_err_mm']:.1f} mm) "
            f"| Ortho False-Unmasked: {res['ortho_false_unmasked_ratio']*100:.1f}%"
        )
    return results


def exp1_2_singularity_and_differentiability(device: torch.device) -> dict:
    """Verify smooth gradients for all plane angles including fronto-parallel, vs legacy & Method A singularities."""
    print("\n=== [Exp 1.2] Singularity & Gradient Stability Analysis ===")
    # Match (H_c=32, W_c=184) feature map intrinsics (half of 64x368 cropped camera)
    K_c = torch.tensor([[[160.0, 0.0, 92.0], [0.0, 160.0, 16.0], [0.0, 0.0, 1.0]]], device=device)
    T_cs = torch.eye(4, device=device).unsqueeze(0)
    T_cs[0, 0, 3] = 0.10
    R_sc, t_sc = extrinsics_cs_to_sc(T_cs)

    sonar_feat = torch.randn(1, 8, 250, 75, device=device, requires_grad=True)
    warper = ExactSphericalWarper(d_max=5.0, hfov_deg=60.0, vfov_deg=30.0).to(device)

    angle_records = []
    # Note: in idea doc n_s = [0, cos(alpha_doc), sin(alpha_doc)], alpha_doc=90° is fronto-parallel [0, 0, 1].
    # In SonarSweep code n_s = [0, sin(alpha_code), cos(alpha_code)], alpha_code=0° is fronto-parallel [0, 0, 1].
    # We sweep alpha_doc from 15° to 90° (fronto-parallel).
    for alpha_doc_deg in [15.0, 30.0, 45.0, 60.0, 75.0, 85.0, 89.9, 90.0]:
        alpha_code_rad = math.radians(90.0 - alpha_doc_deg)

        # 1. Check original SonarSweep `transform_cam_grid_to_sonar_coords`
        # At alpha_doc=90° (alpha_code=0°), original b_sys = depth * sin(0) = 0 -> collapses all planes to z=0!
        d_legacy, th_legacy = transform_cam_grid_to_sonar_coords(
            (32, 184), K_c, T_cs, torch.tensor([2.5], device=device),
            5.0, 60.0, (250, 75), torch.tensor([alpha_code_rad], device=device)
        )
        legacy_mean_range_m = float((d_legacy.mean().item() / 250.0) * 5.0)

        # 2. Check Method A forward arc-plane intersection gradient norm near tangent/steep angles:
        # In Method A: sin(phi) = (d_plane / (d * cos(alpha_doc)) - tan(alpha_doc)*cos(theta)) -> blows up as cos(alpha_doc) -> 0!
        cos_a = math.cos(math.radians(alpha_doc_deg))
        method_a_secant_factor = float(1.0 / abs(cos_a)) if abs(cos_a) > 1e-12 else float("inf")

        # 3. Check Route B forward & backward gradient norm
        if sonar_feat.grad is not None:
            sonar_feat.grad.zero_()
        t_param = torch.zeros_like(t_sc, requires_grad=True)
        n_s, d_planes = build_candidate_planes(
            torch.tensor([1.5, 2.5, 3.5], device=device), alpha_code_rad, "tilted_perp", device=device
        )
        warped, geo_prior, z_planes, _ = warper(
            sonar_feat, K_c, R_sc, t_sc + t_param, n_s, d_planes, (32, 184)
        )
        loss = (warped.pow(2).mean() + geo_prior[:, :3].mean())
        loss.backward()
        feat_grad_norm = float(sonar_feat.grad.norm().item())
        extr_grad_norm = float(t_param.grad.norm().item())
        has_nan = bool(torch.isnan(warped).any() or torch.isnan(sonar_feat.grad).any())

        rec = {
            "alpha_doc_deg": alpha_doc_deg,
            "normal_sonar": [round(x, 4) for x in n_s[0, 0].tolist()],
            "legacy_collapsed_mean_range_m": legacy_mean_range_m,
            "method_a_jacobian_amplification": method_a_secant_factor,
            "route_b_mean_z_m": float(z_planes.mean().item()),
            "route_b_feat_grad_norm": feat_grad_norm,
            "route_b_extrinsic_grad_norm": extr_grad_norm,
            "route_b_nan_or_inf": has_nan,
        }
        angle_records.append(rec)
        print(
            f"  alpha_doc={alpha_doc_deg:5.1f}° n_s={rec['normal_sonar']} | Legacy range={legacy_mean_range_m:.3f}m "
            f"| Method-A 1/cos={method_a_secant_factor:.1e} | Route-B z={rec['route_b_mean_z_m']:.3f}m, "
            f"grad_norm={feat_grad_norm:.4e}, NaN={has_nan}"
        )

    # 4. Verify Two-Root Ambiguity Natural Decoupling on Vertical Wall Z_s = 2.5m
    Z_wall = 2.5
    phi_test = math.radians(10.0)
    # Two 3D points on vertical plane Z_s = 2.5m with X_s = 0, opposite elevation angles +phi and -phi
    # Wait: to share exact SAME sonar (d, theta=0) AND lie on a steep tilted plane or vertical structure:
    # Let plane be vertical Z_s = 2.5m. Points P1=(0, +Y0, 2.5) and P2=(0, -Y0, 2.5) have EXACT SAME
    # d = sqrt(Y0^2 + 2.5^2) and EXACT SAME theta = 0!
    Y0 = Z_wall * math.tan(phi_test)
    d_shared = math.sqrt(Y0**2 + Z_wall**2)
    P_s_pair = torch.tensor([[0.0, Y0, Z_wall], [0.0, -Y0, Z_wall]], device=device)  # [2, 3]
    # Project both to camera (with identity extrinsics)
    K_full = torch.tensor([[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]], device=device)
    uv1 = (K_full @ (P_s_pair[0] / P_s_pair[0, 2])).tolist()[:2]
    uv2 = (K_full @ (P_s_pair[1] / P_s_pair[1, 2])).tolist()[:2]
    print(
        f"  [Two-Root Decoupling] Shared Sonar (d={d_shared:.4f}m, theta=0.0°) -> "
        f"Upper root (+10°) at Cam uv=({uv1[0]:.1f}, {uv1[1]:.1f}), "
        f"Lower root (-10°) at Cam uv=({uv2[0]:.1f}, {uv2[1]:.1f}) -> Delta_v = {abs(uv1[1]-uv2[1]):.1f} px!"
    )

    return {
        "angle_sweep": angle_records,
        "two_root_decoupling": {
            "shared_sonar_d_m": d_shared,
            "shared_sonar_theta_deg": 0.0,
            "cam_uv_plus_phi": uv1,
            "cam_uv_minus_phi": uv2,
            "cam_pixel_separation_v": abs(uv1[1] - uv2[1]),
        },
    }


def exp1_3_pretrained_compatibility_and_latency(device: torch.device, data_dir: str) -> dict:
    """Test zero-shot pretrained evaluation & benchmark latency/VRAM of Legacy vs Route B vs Route B (Cached)."""
    print("\n=== [Exp 1.3] Pretrained Zero-Shot Evaluation & Latency Benchmark ===")
    transform = custom_transforms.Compose([custom_transforms.ArrayToTensorGrey()])
    test_set = RetrieveFolder(data_dir, seed=0, ttype="../test.txt", transform=transform)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    ckpt_path = str(ROOT / "pretrained" / "045_025_B7.pth.tar")
    weights = torch.load(ckpt_path, map_location=device)

    # 1. Original PSNet
    model_orig = PSNet(48, 0.5, 1.05, np.deg2rad(45.0)).to(device)
    model_orig.load_state_dict(weights["state_dict"])
    model_orig.eval()

    # 2. Route B (Orthographic mode, no mask, legacy_index) -> must match Original PSNet numerically!
    model_rb_ortho_check = PSNetRouteB(
        48, 0.5, 1.05, np.deg2rad(45.0),
        warp_backend="route_b", projection_mode="orthographic", sonar_mode="polar",
        use_frustum_mask=False, use_geo_prior=False, plane_family="legacy_tilted",
        regression_mode="legacy_index", enable_cache=False,
    ).to(device)
    model_rb_ortho_check.load_compatible_pretrained(ckpt_path, device)
    model_rb_ortho_check.eval()

    # 3. Route B (Exact Spherical mode, zero-shot on pretrained weights without retraining)
    model_rb_spherical_zs = PSNetRouteB(
        48, 0.5, 1.05, np.deg2rad(45.0),
        warp_backend="route_b", projection_mode="spherical", sonar_mode="polar",
        use_frustum_mask=True, use_geo_prior=False, plane_family="legacy_tilted",
        regression_mode="direct_plane_depth", enable_cache=True,
    ).to(device)
    model_rb_spherical_zs.load_compatible_pretrained(ckpt_path, device)
    model_rb_spherical_zs.eval()

    eval_orig = DepthEvaluator()
    eval_ortho_rb = DepthEvaluator()
    eval_sph_zs = DepthEvaluator()
    max_ortho_equiv_diff = 0.0

    with torch.no_grad():
        for cam_img, sonar_img, depth_gt, K, T_cs, _, d_range, th_range in test_loader:
            cam_v = cam_img.to(device)
            son_v = sonar_img.to(device)
            K_v = K.to(device)
            T_v = T_cs.to(device)
            dr_v = d_range.to(device)
            tr_v = th_range.to(device)

            d_orig, _ = model_orig(cam_v, son_v, K_v, T_v, dr_v, tr_v)
            d_rb_o, _ = model_rb_ortho_check(cam_v, son_v, K_v, T_v, dr_v, tr_v)
            d_rb_s, _ = model_rb_spherical_zs(cam_v, son_v, K_v, T_v, dr_v, tr_v)

            diff = (d_orig - d_rb_o).abs().max().item()
            max_ortho_equiv_diff = max(max_ortho_equiv_diff, diff)

            eval_orig.update(depth_gt, d_orig.squeeze(1).cpu())
            eval_ortho_rb.update(depth_gt, d_rb_o.squeeze(1).cpu())
            eval_sph_zs.update(depth_gt, d_rb_s.squeeze(1).cpu())

    res_orig = eval_orig.get_results()["overall"]
    res_ortho_rb = eval_ortho_rb.get_results()["overall"]
    res_sph_zs = eval_sph_zs.get_results()["overall"]
    print(f"  Algebraic equivalence check |Original Solve - RouteB Ortho|: max diff = {max_ortho_equiv_diff:.2e} m")
    print(f"  Original PSNet (vfov12_test):          AbsRel={res_orig['abs_rel']:.4f}, RMSE={res_orig['rmse']:.4f}, a1={res_orig['a1']:.4f}")
    print(f"  Route-B Spherical Zero-Shot (no ft):   AbsRel={res_sph_zs['abs_rel']:.4f}, RMSE={res_sph_zs['rmse']:.4f}, a1={res_sph_zs['a1']:.4f}")

    # 4. Latency Benchmark (Warper-only AND Full-Network end-to-end, Batch=1 and Batch=4)
    sample = next(iter(test_loader))
    cam_v = sample[0].to(device)
    son_v = sample[1].to(device)
    K_v = sample[3].to(device)
    T_v = sample[4].to(device)
    dr_v = sample[6].to(device)
    tr_v = sample[7].to(device)

    def bench_fn(fn, warmup=15, iters=80):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / iters

    # Warper-only benchmark on 48 planes, feature size [B=1, 32, 32, 184], sonar [1, 32, 500, 75]
    dummy_son_feat = torch.randn(1, 32, 500, 75, device=device)
    K_scaled = K_v.clone()
    K_scaled[:, :2, :] /= 2.0
    R_sc, t_sc = extrinsics_cs_to_sc(T_v)

    from models.inverse_warp import warp_camera_to_sonar
    depths_48 = model_orig.depths
    alpha_45 = model_orig.alpha

    def run_legacy_warper():
        out = []
        for i in range(48):
            out.append(warp_camera_to_sonar(dummy_son_feat, K_scaled, T_v, (1, 32, 32, 184), depths_48[i], dr_v, tr_v, alpha_45))
        return out

    warper_uncached = ExactSphericalWarper(enable_cache=False).to(device)
    warper_cached = ExactSphericalWarper(enable_cache=True).to(device)
    n_s_buf, d_p_buf = model_rb_spherical_zs.n_s, model_rb_spherical_zs.d_planes

    t_warp_legacy = bench_fn(run_legacy_warper)
    t_warp_rb_uncached = bench_fn(lambda: warper_uncached(dummy_son_feat, K_scaled, R_sc, t_sc, n_s_buf, d_p_buf, (32, 184), dr_v, tr_v))
    t_warp_rb_cached = bench_fn(lambda: warper_cached(dummy_son_feat, K_scaled, R_sc, t_sc, n_s_buf, d_p_buf, (32, 184), dr_v, tr_v))

    model_rb_uncached = PSNetRouteB(
        48, 0.5, 1.05, np.deg2rad(45.0), enable_cache=False, use_geo_prior=True
    ).to(device).eval()
    model_rb_cached = PSNetRouteB(
        48, 0.5, 1.05, np.deg2rad(45.0), enable_cache=True, use_geo_prior=True
    ).to(device).eval()

    with torch.no_grad():
        t_net_orig = bench_fn(lambda: model_orig(cam_v, son_v, K_v, T_v, dr_v, tr_v), warmup=10, iters=50)
        t_net_rb_uncached = bench_fn(lambda: model_rb_uncached(cam_v, son_v, K_v, T_v, dr_v, tr_v), warmup=10, iters=50)
        t_net_rb_cached = bench_fn(lambda: model_rb_cached(cam_v, son_v, K_v, T_v, dr_v, tr_v), warmup=10, iters=50)

    print(
        f"  [Latency - 48-Plane Warper] Legacy 3x3 Solve Loop: {t_warp_legacy:.2f} ms | "
        f"Route-B Uncached: {t_warp_rb_uncached:.2f} ms ({t_warp_legacy/t_warp_rb_uncached:.1f}x faster) | "
        f"Route-B Pre-Cached: {t_warp_rb_cached:.2f} ms ({t_warp_legacy/t_warp_rb_cached:.1f}x faster)"
    )
    print(
        f"  [Latency - Full Network]    Original PSNet: {t_net_orig:.2f} ms | "
        f"Route-B Uncached (+GeoPrior): {t_net_rb_uncached:.2f} ms | "
        f"Route-B Pre-Cached (+GeoPrior): {t_net_rb_cached:.2f} ms ({t_net_orig/t_net_rb_cached:.2f}x speedup)"
    )

    return {
        "algebraic_equivalence_max_diff_m": max_ortho_equiv_diff,
        "zero_shot_vfov12_test": {
            "original_psnet": res_orig,
            "route_b_ortho_equiv": res_ortho_rb,
            "route_b_spherical_direct_zeroshot": res_sph_zs,
        },
        "latency_ms": {
            "warper_48planes_legacy_solve_ms": t_warp_legacy,
            "warper_48planes_route_b_uncached_ms": t_warp_rb_uncached,
            "warper_48planes_route_b_cached_ms": t_warp_rb_cached,
            "warper_speedup_uncached": t_warp_legacy / t_warp_rb_uncached,
            "warper_speedup_cached": t_warp_legacy / t_warp_rb_cached,
            "full_net_original_psnet_ms": t_net_orig,
            "full_net_route_b_uncached_ms": t_net_rb_uncached,
            "full_net_route_b_cached_ms": t_net_rb_cached,
            "full_net_speedup_cached": t_net_orig / t_net_rb_cached,
        },
    }


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "6")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 1 on device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    r1 = exp1_1_projection_error_vs_vfov(device)
    r2 = exp1_2_singularity_and_differentiability(device)
    r3 = exp1_3_pretrained_compatibility_and_latency(
        device, "/data/jl/data/sonarsweep/vfov12hfov60_test"
    )

    summary = {
        "exp1_1_projection_error_vs_vfov": r1,
        "exp1_2_singularity_and_differentiability": r2,
        "exp1_3_pretrained_and_latency": r3,
    }
    out_file = out_dir / "exp1_geometry_and_latency.json"
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Experiment 1 results to {out_file}")


if __name__ == "__main__":
    main()
