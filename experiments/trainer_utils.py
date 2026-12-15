"""
Shared Training & Detailed Stratified Evaluation Utilities for Route B Experiments.

Computes standard SonarSweep depth metrics (AbsRel, AbsDiff, SqRel, RMSE, RMSE_log, a1, a2, a3)
globally AND stratified across:
  - In-Frustum pixels (|phi_gt| <= vfov/2, |theta_gt| <= hfov/2)
  - High-Elevation Outer-Beam pixels (0.5 * vfov/2 <= |phi_gt| <= vfov/2)
  - Far-Range pixels (depth_gt >= 2.5 m)
  - Out-of-Frustum Camera pixels (|phi_gt| > vfov/2)
  - Vertical/Steep Structure pixels vs Sloped Seabed pixels (via 3D surface normal estimation)
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def seed_everything(seed: int = 42):
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metric_dict(gt: torch.Tensor, pred: torch.Tensor) -> Optional[Dict[str, float]]:
    """Compute depth metrics on 1D valid tensors `gt` and `pred`."""
    if gt.numel() == 0:
        return None
    pred = pred.clamp(min=1e-3)
    thresh = torch.maximum(gt / pred, pred / gt)
    a1 = (thresh < 1.25).float().mean().item()
    a2 = (thresh < 1.25 ** 2).float().mean().item()
    a3 = (thresh < 1.25 ** 3).float().mean().item()

    diff = torch.abs(gt - pred)
    abs_diff = diff.mean().item()
    abs_rel = (diff / gt).mean().item()
    sq_rel = (((gt - pred) ** 2) / gt).mean().item()
    rmse = torch.sqrt(torch.mean((gt - pred) ** 2)).item()
    rmse_log = torch.sqrt(torch.mean((torch.log(gt) - torch.log(pred)) ** 2)).item()

    return {
        "abs_rel": abs_rel,
        "abs_diff": abs_diff,
        "sq_rel": sq_rel,
        "rmse": rmse,
        "rmse_log": rmse_log,
        "a1": a1,
        "a2": a2,
        "a3": a3,
        "num_pixels": int(gt.numel()),
    }


@torch.no_grad()
def evaluate_stratified(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    min_depth: float = 0.5,
    max_depth: float = 4.5,
    vfov_deg: float = 12.0,
    hfov_deg: float = 60.0,
    border_crop: Tuple[int, int] = (4, 20),
) -> Dict[str, Dict[str, float]]:
    """Evaluate a depth model overall and across physical geometric strata."""
    model.eval()
    buckets = {
        "overall": [],
        "in_frustum": [],
        "high_elevation_edge": [],
        "mid_low_elevation": [],
        "out_of_frustum": [],
        "far_range_gt2m": [],
        "vertical_structures": [],
        "sloped_seabed": [],
    }

    ph_max = math.radians(vfov_deg * 0.5)
    th_max = math.radians(hfov_deg * 0.5)
    bh, bw = border_crop

    for batch in loader:
        cam_img, son_img, depth_gt, K, T_cs, d_range, th_range = batch[:7]
        cam_v = cam_img.to(device, non_blocking=True)
        son_v = son_img.to(device, non_blocking=True)
        gt_all = depth_gt.to(device, non_blocking=True)
        K_v = K.to(device, non_blocking=True)
        T_v = T_cs.to(device, non_blocking=True)
        dr_v = d_range.to(device, non_blocking=True)
        tr_v = th_range.to(device, non_blocking=True)

        pred_depth, _ = model(cam_v, son_v, K_v, T_v, dr_v, tr_v)
        pred_all = pred_depth.squeeze(1)  # [B, H, W] on GPU

        B, H, W = gt_all.shape
        yy, xx = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )

        for b in range(B):
            gt_b = gt_all[b]
            pr_b = pred_all[b]
            Kb = K_v[b]
            Tb = T_v[b]

            valid = torch.isfinite(gt_b) & (gt_b >= min_depth) & (gt_b <= max_depth)
            if bh > 0:
                valid[:bh, :] = False
                valid[-bh:, :] = False
            if bw > 0:
                valid[:, :bw] = False
                valid[:, -bw:] = False
            if not valid.any():
                continue

            # Back-project ground-truth 3D points to Sonar frame to get true (d, theta, phi) & surface normals
            rx = (xx - Kb[0, 2]) / Kb[0, 0]
            ry = (yy - Kb[1, 2]) / Kb[1, 1]
            ray_norm = torch.sqrt(rx * rx + ry * ry + 1.0)
            zc = torch.where(valid, gt_b / ray_norm, torch.zeros_like(gt_b))
            Pc = torch.stack([rx * zc, ry * zc, zc], dim=-1)  # [H, W, 3]

            R_cs = Tb[:3, :3]
            t_cs = Tb[:3, 3]
            Ps = (Pc - t_cs) @ R_cs
            Xs, Ys, Zs = Ps[..., 0], Ps[..., 1], Ps[..., 2]
            r_xz = torch.sqrt(Xs * Xs + Zs * Zs + 1e-8)
            theta = torch.atan2(Xs, Zs)
            phi = torch.atan2(Ys, r_xz)

            # Estimate 3D surface orientation in sonar frame via finite differences on Ps
            # Vertical structures have surface normal predominantly horizontal (|n_y| small, |n_z| or |n_x| large)
            dPx = torch.zeros_like(Ps)
            dPy = torch.zeros_like(Ps)
            dPx[:, 1:-1] = Ps[:, 2:] - Ps[:, :-2]
            dPy[1:-1, :] = Ps[2:, :] - Ps[:-2, :]
            normal_s = torch.linalg.cross(dPx, dPy, dim=-1)
            norm_len = torch.linalg.norm(normal_s, dim=-1, keepdim=True).clamp(min=1e-6)
            normal_unit = normal_s / norm_len
            # |ny| < 0.45 => steep/vertical surface (tilt > ~63 deg from horizontal); |ny| >= 0.45 => floor/sloped seabed
            grad_valid = valid.clone()
            grad_valid[0, :] = False
            grad_valid[-1, :] = False
            grad_valid[:, 0] = False
            grad_valid[:, -1] = False
            # Also ignore depth discontinuity jump edges (>0.3m neighbor jump)
            zc_dx = torch.zeros_like(zc)
            zc_dy = torch.zeros_like(zc)
            zc_dx[:, 1:-1] = (zc[:, 2:] - zc[:, :-2]).abs()
            zc_dy[1:-1, :] = (zc[2:, :] - zc[:-2, :]).abs()
            smooth_surf = grad_valid & (zc_dx < 0.25) & (zc_dy < 0.25)

            is_vertical = smooth_surf & (normal_unit[..., 1].abs() < 0.45)
            is_seabed = smooth_surf & (normal_unit[..., 1].abs() >= 0.45)

            in_frust = valid & (theta.abs() <= th_max) & (phi.abs() <= ph_max)
            high_elev = in_frust & (phi.abs() >= 0.5 * ph_max)
            low_elev = in_frust & (phi.abs() < 0.5 * ph_max)
            out_frust = valid & (phi.abs() > ph_max)
            far_mask = in_frust & (gt_b >= 2.0)

            masks = {
                "overall": valid,
                "in_frustum": in_frust,
                "high_elevation_edge": high_elev,
                "mid_low_elevation": low_elev,
                "out_of_frustum": out_frust,
                "far_range_gt2m": far_mask,
                "vertical_structures": is_vertical & in_frust,
                "sloped_seabed": is_seabed & in_frust,
            }
            for k, m in masks.items():
                if m.sum().item() >= 20:
                    md = compute_metric_dict(gt_b[m], pr_b[m])
                    if md is not None:
                        buckets[k].append(md)

    summary = {}
    metric_keys = ("abs_rel", "abs_diff", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3")
    for k, records in buckets.items():
        if not records:
            continue
        # Pixel-count weighted or per-sample average (SonarSweep uses per-sample average; we report per-sample mean + total pixels)
        avg = {mk: float(np.mean([r[mk] for r in records])) for mk in metric_keys}
        avg["num_samples"] = len(records)
        avg["total_pixels"] = int(sum(r["num_pixels"] for r in records))
        summary[k] = avg
    return summary


def train_and_evaluate_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: Optional[DataLoader],
    device: torch.device,
    epochs: int = 12,
    lr: float = 3e-4,
    min_depth: float = 0.5,
    max_depth: float = 4.8,
    eval_max_depth: float = 4.5,
    vfov_deg: float = 12.0,
    hfov_deg: float = 60.0,
    border_crop: Tuple[int, int] = (4, 20),
    save_ckpt_path: Optional[str] = None,
    tag: str = "model",
) -> Dict:
    """Train a model with Smooth-L1 multi-stage supervision and CosineAnnealingLR, picking best val RMSE."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    best_val_rmse = float("inf")
    best_state = None
    history = []

    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            cam_img, son_img, depth_gt, K, T_cs, d_range, th_range = batch[:7]
            cam_v = cam_img.to(device, non_blocking=True)
            son_v = son_img.to(device, non_blocking=True)
            gt_v = depth_gt.to(device, non_blocking=True)
            K_v = K.to(device, non_blocking=True)
            T_v = T_cs.to(device, non_blocking=True)
            dr_v = d_range.to(device, non_blocking=True)
            tr_v = th_range.to(device, non_blocking=True)

            mask = torch.isfinite(gt_v) & (gt_v >= min_depth) & (gt_v <= max_depth)
            bh, bw = border_crop
            if bh > 0:
                mask[:, :bh, :] = False
                mask[:, -bh:, :] = False
            if bw > 0:
                mask[:, :, :bw] = False
                mask[:, :, -bw:] = False
            if not mask.any():
                continue

            out_depths = model(cam_v, son_v, K_v, T_v, dr_v, tr_v)
            loss = 0.0
            for idx, d_pred in enumerate(out_depths):
                d_sq = d_pred.squeeze(1)
                w = 0.7 ** (len(out_depths) - idx - 1)
                loss = loss + w * F.smooth_l1_loss(d_sq[mask], gt_v[mask])

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = ep_loss / max(n_batches, 1)

        # Evaluate on validation set at key epochs or final epochs
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            val_metrics = evaluate_stratified(
                model, val_loader, device,
                min_depth=min_depth, max_depth=eval_max_depth,
                vfov_deg=vfov_deg, hfov_deg=hfov_deg, border_crop=border_crop,
            )
            key_bucket = "in_frustum" if "in_frustum" in val_metrics else "overall"
            val_rmse = val_metrics[key_bucket]["rmse"]
            val_absrel = val_metrics[key_bucket]["abs_rel"]
            history.append({
                "epoch": ep,
                "train_loss": avg_loss,
                "val_in_frustum_rmse": val_rmse,
                "val_in_frustum_abs_rel": val_absrel,
                "val_overall_rmse": val_metrics["overall"]["rmse"],
            })
            print(
                f"  [{tag}] Ep {ep:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
                f"val({key_bucket}) AbsRel={val_absrel:.4f}, RMSE={val_rmse:.4f} | "
                f"elapsed={time.time()-t_start:.1f}s",
                flush=True,
            )
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        if save_ckpt_path is not None:
            torch.save({"state_dict": best_state}, save_ckpt_path)

    final_val = evaluate_stratified(
        model, val_loader, device,
        min_depth=min_depth, max_depth=eval_max_depth,
        vfov_deg=vfov_deg, hfov_deg=hfov_deg, border_crop=border_crop,
    )
    final_test = None
    if test_loader is not None:
        final_test = evaluate_stratified(
            model, test_loader, device,
            min_depth=min_depth, max_depth=eval_max_depth,
            vfov_deg=vfov_deg, hfov_deg=hfov_deg, border_crop=border_crop,
        )

    return {
        "tag": tag,
        "best_val_in_frustum_rmse": best_val_rmse,
        "train_time_sec": time.time() - t_start,
        "history": history,
        "val_metrics": final_val,
        "test_metrics": final_test,
    }
