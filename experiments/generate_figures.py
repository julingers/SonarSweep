"""
Generate quantitative summary plots and qualitative depth/error visualizations
for the Exact Spherical Inverse Plane Sweeping (Route B) experiments.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.exp4_pitched_rig_turbidity import PitchedTurbidWideFLSDataset
from experiments.wide_fls_dataset import (
    RealSonarSweepDataset,
    WideApertureFLSDataset,
    get_official_test_dirs,
)
from models.PSNet_route_b import PSNetRouteB


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def plot_fig1_geometry_and_latency(res_dir: Path, fig_dir: Path):
    exp1 = load_json(res_dir / "exp1_geometry_and_latency.json")
    if not exp1:
        return

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=180)

    # Panel 1: Projection Error vs VFOV
    ax = axes[0]
    p1 = exp1["exp1_1_projection_error_vs_vfov"]
    vfovs = [p1[k]["vfov_deg"] for k in sorted(p1.keys(), key=lambda x: int(x.split("_")[1]))]
    ort_mean = [p1[f"vfov_{int(v)}"]["ortho_polar_mean_err_px"] * 5.0 for v in vfovs]
    ort_edge = [p1[f"vfov_{int(v)}"]["ortho_polar_edge_mean_err_px"] * 5.0 for v in vfovs]
    ort_max = [p1[f"vfov_{int(v)}"]["ortho_polar_max_err_mm"] for v in vfovs]
    rb_max = [p1[f"vfov_{int(v)}"]["route_b_polar_max_err_px"] * 5.0 for v in vfovs]

    ax.plot(vfovs, ort_max, "o--", color="#d62728", lw=2, label="Ortho Max Error (mm)")
    ax.plot(vfovs, ort_edge, "s-", color="#ff7f0e", lw=2, label="Ortho Outer-Beam Mean (mm)")
    ax.plot(vfovs, ort_mean, "^-", color="#e377c2", lw=1.8, label="Ortho Overall Mean (mm)")
    ax.plot(vfovs, rb_max, "D-", color="#1f77b4", lw=2.4, label="Route B Max Error (<0.001 mm)")
    ax.set_xlabel("Vertical Beam Aperture VFOV (deg)")
    ax.set_ylabel("Range Projection Error (mm)")
    ax.set_title("(a) Geometric Warp Error vs. FLS VFOV")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Singularity & Gradient Stability across Plane Tilt alpha_doc
    ax = axes[1]
    sweep = exp1["exp1_2_singularity_and_differentiability"]["angle_sweep"]
    angs = [r["alpha_doc_deg"] for r in sweep]
    meth_a = [min(r["method_a_jacobian_amplification"], 800.0) for r in sweep]
    rb_grad = [r["route_b_feat_grad_norm"] * 1e3 for r in sweep]

    ax2 = ax.twinx()
    l1 = ax.plot(angs, meth_a, "o--", color="#d62728", lw=2, label="Method A Jacobian (1/cos α)")
    l2 = ax2.plot(angs, rb_grad, "s-", color="#1f77b4", lw=2.2, label="Route B Grad Norm (×10⁻³)")
    ax.set_yscale("log")
    ax.set_xlabel("Plane Tilt Angle α_doc (deg, 90° = Fronto-Parallel)")
    ax.set_ylabel("Method A Jacobian Amplification (log)", color="#d62728")
    ax2.set_ylabel("Route B Feature Grad Norm (×10⁻³)", color="#1f77b4")
    ax.set_title("(b) Fronto-Parallel Singularity Elimination")
    ax.grid(True, alpha=0.3)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.5)

    # Panel 3: GPU Runtime Latency Benchmark
    ax = axes[2]
    lat = exp1["exp1_3_pretrained_and_latency"]["latency_ms"]
    categories = ["48-Plane Warper", "Full PSNet End-to-End"]
    legacy_vals = [lat["warper_48planes_legacy_solve_ms"], lat["full_net_original_psnet_ms"]]
    rb_uncached = [lat["warper_48planes_route_b_uncached_ms"], lat["full_net_route_b_uncached_ms"]]
    rb_cached = [lat["warper_48planes_route_b_cached_ms"], lat["full_net_route_b_cached_ms"]]

    x = np.arange(len(categories))
    w = 0.25
    b1 = ax.bar(x - w, legacy_vals, width=w, color="#7f7f7f", label="Original (3×3 Solve Loop)")
    b2 = ax.bar(x, rb_uncached, width=w, color="#2ca02c", label="Route B (Uncached)")
    b3 = ax.bar(x + w, rb_cached, width=w, color="#1f77b4", label="Route B (Pre-Cached)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("GPU Latency on RTX 4090 (ms)")
    ax.set_title("(c) Inference Latency & Pre-Caching Speedup")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(legacy_vals) * 1.18)

    fig.tight_layout()
    out_path = fig_dir / "fig1_geometry_and_latency.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_fig2_ablations(res_dir: Path, fig_dir: Path):
    r2a = {}
    for p in sorted(res_dir.glob("exp2a_vfov_*.json")):
        r2a.update(load_json(p))
    if r2a:
        (res_dir / "exp2a_vfov_sweep.json").write_text(json.dumps(r2a, indent=2))

    r4 = {}
    for p in sorted(res_dir.glob("exp4_pitched_turbid_vfov_*.json")):
        r4.update(load_json(p))
    if r4:
        (res_dir / "exp4_pitched_turbid_sweep.json").write_text(json.dumps(r4, indent=2))

    r2c = load_json(res_dir / "exp2c_mask_prior_clutter.json")
    r3a = load_json(res_dir / "exp3a_real_sonarsweep.json")
    r3b = load_json(res_dir / "exp3b_plane_families.json")

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.5), dpi=180)

    # (a) Realistic Pitched Camera-Sonar Rig (±15°) + Turbid Vision across VFOVs (or Exp 2A fallback)
    ax = axes[0, 0]
    src = r4 if len(r4) >= 3 else r2a
    vfovs = [v for v in [12, 20, 30, 40] if f"vfov_{v}" in src]
    if vfovs:
        def gm(v, mname, split="val_metrics", bucket="in_frustum", metric="rmse"):
            return src[f"vfov_{v}"][mname][split][bucket][metric]

        ax.plot(vfovs, [gm(v, "ortho_baseline", "val_metrics", "in_frustum") for v in vfovs],
                "o--", color="#d62728", lw=2, label="Ortho Baseline (In-Frustum Val)")
        ax.plot(vfovs, [gm(v, "route_b_spherical_geom", "val_metrics", "in_frustum") for v in vfovs],
                "s-", color="#2ca02c", lw=2, label="Route B Geom+Mask (In-Frustum Val)")
        ax.plot(vfovs, [gm(v, "route_b_spherical_full", "val_metrics", "in_frustum") for v in vfovs],
                "D-", color="#1f77b4", lw=2.4, label="Route B Full + Beam Prior (In-Frustum Val)")

        ax.plot(vfovs, [gm(v, "ortho_baseline", "val_metrics", "high_elevation_edge") for v in vfovs],
                "o:", color="#d62728", alpha=0.75, lw=1.8, label="Ortho Baseline (Outer-Beam |φ|>φ_max/2)")
        ax.plot(vfovs, [gm(v, "route_b_spherical_full", "val_metrics", "high_elevation_edge") for v in vfovs],
                "D:", color="#1f77b4", alpha=0.85, lw=2.0, label="Route B Full (Outer-Beam |φ|>φ_max/2)")
        ax.set_xticks(vfovs)
        ax.set_xlabel("FLS Vertical Beam Aperture VFOV (deg)")
        ax.set_ylabel("RMSE (m) ↓")
        title_a = "(a) Wide-VFOV Ablation (Pitched Rig ±15° & Turbid Vision)" if len(r4) >= 3 else "(a) Wide-VFOV Geometry Model Ablation"
        ax.set_title(title_a)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    # (b) Untouched Real SonarSweep Official Test Benchmark (`vfov12hfov60_test`, 296 frames)
    ax = axes[0, 1]
    exp1 = load_json(res_dir / "exp1_geometry_and_latency.json")
    if r3a and exp1:
        items = []
        zs = exp1["exp1_3_pretrained_and_latency"]["zero_shot_vfov12_test"]
        if "real_polar_ortho_scratch" in r3a and "real_polar_route_b_scratch" in r3a:
            items.append(("Polar Scratch\n(Ortho)", r3a["real_polar_ortho_scratch"]["test_metrics"]["overall"]["rmse"], "#d6616b"))
            items.append(("Polar Scratch\n(Route B)", r3a["real_polar_route_b_scratch"]["test_metrics"]["overall"]["rmse"], "#1f77b4"))
        if "real_cartesian_ortho_scratch" in r3a and "real_cartesian_route_b_scratch" in r3a:
            items.append(("Cart Scratch\n(Ortho)", r3a["real_cartesian_ortho_scratch"]["test_metrics"]["overall"]["rmse"], "#e7969c"))
            items.append(("Cart Scratch\n(Route B)", r3a["real_cartesian_route_b_scratch"]["test_metrics"]["overall"]["rmse"], "#6baed6"))
        items.append(("Pretrained\n(Orig PSNet)", zs["original_psnet"]["rmse"], "#7f7f7f"))
        items.append(("Pretrained\n(Route B 0-Shot)", zs["route_b_spherical_direct_zeroshot"]["rmse"], "#2ca02c"))
        if "real_polar_route_b_finetune" in r3a:
            items.append(("Fine-Tuned\n(Route B)", r3a["real_polar_route_b_finetune"]["test_metrics"]["overall"]["rmse"], "#08519c"))

        x = np.arange(len(items))
        bars = ax.bar(x, [it[1] for it in items], width=0.58, color=[it[2] for it in items])
        ax.set_xticks(x)
        ax.set_xticklabels([it[0] for it in items], fontsize=8)
        ax.set_ylabel("Official Test Set RMSE (m) ↓")
        ax.set_title("(b) Official Real SonarSweep Benchmark (vfov12hfov60_test)")
        ax.grid(True, axis="y", alpha=0.3)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_ylim(0, max(it[1] for it in items) * 1.18)

    # (c) Stepwise Frustum Mask & Beam Prior under High Acoustic Clutter (Test Generalization)
    ax = axes[1, 0]
    if r2c:
        steps = [
            ("step0_ortho_nomask", "Ortho\n(No φ Mask)"),
            ("step1_spherical_warponly", "Spherical\n(No Mask/Prior)"),
            ("step2_spherical_mask", "Spherical+Mask\n(No Prior Ch)"),
            ("step3_spherical_mask_beamprior", "Route B Full\n(Mask + Beam G^i)"),
        ]
        avail_s = [(k, lbl) for k, lbl in steps if k in r2c]
        in_rmse = [r2c[k]["test_metrics"]["in_frustum"]["rmse"] for k, _ in avail_s]
        ed_rmse = [r2c[k]["test_metrics"]["high_elevation_edge"]["rmse"] for k, _ in avail_s]
        x = np.arange(len(avail_s))
        w = 0.34
        b1 = ax.bar(x - w / 2, in_rmse, width=w, color="#1f77b4", label="In-Frustum Test RMSE (m)")
        b2 = ax.bar(x + w / 2, ed_rmse, width=w, color="#ff7f0e", label="Outer-Beam Edge Test RMSE (m)")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in avail_s], fontsize=8.5)
        ax.set_ylabel("Test RMSE under High Clutter (m) ↓")
        ax.set_title("(c) Mask & Beam-Pattern Prior Disambiguation (High Clutter)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
        ax.set_ylim(0, max(ed_rmse) * 1.18)

    # (d) Candidate Plane Family Extension across Seabed vs Vertical Structures
    ax = axes[1, 1]
    if r3b:
        fams = [
            ("tilted_45deg_only", "Tilted 45° Only\n(Seabed Biased)"),
            ("fronto_parallel_90deg_only", "Fronto-Parallel 90°\n(Orig. Singular!)"),
            ("hybrid_tilted_plus_fronto", "Hybrid H+V Planes\n(18 Tilted + 18 Fronto)"),
        ]
        avail_f = [(k, lbl) for k, lbl in fams if k in r3b]
        all_r = [r3b[k]["test_metrics"]["in_frustum"]["rmse"] for k, _ in avail_f]
        bed_r = [r3b[k]["test_metrics"]["sloped_seabed"]["rmse"] for k, _ in avail_f]
        vert_r = [r3b[k]["test_metrics"]["vertical_structures"]["rmse"] for k, _ in avail_f]
        x = np.arange(len(avail_f))
        w = 0.25
        b1 = ax.bar(x - w, all_r, width=w, color="#1f77b4", label="Overall In-Frustum")
        b2 = ax.bar(x, bed_r, width=w, color="#2ca02c", label="Sloped Seabed")
        b3 = ax.bar(x + w, vert_r, width=w, color="#ff7f0e", label="Steep/Vertical Structures")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in avail_f], fontsize=8.5)
        ax.set_ylabel("Unseen Test Set RMSE (m) ↓")
        ax.set_title("(d) Candidate Plane Family Extension (VFOV = 30°)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_ylim(0, max(vert_r + all_r) * 1.18)

    fig.tight_layout()
    out_path = fig_dir / "fig2_wide_vfov_and_ablations.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


@torch.no_grad()
def plot_fig3_qualitative(res_dir: Path, fig_dir: Path):
    ckpt_dir = res_dir / "checkpoints"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dirs = get_official_test_dirs()

    # Prefer Exp 4 (VFOV=30° or 40° pitched+turbid) or Exp 3A (Real Polar Scratch) for crisp visual comparison
    ort_4 = ckpt_dir / "4_vfov_30_ortho_baseline.pth"
    rb_4 = ckpt_dir / "4_vfov_30_route_b_spherical_full.pth"
    ort_3a = ckpt_dir / "3A_real_polar_ortho_scratch.pth"
    rb_3a = ckpt_dir / "3A_real_polar_route_b_scratch.pth"

    rows_data = []

    if ort_3a.exists() and rb_3a.exists():
        m_ort = PSNetRouteB(48, 0.5, 1.05, np.deg2rad(45.0), vfov_deg=12.0,
                            projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False).to(device).eval()
        m_ort.load_state_dict(torch.load(ort_3a, map_location=device)["state_dict"])
        m_rb = PSNetRouteB(48, 0.5, 1.05, np.deg2rad(45.0), vfov_deg=12.0,
                           projection_mode="spherical", use_frustum_mask=True, use_geo_prior=True).to(device).eval()
        m_rb.load_state_dict(torch.load(rb_3a, map_location=device)["state_dict"])
        ds_real = RealSonarSweepDataset(test_dirs, sonar_mode="polar")
        for idx in [12, 145]:
            cam, son, gt, K, T, dr, tr = ds_real[idx]
            po, _ = m_ort(cam[None].to(device), son[None].to(device), K[None].to(device), T[None].to(device), dr[None].to(device), tr[None].to(device))
            pr, _ = m_rb(cam[None].to(device), son[None].to(device), K[None].to(device), T[None].to(device), dr[None].to(device), tr[None].to(device))
            rows_data.append((f"Real Test #{idx} (VFOV=12°)", cam[0].numpy(), gt.numpy(), po[0, 0].cpu().numpy(), pr[0, 0].cpu().numpy()))

    if ort_4.exists() and rb_4.exists():
        m_ort4 = PSNetRouteB(36, 0.35, 1.08, np.deg2rad(45.0), vfov_deg=30.0, plane_family="fronto_parallel",
                             projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False).to(device).eval()
        m_ort4.load_state_dict(torch.load(ort_4, map_location=device)["state_dict"])
        m_rb4 = PSNetRouteB(36, 0.35, 1.08, np.deg2rad(45.0), vfov_deg=30.0, plane_family="fronto_parallel",
                            projection_mode="spherical", use_frustum_mask=True, use_geo_prior=True).to(device).eval()
        m_rb4.load_state_dict(torch.load(rb_4, map_location=device)["state_dict"])
        from experiments.wide_fls_dataset import get_trajectory_splits
        _, val_dirs = get_trajectory_splits(max_train=480, max_val=120)
        ds_p4 = PitchedTurbidWideFLSDataset(val_dirs, vfov_deg=30.0, seed_offset=5000)
        for idx in [15, 68]:
            cam, son, gt, K, T, dr, tr = ds_p4[idx]
            po, _ = m_ort4(cam[None].to(device), son[None].to(device), K[None].to(device), T[None].to(device), dr[None].to(device), tr[None].to(device))
            pr, _ = m_rb4(cam[None].to(device), son[None].to(device), K[None].to(device), T[None].to(device), dr[None].to(device), tr[None].to(device))
            # Compute active sonar vertical frustum mask on GT so in-beam comparison is highlighted clearly
            H, W = gt.shape
            yy, xx = np.indices((H, W), dtype=np.float32)
            rx, ry = (xx - K[0, 2].item()) / K[0, 0].item(), (yy - K[1, 2].item()) / K[1, 1].item()
            zc = gt.numpy() / np.sqrt(rx**2 + ry**2 + 1.0)
            Pc = np.stack([rx * zc, ry * zc, zc], axis=-1)
            Ps = (Pc - T[:3, 3].numpy()) @ T[:3, :3].numpy()
            phi = np.rad2deg(np.arctan2(Ps[..., 1], np.sqrt(Ps[..., 0]**2 + Ps[..., 2]**2 + 1e-8)))
            theta = np.rad2deg(np.arctan2(Ps[..., 0], Ps[..., 2]))
            gt_masked = np.where((np.abs(phi) <= 15.0) & (np.abs(theta) <= 30.0), gt.numpy(), np.nan)
            rows_data.append((f"Pitched±15°+Turbid #{idx} (VFOV=30°)", cam[0].numpy(), gt_masked, po[0, 0].cpu().numpy(), pr[0, 0].cpu().numpy()))

    if not rows_data:
        return

    fig, axes = plt.subplots(
        len(rows_data), 5,
        figsize=(16.5, 9.2),
        gridspec_kw={"height_ratios": [1.0, 1.0, 2.2, 2.2]},
        dpi=180,
    )
    if len(rows_data) == 1:
        axes = axes[None, :]

    for row, (label, cam_np, gt_np, p_ort, p_rb) in enumerate(rows_data):
        valid = np.isfinite(gt_np) & (gt_np >= 0.5) & (gt_np <= 4.5)
        err_ort = np.where(valid, np.abs(p_ort - gt_np), np.nan)
        err_rb = np.where(valid, np.abs(p_rb - gt_np), np.nan)
        mae_ort = float(np.nanmean(err_ort))
        mae_rb = float(np.nanmean(err_rb))

        axes[row, 0].imshow(cam_np, cmap="gray")
        axes[row, 0].set_title(f"{label}\nCamera Input", fontsize=9.5)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(np.where(valid, gt_np, np.nan), cmap="turbo", vmin=0.8, vmax=3.2)
        axes[row, 1].set_title("Ground-Truth Depth (m)", fontsize=9.5)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(np.where(valid, p_rb, np.nan), cmap="turbo", vmin=0.8, vmax=3.2)
        axes[row, 2].set_title("Route B Exact Spherical Pred", fontsize=9.5)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(err_ort, cmap="magma", vmin=0.0, vmax=0.35)
        axes[row, 3].set_title(f"Ortho Error |ΔD| (MAE={mae_ort:.3f}m)", fontsize=9.5)
        axes[row, 3].axis("off")

        axes[row, 4].imshow(err_rb, cmap="magma", vmin=0.0, vmax=0.35)
        axes[row, 4].set_title(f"Route B Error |ΔD| (MAE={mae_rb:.3f}m)", fontsize=9.5)
        axes[row, 4].axis("off")

    fig.tight_layout()
    out_path = fig_dir / "fig3_qualitative_depth_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    res_dir = ROOT / "experiments" / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_geometry_and_latency(res_dir, fig_dir)
    plot_fig2_ablations(res_dir, fig_dir)
    plot_fig3_qualitative(res_dir, fig_dir)


if __name__ == "__main__":
    main()
