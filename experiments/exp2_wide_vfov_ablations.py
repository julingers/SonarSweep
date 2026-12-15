"""
Experiment 2: Comprehensive Controlled Ablations on Wide-Aperture FLS (Section 6.1 - 6.3 of Idea Doc).

Evaluates on trajectory-split real OceanSim 3D underwater scenes (`vfov12hfov60` train/val +
`vfov12hfov60_test` unseen test set):
  - Ablation 2A (Geometry Model vs Vertical Beam Opening VFOV = 12°, 20°, 30°, 40°):
      * Orthographic Baseline (cos(phi) ≈ 1, no phi frustum mask)
      * Route B Exact Spherical (Geometry + 3D Frustum Mask, identical parameter count)
      * Route B Full (Exact Spherical + 3D Frustum Mask + 4-ch Beam-Pattern Elevation Prior)
      * Camera-Only Control (at VFOV=30°, sonar zeroed out, verifying cross-modal sonar contribution)
  - Ablation 2B (Sonar Feature Domain: Polar vs Cartesian Fan at VFOV = 30°):
      * Cartesian Fan + Orthographic
      * Cartesian Fan + Route B Exact Spherical (1/cos(phi) radial stretch correction)
      * Polar + Orthographic
      * Polar + Route B Exact Spherical
  - Ablation 2C (Stepwise Mask & Beam Prior Ablation under High Acoustic Clutter at VFOV = 30°):
      * Orthographic -> Spherical Warp Only -> + 3D Frustum Mask -> + Beam-Pattern Elevation Prior
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.trainer_utils import seed_everything, train_and_evaluate_model
from experiments.wide_fls_dataset import (
    InMemoryCachedDataset,
    WideApertureFLSDataset,
    get_official_test_dirs,
    get_trajectory_splits,
)
from models.PSNet_route_b import PSNetRouteB


class ZeroSonarWrapperDataset(Dataset):
    """Wraps a cached dataset and zeros out the sonar tensor for Camera-Only baseline control."""

    def __init__(self, base_ds: Dataset):
        self.base_ds = base_ds

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        cam, son, gt, K, T, dr, tr = self.base_ds[idx]
        return cam, torch.zeros_like(son), gt, K, T, dr, tr


def build_loaders(
    train_dirs,
    val_dirs,
    test_dirs,
    vfov_deg: float,
    sonar_mode: str = "polar",
    clutter_level: float = 0.04,
    batch_size: int = 8,
):
    print(
        f"\n[Dataset] Building & caching WideApertureFLSDataset "
        f"(VFOV={vfov_deg}°, mode={sonar_mode}, clutter={clutter_level})...",
        flush=True,
    )
    t0 = time.time()
    tr_raw = WideApertureFLSDataset(
        train_dirs, vfov_deg=vfov_deg, sonar_mode=sonar_mode,
        cam_crop_hw=(256, 368), cam_downsample=2,
        clutter_level=clutter_level, deterministic_noise=True,
    )
    va_raw = WideApertureFLSDataset(
        val_dirs, vfov_deg=vfov_deg, sonar_mode=sonar_mode,
        cam_crop_hw=(256, 368), cam_downsample=2,
        clutter_level=clutter_level, deterministic_noise=True,
    )
    te_raw = WideApertureFLSDataset(
        test_dirs, vfov_deg=vfov_deg, sonar_mode=sonar_mode,
        cam_crop_hw=(256, 368), cam_downsample=2,
        clutter_level=clutter_level, deterministic_noise=True,
    )

    tr_ds = InMemoryCachedDataset(tr_raw, num_workers=6)
    va_ds = InMemoryCachedDataset(va_raw, num_workers=4)
    te_ds = InMemoryCachedDataset(te_raw, num_workers=4)
    print(f"[Dataset] Cached {len(tr_ds)}/{len(va_ds)}/{len(te_ds)} samples in {time.time()-t0:.1f}s", flush=True)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    return tr_ds, va_ds, te_ds, tr_loader, va_loader, te_loader


def make_model(
    vfov_deg: float,
    projection_mode: str = "spherical",
    sonar_mode: str = "polar",
    use_frustum_mask: bool = True,
    use_geo_prior: bool = True,
    plane_family: str = "legacy_tilted",
    nlabel: int = 36,
    mindepth: float = 0.35,
    label_factor: float = 1.08,
    seed: int = 42,
):
    seed_everything(seed)
    return PSNetRouteB(
        nlabel=nlabel,
        mindepth=mindepth,
        label_factor=label_factor,
        alpha=np.deg2rad(45.0),
        d_max=5.0,
        hfov_deg=60.0,
        vfov_deg=vfov_deg,
        warp_backend="route_b",
        projection_mode=projection_mode,
        sonar_mode=sonar_mode,
        use_frustum_mask=use_frustum_mask,
        use_geo_prior=use_geo_prior,
        plane_family=plane_family,
        regression_mode="direct_plane_depth",
        enable_cache=True,
    )


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-train", type=int, default=480)
    parser.add_argument("--max-val", type=int, default=120)
    parser.add_argument("--part", choices=["all", "2a", "2b_2c", "2b", "2c"], default="all")
    parser.add_argument("--vfovs", type=float, nargs="+", default=[12.0, 20.0, 30.0, 40.0])
    parser.add_argument("--out-name-2a", type=str, default="exp2a_vfov_sweep.json")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 2 ({args.part}) on {device}", flush=True)

    train_dirs, val_dirs = get_trajectory_splits(max_train=args.max_train, max_val=args.max_val)
    test_dirs_all = get_official_test_dirs()
    # Use all 296 official test scenes (fast in RAM!)
    test_dirs = test_dirs_all

    out_dir = ROOT / "experiments" / "results"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.part in ("all", "2a"):
        out_2a = out_dir / args.out_name_2a
        results_2a = json.loads(out_2a.read_text()) if out_2a.exists() else {}

        for vfov in args.vfovs:
            vkey = f"vfov_{int(vfov)}"
            if vkey not in results_2a:
                results_2a[vkey] = {}

            tr_ds, va_ds, te_ds, tr_loader, va_loader, te_loader = build_loaders(
                train_dirs, val_dirs, test_dirs,
                vfov_deg=vfov, sonar_mode="polar", clutter_level=0.04, batch_size=args.batch_size,
            )

            configs = [
                ("ortho_baseline", dict(projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False)),
                ("route_b_spherical_geom", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=False)),
                ("route_b_spherical_full", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=True)),
            ]

            for name, cfg in configs:
                if name in results_2a[vkey]:
                    print(f"Skipping already completed {vkey}/{name}")
                    continue
                tag = f"2A_{vkey}_{name}"
                model = make_model(vfov_deg=vfov, sonar_mode="polar", **cfg)
                res = train_and_evaluate_model(
                    model, tr_loader, va_loader, te_loader, device,
                    epochs=args.epochs, lr=args.lr,
                    vfov_deg=vfov, hfov_deg=60.0, border_crop=(2, 10),
                    save_ckpt_path=str(ckpt_dir / f"{tag}.pth") if vfov == 30.0 else None,
                    tag=tag,
                )
                results_2a[vkey][name] = res
                save_json(out_2a, results_2a)

            # At VFOV=30°, also train Camera-Only control (zeroed sonar)
            if vfov == 30.0 and "camera_only_control" not in results_2a[vkey]:
                tag = "2A_vfov_30_camera_only_control"
                tr_zero = DataLoader(ZeroSonarWrapperDataset(tr_ds), batch_size=args.batch_size, shuffle=True, drop_last=True)
                va_zero = DataLoader(ZeroSonarWrapperDataset(va_ds), batch_size=args.batch_size, shuffle=False)
                te_zero = DataLoader(ZeroSonarWrapperDataset(te_ds), batch_size=args.batch_size, shuffle=False)
                model = make_model(vfov_deg=30.0, projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False)
                res = train_and_evaluate_model(
                    model, tr_zero, va_zero, te_zero, device,
                    epochs=args.epochs, lr=args.lr,
                    vfov_deg=30.0, hfov_deg=60.0, border_crop=(2, 10),
                    tag=tag,
                )
                results_2a[vkey]["camera_only_control"] = res
                save_json(out_2a, results_2a)

    if args.part in ("all", "2b_2c", "2b"):
        # === Ablation 2B: Sonar Feature Domain (Cartesian Fan vs Polar at VFOV = 30°) ===
        out_2b = out_dir / "exp2b_sonar_domain.json"
        results_2b = json.loads(out_2b.read_text()) if out_2b.exists() else {}

        # Cartesian Fan loaders
        _, _, _, tr_cart, va_cart, te_cart = build_loaders(
            train_dirs, val_dirs, test_dirs,
            vfov_deg=30.0, sonar_mode="cartesian", clutter_level=0.04, batch_size=args.batch_size,
        )
        for name, cfg in [
            ("cartesian_ortho", dict(projection_mode="orthographic", sonar_mode="cartesian", use_frustum_mask=False, use_geo_prior=False)),
            ("cartesian_route_b_geom", dict(projection_mode="spherical", sonar_mode="cartesian", use_frustum_mask=True, use_geo_prior=False)),
            ("cartesian_route_b_full", dict(projection_mode="spherical", sonar_mode="cartesian", use_frustum_mask=True, use_geo_prior=True)),
        ]:
            if name in results_2b:
                continue
            tag = f"2B_vfov30_{name}"
            model = make_model(vfov_deg=30.0, **cfg)
            res = train_and_evaluate_model(
                model, tr_cart, va_cart, te_cart, device,
                epochs=args.epochs, lr=args.lr,
                vfov_deg=30.0, hfov_deg=60.0, border_crop=(2, 10),
                tag=tag,
            )
            results_2b[name] = res
            save_json(out_2b, results_2b)

    if args.part in ("all", "2b_2c", "2c"):
        # === Ablation 2C: Stepwise Frustum Mask & Beam Prior under High Clutter (clutter=0.12, VFOV=30°) ===
        out_2c = out_dir / "exp2c_mask_prior_clutter.json"
        results_2c = json.loads(out_2c.read_text()) if out_2c.exists() else {}

        _, _, _, tr_clut, va_clut, te_clut = build_loaders(
            train_dirs, val_dirs, test_dirs,
            vfov_deg=30.0, sonar_mode="polar", clutter_level=0.12, batch_size=args.batch_size,
        )
        for name, cfg in [
            ("step0_ortho_nomask", dict(projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False)),
            ("step1_spherical_warponly", dict(projection_mode="spherical", use_frustum_mask=False, use_geo_prior=False)),
            ("step2_spherical_mask", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=False)),
            ("step3_spherical_mask_beamprior", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=True)),
        ]:
            if name in results_2c:
                continue
            tag = f"2C_clutter_{name}"
            model = make_model(vfov_deg=30.0, sonar_mode="polar", **cfg)
            res = train_and_evaluate_model(
                model, tr_clut, va_clut, te_clut, device,
                epochs=args.epochs, lr=args.lr,
                vfov_deg=30.0, hfov_deg=60.0, border_crop=(2, 10),
                tag=tag,
            )
            results_2c[name] = res
            save_json(out_2c, results_2c)

    print("\nExperiment 2 completed successfully!", flush=True)


if __name__ == "__main__":
    main()
