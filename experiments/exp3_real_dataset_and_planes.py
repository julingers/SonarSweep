"""
Experiment 3:
  - Part 3A: End-to-End Training & Fine-Tuning on Untouched Real OceanSim SonarSweep Dataset
             (`vfov12hfov60` trajectory-split train/val -> `vfov12hfov60_test` official benchmark),
             comparing Orthographic Baseline vs Route B Exact Spherical in both Polar (`sonar_rect_denoise.png`)
             and Cartesian Fan (`sonar_denoise.png`) domains.
  - Part 3B: Candidate Plane Family Extension (Section 6.4 of Idea Doc):
             Leveraging Route B's singularity-free plane intersection to compare:
               1. Single Tilted Planes (alpha = 45 deg, seabed-biased)
               2. Pure Fronto-Parallel Planes (n_s = [0, 0, 1]^T, alpha_doc = 90 deg — singular in original!)
               3. Hybrid Horizontal/Tilted + Vertical Planes (18 tilted + 18 fronto-parallel = 36 planes)
             Evaluated overall and stratified across Sloped Seabed vs Steep/Vertical Underwater Structures.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.trainer_utils import seed_everything, train_and_evaluate_model
from experiments.wide_fls_dataset import (
    InMemoryCachedDataset,
    RealSonarSweepDataset,
    WideApertureFLSDataset,
    get_official_test_dirs,
    get_trajectory_splits,
)
from models.PSNet_route_b import PSNetRouteB


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def run_part_3a(device: torch.device, args):
    print("\n================ [Exp 3A] Real SonarSweep Dataset (Polar & Cartesian) ================", flush=True)
    out_3a = ROOT / "experiments" / "results" / "exp3a_real_sonarsweep.json"
    results_3a = json.loads(out_3a.read_text()) if out_3a.exists() else {}
    ckpt_dir = ROOT / "experiments" / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_dirs, val_dirs = get_trajectory_splits(max_train=args.max_train, max_val=args.max_val)
    test_dirs = get_official_test_dirs()

    # 1. Polar real sonar (`sonar_rect_denoise.png`, 1000x150)
    print("[3A] Caching real Polar SonarSweep dataset...", flush=True)
    tr_polar = InMemoryCachedDataset(RealSonarSweepDataset(train_dirs, sonar_mode="polar"), num_workers=6)
    va_polar = InMemoryCachedDataset(RealSonarSweepDataset(val_dirs, sonar_mode="polar"), num_workers=4)
    te_polar = InMemoryCachedDataset(RealSonarSweepDataset(test_dirs, sonar_mode="polar"), num_workers=4)

    tr_loader = DataLoader(tr_polar, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    va_loader = DataLoader(va_polar, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    te_loader = DataLoader(te_polar, batch_size=1, shuffle=False, pin_memory=True)  # test is 64x368 vs train 68x368

    polar_configs = [
        ("real_polar_ortho_scratch", dict(projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False), None, args.epochs, args.lr),
        ("real_polar_route_b_scratch", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=True), None, args.epochs, args.lr),
        ("real_polar_ortho_finetune", dict(projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False), str(ROOT / "pretrained" / "045_025_B7.pth.tar"), 6, 5e-5),
        ("real_polar_route_b_finetune", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=True), str(ROOT / "pretrained" / "045_025_B7.pth.tar"), 6, 5e-5),
    ]

    for name, cfg, ckpt, ep, lr in polar_configs:
        if name in results_3a:
            print(f"Skipping completed {name}")
            continue
        seed_everything(42)
        model = PSNetRouteB(
            nlabel=48, mindepth=0.5, label_factor=1.05, alpha=np.deg2rad(45.0),
            d_max=5.0, hfov_deg=60.0, vfov_deg=12.0,
            sonar_mode="polar", plane_family="legacy_tilted",
            regression_mode="direct_plane_depth", enable_cache=True,
            **cfg,
        )
        if ckpt is not None:
            model.load_compatible_pretrained(ckpt, device)
        res = train_and_evaluate_model(
            model, tr_loader, va_loader, te_loader, device,
            epochs=ep, lr=lr, vfov_deg=12.0, hfov_deg=60.0, border_crop=(4, 20),
            save_ckpt_path=str(ckpt_dir / f"3A_{name}.pth"),
            tag=f"3A_{name}",
        )
        results_3a[name] = res
        save_json(out_3a, results_3a)

    # 2. Cartesian Fan real sonar (`sonar_denoise.png`, 1000x1000 downsampled 2x -> 500x500)
    print("[3A] Caching real Cartesian Fan SonarSweep dataset...", flush=True)
    tr_cart = InMemoryCachedDataset(RealSonarSweepDataset(train_dirs, sonar_mode="cartesian", sonar_downsample=2), num_workers=6)
    va_cart = InMemoryCachedDataset(RealSonarSweepDataset(val_dirs, sonar_mode="cartesian", sonar_downsample=2), num_workers=4)
    te_cart = InMemoryCachedDataset(RealSonarSweepDataset(test_dirs, sonar_mode="cartesian", sonar_downsample=2), num_workers=4)

    tr_c_loader = DataLoader(tr_cart, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    va_c_loader = DataLoader(va_cart, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    te_c_loader = DataLoader(te_cart, batch_size=1, shuffle=False, pin_memory=True)

    for name, cfg in [
        ("real_cartesian_ortho_scratch", dict(projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False)),
        ("real_cartesian_route_b_scratch", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=True)),
    ]:
        if name in results_3a:
            continue
        seed_everything(42)
        model = PSNetRouteB(
            nlabel=48, mindepth=0.5, label_factor=1.05, alpha=np.deg2rad(45.0),
            d_max=5.0, hfov_deg=60.0, vfov_deg=12.0,
            sonar_mode="cartesian", plane_family="legacy_tilted",
            regression_mode="direct_plane_depth", enable_cache=True,
            **cfg,
        )
        res = train_and_evaluate_model(
            model, tr_c_loader, va_c_loader, te_c_loader, device,
            epochs=args.epochs, lr=args.lr, vfov_deg=12.0, hfov_deg=60.0, border_crop=(4, 20),
            tag=f"3A_{name}",
        )
        results_3a[name] = res
        save_json(out_3a, results_3a)


def run_part_3b(device: torch.device, args):
    print("\n================ [Exp 3B] Candidate Plane Family Extension (VFOV = 30°) ================", flush=True)
    out_3b = ROOT / "experiments" / "results" / "exp3b_plane_families.json"
    results_3b = json.loads(out_3b.read_text()) if out_3b.exists() else {}
    ckpt_dir = ROOT / "experiments" / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_dirs, val_dirs = get_trajectory_splits(max_train=args.max_train, max_val=args.max_val)
    test_dirs = get_official_test_dirs()

    tr_ds = InMemoryCachedDataset(
        WideApertureFLSDataset(
            train_dirs, vfov_deg=30.0, sonar_mode="polar",
            cam_crop_hw=(256, 368), cam_downsample=2,
            clutter_level=0.04, deterministic_noise=True,
        ),
        num_workers=6,
    )
    va_ds = InMemoryCachedDataset(
        WideApertureFLSDataset(
            val_dirs, vfov_deg=30.0, sonar_mode="polar",
            cam_crop_hw=(256, 368), cam_downsample=2,
            clutter_level=0.04, deterministic_noise=True,
        ),
        num_workers=4,
    )
    te_ds = InMemoryCachedDataset(
        WideApertureFLSDataset(
            test_dirs, vfov_deg=30.0, sonar_mode="polar",
            cam_crop_hw=(256, 368), cam_downsample=2,
            clutter_level=0.04, deterministic_noise=True,
        ),
        num_workers=4,
    )

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    for family_name, family_mode in [
        ("tilted_45deg_only", "legacy_tilted"),
        ("fronto_parallel_90deg_only", "fronto_parallel"),
        ("hybrid_tilted_plus_fronto", "hybrid_hv"),
    ]:
        if family_name in results_3b:
            print(f"Skipping completed {family_name}")
            continue
        seed_everything(42)
        model = PSNetRouteB(
            nlabel=36, mindepth=0.35, label_factor=1.08, alpha=np.deg2rad(45.0),
            d_max=5.0, hfov_deg=60.0, vfov_deg=30.0,
            warp_backend="route_b", projection_mode="spherical", sonar_mode="polar",
            use_frustum_mask=True, use_geo_prior=True,
            plane_family=family_mode, regression_mode="direct_plane_depth",
            enable_cache=True,
        )
        res = train_and_evaluate_model(
            model, tr_loader, va_loader, te_loader, device,
            epochs=args.epochs, lr=args.lr, vfov_deg=30.0, hfov_deg=60.0, border_crop=(2, 10),
            save_ckpt_path=str(ckpt_dir / f"3B_{family_name}.pth"),
            tag=f"3B_{family_name}",
        )
        results_3b[family_name] = res
        save_json(out_3b, results_3b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-train", type=int, default=480)
    parser.add_argument("--max-val", type=int, default=120)
    parser.add_argument("--part", choices=["all", "3a", "3b"], default="all")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 3 ({args.part}) on {device}", flush=True)

    if args.part in ("all", "3a"):
        run_part_3a(device, args)
    if args.part in ("all", "3b"):
        run_part_3b(device, args)
    print("\nExperiment 3 completed successfully!", flush=True)


if __name__ == "__main__":
    main()
