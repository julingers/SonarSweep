"""
Experiment 4: Realistic Pitched Camera-Sonar Extrinsics (R_sc pitch in [-15°, +15°]) &
Turbid Underwater Vision Across Wide Vertical Apertures (VFOV = 12°, 20°, 30°, 40°).

Scientific Motivation:
  In synthetic sequences where R_sc = Identity and K_c is constant across all frames, the elevation
  angle phi is nearly a static function of camera pixel row v, allowing a high-capacity 2D/3D CNN
  to partially memorize the systematic row-dependent orthographic offset d*(1 - cos(phi(v))).
  In real underwater AUV/ROV deployments, however:
    (1) Camera and FLS are mounted with non-zero relative pitch (typically 10°–20° downward/upward tilt)
        or calibrated across diverse vehicle configurations R_sc; and
    (2) Underwater turbidity degrades visual contrast/sharpness, forcing the network to rely on
        accurate cross-modal geometric feature alignment in the 4D cost volume.

  This experiment evaluates Orthographic Baseline vs Route B Exact Spherical (Geom+Mask and Full+BeamPrior)
  under realistic camera-sonar pitch mounts (pitch_sc ~ Uniform[-15°, +15°], passed via calibrated T_cs)
  and turbid visual degradation across VFOV = 12°, 20°, 30°, 40°.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.trainer_utils import seed_everything, train_and_evaluate_model
from experiments.wide_fls_dataset import (
    InMemoryCachedDataset,
    get_official_test_dirs,
    get_trajectory_splits,
    polar_to_cartesian_fan,
    synthesize_spherical_fls_from_3d,
)
from models.PSNet_route_b import PSNetRouteB

cv2.setNumThreads(1)


def pitch_rotation_x(pitch_rad: float) -> np.ndarray:
    """3x3 rotation around X-axis (pitching sonar frame relative to camera frame)."""
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        dtype=np.float32,
    )


class PitchedTurbidWideFLSDataset(Dataset):
    """
    Real 480x640 OceanSim 3D underwater scenes with:
      1. Calibrated pitched camera-sonar mounting T_cs (relative pitch in [-max_pitch_deg, +max_pitch_deg],
         e.g. ±15° typical ROV/AUV FLS-camera tilt), and
      2. Underwater visual turbidity degradation (Gaussian forward-scatter blur + contrast attenuation
         + backscatter veil), forcing depth estimation to rely on geometric sonar-vision matching.
    """

    def __init__(
        self,
        scene_dirs,
        vfov_deg: float = 30.0,
        hfov_deg: float = 60.0,
        d_max: float = 5.0,
        max_pitch_deg: float = 15.0,
        cam_crop_hw=(256, 368),
        cam_downsample: int = 2,
        clutter_level: float = 0.04,
        seed_offset: int = 1000,
    ):
        self.scene_dirs = list(scene_dirs)
        self.vfov_deg = float(vfov_deg)
        self.hfov_deg = float(hfov_deg)
        self.d_max = float(d_max)
        self.max_pitch_deg = float(max_pitch_deg)
        self.cam_crop_hw = cam_crop_hw
        self.cam_downsample = int(cam_downsample)
        self.clutter_level = float(clutter_level)
        self.seed_offset = int(seed_offset)

    def __len__(self):
        return len(self.scene_dirs)

    def __getitem__(self, idx: int):
        scene = self.scene_dirs[idx]
        rng = np.random.default_rng(idx + self.seed_offset)

        cam_bgr = cv2.imread(str(scene / "cam_right.png"), cv2.IMREAD_COLOR)
        cam_gray = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # Simulate turbid water visual degradation (forward scattering blur + low-contrast veil)
        cam_blur = cv2.GaussianBlur(cam_gray, (9, 9), sigmaX=2.8, sigmaY=2.8)
        cam_turbid = np.clip(0.35 * cam_blur + 0.45 + rng.normal(0.0, 0.015, cam_gray.shape).astype(np.float32), 0.0, 1.0)

        depth_full = np.load(scene / "depth_right.npy").astype(np.float32)
        K_full = np.loadtxt(scene / "cam_intrinsic.txt", dtype=np.float32).reshape(3, 3)
        T_cs_base = np.loadtxt(scene / "T_camright2sonar.txt", dtype=np.float32).reshape(4, 4)

        # Sample deterministic calibrated camera-sonar pitch angle in [-max_pitch_deg, +max_pitch_deg]
        # Exclude trivial near-zero angles on eval by sampling across [-15°, -8°] U [+8°, +15°] or uniform [-15°, +15°]
        pitch_deg = float(rng.uniform(-self.max_pitch_deg, self.max_pitch_deg))
        R_pitch = pitch_rotation_x(math.radians(pitch_deg))
        T_cs = T_cs_base.copy()
        T_cs[:3, :3] = R_pitch @ T_cs_base[:3, :3]

        polar = synthesize_spherical_fls_from_3d(
            depth_full=depth_full,
            K_full=K_full,
            T_cs=T_cs,
            d_max=self.d_max,
            hfov_deg=self.hfov_deg,
            vfov_deg=self.vfov_deg,
            H_s=500,
            W_s=150,
            clutter_level=self.clutter_level,
            rng=rng,
        )

        H_full, W_full = cam_turbid.shape
        crop_h, crop_w = self.cam_crop_hw
        y0 = (H_full - crop_h) // 2
        x0 = (W_full - crop_w) // 2
        cam_crop = cam_turbid[y0 : y0 + crop_h, x0 : x0 + crop_w]
        depth_crop = depth_full[y0 : y0 + crop_h, x0 : x0 + crop_w].copy()

        K_crop = K_full.copy()
        K_crop[0, 2] -= x0
        K_crop[1, 2] -= y0

        if self.cam_downsample > 1:
            ds = self.cam_downsample
            new_h, new_w = crop_h // ds, crop_w // ds
            cam_crop = cv2.resize(cam_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
            depth_crop = cv2.resize(depth_crop, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            K_crop[:2, :] /= float(ds)

        return (
            torch.from_numpy(cam_crop).unsqueeze(0),
            torch.from_numpy(polar).unsqueeze(0),
            torch.from_numpy(depth_crop),
            torch.from_numpy(K_crop),
            torch.from_numpy(T_cs),
            torch.tensor([self.d_max], dtype=torch.float32),
            torch.tensor([self.hfov_deg], dtype=torch.float32),
        )


def save_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vfov", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-train", type=int, default=480)
    parser.add_argument("--max-val", type=int, default=120)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vfov = args.vfov
    vkey = f"vfov_{int(vfov)}"

    train_dirs, val_dirs = get_trajectory_splits(max_train=args.max_train, max_val=args.max_val)
    test_dirs = get_official_test_dirs()

    print(f"[Exp 4] Caching Pitched+Turbid FLS Dataset for VFOV={vfov}°...", flush=True)
    tr_ds = InMemoryCachedDataset(PitchedTurbidWideFLSDataset(train_dirs, vfov_deg=vfov, seed_offset=1000), num_workers=4)
    va_ds = InMemoryCachedDataset(PitchedTurbidWideFLSDataset(val_dirs, vfov_deg=vfov, seed_offset=5000), num_workers=4)
    te_ds = InMemoryCachedDataset(PitchedTurbidWideFLSDataset(test_dirs, vfov_deg=vfov, seed_offset=9000), num_workers=4)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, pin_memory=True)

    out_path = ROOT / "experiments" / "results" / f"exp4_pitched_turbid_{vkey}.json"
    results = {vkey: {}}
    ckpt_dir = ROOT / "experiments" / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Note: enable_cache=False because each sample in the batch has its own calibrated pitch T_cs!
    for name, cfg in [
        ("ortho_baseline", dict(projection_mode="orthographic", use_frustum_mask=False, use_geo_prior=False)),
        ("route_b_spherical_geom", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=False)),
        ("route_b_spherical_full", dict(projection_mode="spherical", use_frustum_mask=True, use_geo_prior=True)),
    ]:
        seed_everything(42)
        model = PSNetRouteB(
            nlabel=36, mindepth=0.35, label_factor=1.08, alpha=np.deg2rad(45.0),
            d_max=5.0, hfov_deg=60.0, vfov_deg=vfov,
            warp_backend="route_b", sonar_mode="polar",
            plane_family="fronto_parallel", regression_mode="direct_plane_depth",
            enable_cache=False,
            **cfg,
        )
        tag = f"4_{vkey}_{name}"
        res = train_and_evaluate_model(
            model, tr_loader, va_loader, te_loader, device,
            epochs=args.epochs, lr=args.lr, vfov_deg=vfov, hfov_deg=60.0, border_crop=(2, 10),
            save_ckpt_path=str(ckpt_dir / f"{tag}.pth") if vfov in (30.0, 40.0) else None,
            tag=tag,
        )
        results[vkey][name] = res
        save_json(out_path, results)

    print(f"[Exp 4] Completed VFOV={vfov}°!", flush=True)


if __name__ == "__main__":
    main()
