"""
Datasets for Route B Experiments:
  1. `RealSonarSweepDataset`: Loads original untouched SonarSweep samples (`vfov12hfov60` and
     `vfov12hfov60_test`), supporting both Polar (`sonar_rect_denoise.png`) and Cartesian Fan
     (`sonar_denoise.png`) sonar inputs for trajectory-split training and official test evaluation.
  2. `WideApertureFLSDataset`: Uses the full-frame 480x640 OceanSim underwater RGB + metric 3D depth
     (`cam_right.png`, `depth_right.npy`, `cam_intrinsic.txt`, `T_camright2sonar.txt`) from
     `vfov12hfov60` / `vfov12hfov60_test` to simulate physically exact spherical Forward-Looking Sonar
     (FLS) returns across arbitrary vertical beam apertures (VFOV = 12°, 20°, 30°, 40°), including
     vertical beam-pattern attenuation, surface-gradient acoustic reflectivity, and underwater
     particulate/speckle noise.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(1)


def get_trajectory_splits(
    data_root: str = "/data/jl/data/sonarsweep/vfov12hfov60",
    max_train: int = 1200,
    max_val: int = 300,
    seed: int = 42,
) -> Tuple[List[Path], List[Path]]:
    """Split `vfov12hfov60` cleanly by trajectory (no frame leakage between train and val).

    Trajectories 1, 2, 4, 5 -> Train; Trajectories 3, 6 -> Validation.
    Filters for complete sample folders.
    """
    root = Path(data_root)
    req_files = (
        "enhanced_gray_cam_right.png",
        "sonar_rect_denoise.png",
        "sonar_denoise.png",
        "cropped_depth_right.npy",
        "cropped_cam_intrinsic.txt",
        "T_camright2sonar.txt",
        "sonar_intrinsic.txt",
        "cam_right.png",
        "depth_right.npy",
        "cam_intrinsic.txt",
    )

    train_dirs, val_dirs = [], []
    for entry in sorted(os.listdir(root)):
        p = root / entry
        if not p.is_dir():
            continue
        if not all((p / f).exists() for f in req_files):
            continue
        traj_prefix = entry.rsplit("_", 1)[0]
        if traj_prefix in ("blue_water_visual_degraded_3", "blue_water_visual_degraded_6"):
            val_dirs.append(p)
        else:
            train_dirs.append(p)

    # Sort numerically within each trajectory and subsample evenly if requested
    def sort_key(p: Path):
        parts = p.name.rsplit("_", 1)
        return (parts[0], int(parts[1]))

    train_dirs.sort(key=sort_key)
    val_dirs.sort(key=sort_key)

    if max_train > 0 and len(train_dirs) > max_train:
        idx = np.linspace(0, len(train_dirs) - 1, max_train, dtype=int)
        train_dirs = [train_dirs[i] for i in idx]
    if max_val > 0 and len(val_dirs) > max_val:
        idx = np.linspace(0, len(val_dirs) - 1, max_val, dtype=int)
        val_dirs = [val_dirs[i] for i in idx]

    return train_dirs, val_dirs


def get_official_test_dirs(
    test_root: str = "/data/jl/data/sonarsweep/vfov12hfov60_test",
    test_list: str = "/data/jl/data/sonarsweep/test.txt",
) -> List[Path]:
    root = Path(test_root)
    names = [line.strip() for line in Path(test_list).read_text().splitlines() if line.strip()]
    names.sort(key=lambda s: int(s.rsplit("_", 1)[1]))
    return [root / n for n in names if (root / n).is_dir()]


class RealSonarSweepDataset(Dataset):
    """Loads original SonarSweep data supporting both Polar and Cartesian Fan sonar images."""

    def __init__(
        self,
        scene_dirs: List[Path],
        sonar_mode: str = "polar",  # "polar" | "cartesian"
        sonar_downsample: int = 1,  # optional downsample on 1000x1000 fan to match polar memory
    ):
        self.scene_dirs = list(scene_dirs)
        self.sonar_mode = sonar_mode
        self.sonar_downsample = sonar_downsample

    def __len__(self) -> int:
        return len(self.scene_dirs)

    def __getitem__(self, idx: int):
        scene = self.scene_dirs[idx]
        cam = cv2.imread(str(scene / "enhanced_gray_cam_right.png"), cv2.IMREAD_GRAYSCALE)
        if self.sonar_mode == "polar":
            son = cv2.imread(str(scene / "sonar_rect_denoise.png"), cv2.IMREAD_GRAYSCALE)
        else:
            son = cv2.imread(str(scene / "sonar_denoise.png"), cv2.IMREAD_GRAYSCALE)
            if self.sonar_downsample > 1:
                son = cv2.resize(
                    son,
                    (son.shape[1] // self.sonar_downsample, son.shape[0] // self.sonar_downsample),
                    interpolation=cv2.INTER_AREA,
                )

        depth_gt = np.load(scene / "cropped_depth_right.npy").astype(np.float32)
        K = np.loadtxt(scene / "cropped_cam_intrinsic.txt", dtype=np.float32).reshape(3, 3)
        T_cs = np.loadtxt(scene / "T_camright2sonar.txt", dtype=np.float32).reshape(4, 4)
        vals = np.loadtxt(scene / "sonar_intrinsic.txt", dtype=np.float32)
        distance_range = np.array([vals[0]], dtype=np.float32)
        theta_range = np.array([vals[3]], dtype=np.float32)

        cam_t = torch.from_numpy(cam.astype(np.float32) / 255.0).unsqueeze(0)
        son_t = torch.from_numpy(son.astype(np.float32) / 255.0).unsqueeze(0)
        depth_t = torch.from_numpy(depth_gt)
        return (
            cam_t,
            son_t,
            depth_t,
            torch.from_numpy(K),
            torch.from_numpy(T_cs),
            torch.from_numpy(distance_range),
            torch.from_numpy(theta_range),
        )


def synthesize_spherical_fls_from_3d(
    depth_full: np.ndarray,
    K_full: np.ndarray,
    T_cs: np.ndarray,
    d_max: float = 5.0,
    hfov_deg: float = 60.0,
    vfov_deg: float = 30.0,
    H_s: int = 500,
    W_s: int = 150,
    clutter_level: float = 0.04,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize physically exact spherical FLS image (polar & cartesian fan) from 480x640 3D scene.

    Uses true spherical range d = sqrt(X_s^2 + Y_s^2 + Z_s^2), azimuth theta = atan2(X_s, Z_s),
    elevation phi = atan2(Y_s, sqrt(X_s^2 + Z_s^2)), acoustic surface gradient backscatter,
    Gaussian vertical beam pattern, and underwater acoustic speckle/clutter.
    """
    H, W = depth_full.shape
    v, u = np.indices((H, W), dtype=np.float32)
    rx = (u - K_full[0, 2]) / K_full[0, 0]
    ry = (v - K_full[1, 2]) / K_full[1, 1]
    ray_norm = np.sqrt(rx * rx + ry * ry + 1.0)

    valid = np.isfinite(depth_full) & (depth_full > 0.25) & (depth_full < d_max)
    zc = np.where(valid, depth_full / ray_norm, 0.0)

    # Surface gradient cue (edges / tilted structures reflect stronger acoustic energy)
    dz_dx = cv2.Sobel(zc, cv2.CV_32F, 1, 0, ksize=3)
    dz_dy = cv2.Sobel(zc, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(dz_dx**2 + dz_dy**2)
    reflectivity = 0.35 + 0.65 * np.tanh(grad_mag * 4.0)

    Pc = np.stack([rx * zc, ry * zc, zc], axis=-1)[valid]  # [M, 3]
    refl_valid = reflectivity[valid]

    R_cs = T_cs[:3, :3]
    t_cs = T_cs[:3, 3]
    # P_s = R_cs^T (P_c - t_cs)
    Ps = (Pc - t_cs) @ R_cs
    Xs, Ys, Zs = Ps[:, 0], Ps[:, 1], Ps[:, 2]

    r_xz = np.sqrt(Xs * Xs + Zs * Zs + 1e-8)
    d_3d = np.sqrt(Xs * Xs + Ys * Ys + Zs * Zs + 1e-8)
    theta = np.arctan2(Xs, Zs)
    phi = np.arctan2(Ys, r_xz)

    th_max = math.radians(hfov_deg * 0.5)
    ph_max = math.radians(vfov_deg * 0.5)

    in_beam = (Zs > 0.05) & (d_3d < d_max) & (np.abs(theta) <= th_max) & (np.abs(phi) <= ph_max)
    d_b = d_3d[in_beam]
    th_b = theta[in_beam]
    ph_b = phi[in_beam]
    refl_b = refl_valid[in_beam]

    # Vertical beam pattern gain + range attenuation
    sigma_phi = max(ph_max * 0.65, 1e-3)
    beam_gain = np.exp(-0.5 * (ph_b / sigma_phi) ** 2)
    energy = refl_b * beam_gain / (1.0 + 0.15 * d_b)

    polar = np.zeros((H_s, W_s), dtype=np.float32)
    if d_b.size > 0:
        r_idx = np.clip((d_b / d_max * H_s).astype(np.int32), 0, H_s - 1)
        th_idx = np.clip(((th_b + th_max) / (2.0 * th_max) * W_s).astype(np.int32), 0, W_s - 1)
        np.add.at(polar, (r_idx, th_idx), energy)
        # Mild acoustic range-azimuth PSF smoothing & log-compression typical of FLS
        polar = np.log1p(polar * 2.5)
        p99 = np.percentile(polar[polar > 0], 99.0) if np.any(polar > 0) else 1.0
        polar = np.clip(polar / max(p99, 1e-4), 0.0, 1.0)
        polar = cv2.GaussianBlur(polar, (3, 5), sigmaX=0.6, sigmaY=1.0)

    if clutter_level > 0.0:
        if rng is None:
            rng = np.random.default_rng(0)
        # Multiplicative Rayleigh-like speckle + additive suspended-particulate clutter
        speckle = rng.normal(1.0, clutter_level * 1.5, size=polar.shape).astype(np.float32)
        particulate = rng.exponential(scale=clutter_level, size=polar.shape).astype(np.float32)
        # Sparse bright water-column acoustic noise bursts (e.g. bubbles / multipath)
        spikes = (rng.random(size=polar.shape) < 0.004).astype(np.float32) * (clutter_level * 8.0)
        polar = np.clip(polar * speckle + particulate + spikes, 0.0, 1.0)

    return polar


def polar_to_cartesian_fan(
    polar: np.ndarray,
    hfov_deg: float = 60.0,
    fan_hw: Tuple[int, int] = (500, 500),
) -> np.ndarray:
    """Convert polar FLS image [H_s, W_s] to Cartesian fan image [H_f, W_f] (matching `sonar.png` layout)."""
    H_s, W_s = polar.shape
    H_f, W_f = fan_hw
    yy, xx = np.indices((H_f, W_f), dtype=np.float32)
    # x_norm in [-1, 1] * d_max, z_norm in [0, 1] * d_max
    dx = (xx - W_f * 0.5) / H_f
    dz = yy / H_f
    r_norm = np.sqrt(dx * dx + dz * dz)
    th = np.arctan2(dx, np.maximum(dz, 1e-8))
    th_max = math.radians(hfov_deg * 0.5)

    map_x = ((th + th_max) / (2.0 * th_max) * W_s).astype(np.float32)
    map_y = (r_norm * H_s).astype(np.float32)
    valid = (dz >= 0) & (r_norm <= 1.0) & (np.abs(th) <= th_max)

    fan = cv2.remap(
        polar,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    fan[~valid] = 0.0
    return fan


class WideApertureFLSDataset(Dataset):
    """
    Wide-aperture Camera + Spherical FLS dataset built from real 480x640 OceanSim scenes.

    Crops a consistent wide vertical camera FOV (e.g. 288x368 -> downsampled 2x to 144x184, covering
    approx ±24° vertical camera FOV and ±30° horizontal camera FOV) so:
      1. All FLS VFOV settings (12°, 20°, 30°, 40°) are evaluated on the exact same camera image grid
         or within the active sonar vertical frustum, AND
      2. Camera pixels outside [phi_min, phi_max] test out-of-frustum clutter suppression!
    """

    def __init__(
        self,
        scene_dirs: List[Path],
        vfov_deg: float = 30.0,
        hfov_deg: float = 60.0,
        d_max: float = 5.0,
        sonar_mode: str = "polar",        # "polar" | "cartesian"
        cam_crop_hw: Tuple[int, int] = (288, 368),
        cam_downsample: int = 2,          # 288x368 -> 144x184 for fast multi-ablation training
        clutter_level: float = 0.04,
        deterministic_noise: bool = False,
    ):
        self.scene_dirs = list(scene_dirs)
        self.vfov_deg = float(vfov_deg)
        self.hfov_deg = float(hfov_deg)
        self.d_max = float(d_max)
        self.sonar_mode = sonar_mode
        self.cam_crop_hw = cam_crop_hw
        self.cam_downsample = int(cam_downsample)
        self.clutter_level = float(clutter_level)
        self.deterministic_noise = bool(deterministic_noise)

    def __len__(self) -> int:
        return len(self.scene_dirs)

    def __getitem__(self, idx: int):
        scene = self.scene_dirs[idx]
        cam_bgr = cv2.imread(str(scene / "cam_right.png"), cv2.IMREAD_COLOR)
        cam_gray = cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2GRAY)
        # Apply CLAHE like SonarSweep's `enhanced_gray_cam_right.png`
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cam_enh = clahe.apply(cam_gray)

        depth_full = np.load(scene / "depth_right.npy").astype(np.float32)
        K_full = np.loadtxt(scene / "cam_intrinsic.txt", dtype=np.float32).reshape(3, 3)
        T_cs = np.loadtxt(scene / "T_camright2sonar.txt", dtype=np.float32).reshape(4, 4)

        rng = np.random.default_rng(idx + 12345) if self.deterministic_noise else np.random.default_rng()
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

        if self.sonar_mode == "polar":
            son = polar
        else:
            son = polar_to_cartesian_fan(polar, hfov_deg=self.hfov_deg, fan_hw=(500, 500))

        # Center crop camera image & depth around optical center (240, 320)
        H_full, W_full = cam_enh.shape
        crop_h, crop_w = self.cam_crop_hw
        y0 = (H_full - crop_h) // 2
        x0 = (W_full - crop_w) // 2
        cam_crop = cam_enh[y0 : y0 + crop_h, x0 : x0 + crop_w]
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

        cam_t = torch.from_numpy(cam_crop.astype(np.float32) / 255.0).unsqueeze(0)
        son_t = torch.from_numpy(son.astype(np.float32)).unsqueeze(0)
        depth_t = torch.from_numpy(depth_crop)
        distance_range = torch.tensor([self.d_max], dtype=torch.float32)
        theta_range = torch.tensor([self.hfov_deg], dtype=torch.float32)

        return (
            cam_t,
            son_t,
            depth_t,
            torch.from_numpy(K_crop),
            torch.from_numpy(T_cs),
            distance_range,
            theta_range,
        )


class InMemoryCachedDataset(Dataset):
    """Preloads any dataset into RAM in parallel once, eliminating repeated CPU I/O across epochs & ablations."""

    def __init__(self, base_dataset: Dataset, num_workers: int = 8):
        from torch.utils.data import DataLoader

        self.items = []
        loader = DataLoader(
            base_dataset,
            batch_size=None,
            shuffle=False,
            num_workers=num_workers,
        )
        for item in loader:
            self.items.append(tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in item))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]

