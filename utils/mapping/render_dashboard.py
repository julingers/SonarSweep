#!/usr/bin/env python3
"""Headless synchronized mapping dashboard with perspective rendering and pose."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from sonarsweep_mapping import read_frame

BG = (16, 14, 11)
PANEL = (29, 25, 20)
TEXT = (237, 232, 218)
MUTED = (156, 149, 131)
TEAL = (198, 221, 56)
GOLD = (73, 187, 247)
BODY_FROM_OPTICAL = np.eye(4)
BODY_FROM_OPTICAL[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]


def label(image, text, xy, size=0.5, color=TEXT, thickness=1):
    cv2.putText(
        image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA
    )


def panel(image, x, y, w, h, title, subtitle=""):
    cv2.rectangle(image, (x, y), (x + w, y + h), PANEL, -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), (57, 49, 38), 1)
    label(image, title, (x + 18, y + 28), 0.6)
    if subtitle:
        label(image, subtitle, (x + 18, y + 49), 0.39, MUTED)


def fit_image(image, width, height):
    output = np.full((height, width, 3), PANEL, np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    shape = (
        max(1, round(image.shape[1] * scale)),
        max(1, round(image.shape[0] * scale)),
    )
    resized = cv2.resize(
        image, shape, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
    )
    x, y = (width - shape[0]) // 2, (height - shape[1]) // 2
    output[y : y + shape[1], x : x + shape[0]] = resized
    return output


def read_ply(path):
    with path.open("rb") as f:
        count = None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PLY: {path}")
            if line.startswith(b"element vertex "):
                count = int(line.split()[-1])
            if line == b"end_header\n":
                break
        dtype = [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
        data = np.fromfile(f, dtype=dtype, count=count)
    return np.column_stack([data[k] for k in ("x", "y", "z")])


class MapAccumulator:
    """Keep weighted voxel means, adding each fused frame once."""

    def __init__(self, voxel):
        self.voxel = voxel
        self.keys = np.empty((0, 3), np.int64)
        self.sums = np.empty((0, 3), np.float64)
        self.colors = np.empty((0, 3), np.float64)
        self.counts = np.empty(0, np.float64)
        self.points = np.empty((0, 3), np.float32)
        self.rgb = np.empty((0, 3), np.uint8)

    def add(self, points, rgb):
        keys, inverse = np.unique(
            np.floor(points / self.voxel).astype(np.int64), axis=0, return_inverse=True
        )
        count = np.bincount(inverse)
        sums = np.column_stack(
            [np.bincount(inverse, weights=points[:, j]) for j in range(3)]
        )
        colors = np.column_stack(
            [np.bincount(inverse, weights=rgb[:, j]) for j in range(3)]
        )
        all_keys, inv = np.unique(
            np.concatenate((self.keys, keys)), axis=0, return_inverse=True
        )
        self.counts = np.bincount(inv, weights=np.concatenate((self.counts, count)))
        sums = np.concatenate((self.sums, sums))
        colors = np.concatenate((self.colors, colors))
        self.sums = np.column_stack(
            [np.bincount(inv, weights=sums[:, j]) for j in range(3)]
        )
        self.colors = np.column_stack(
            [np.bincount(inv, weights=colors[:, j]) for j in range(3)]
        )
        self.keys = all_keys
        self.points = (self.sums / self.counts[:, None]).astype(np.float32)
        self.rgb = np.clip(self.colors / self.counts[:, None], 0, 255).astype(np.uint8)


class Perspective:
    def __init__(self, center, radius, width=924, height=530, angle=-60, framing=None):
        azimuth, elevation = np.deg2rad([angle, 38])
        outward = np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ]
        )
        self.eye = center + radius * 3.7 * outward
        forward = -outward
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        self.rotation = np.column_stack((right, up, forward))
        self.width, self.height = width, height
        self.focal = min(width * 0.85, height * 1.32)
        self.offset = np.array([width / 2, height / 2])
        if framing is not None:
            camera = (np.asarray(framing) - self.eye) @ self.rotation
            if np.any(camera[:, 2] <= 0):
                raise ValueError("Framing points must be in front of the display camera")
            normalized = camera[:, :2] / camera[:, 2:]
            low, high = normalized.min(axis=0), normalized.max(axis=0)
            span = np.maximum(high - low, 1e-5)
            # Fill each viewport while keeping the footer and pose overlays clear.
            self.focal = min(width * 0.90 / span[0], height * 0.84 / span[1])
            midpoint = (low + high) / 2
            self.offset += [-self.focal * midpoint[0], self.focal * midpoint[1] - 12]

    def project(self, points):
        camera = (np.asarray(points) - self.eye) @ self.rotation
        z = camera[:, 2]
        xy = camera[:, :2] / np.maximum(z[:, None], 1e-5) * self.focal
        xy[:, 0] += self.offset[0]
        xy[:, 1] = self.offset[1] - xy[:, 1]
        return xy, z

    def lines(self, canvas, points, edges, color, thickness=1):
        xy, z = self.project(points)
        for a, b in edges:
            if z[a] > 0 and z[b] > 0:
                aa, bb = np.clip(xy[[a, b]], -20000, 20000).astype(int)
                cv2.line(canvas, tuple(aa), tuple(bb), color, thickness, cv2.LINE_AA)

    def dots(self, canvas, points, rgb, highlight=False):
        if not len(points):
            return
        xy, z = self.project(points)
        xy = np.clip(xy, -100000, 100000).astype(np.int32)
        valid = (
            (z > 0)
            & (xy[:, 0] >= 1)
            & (xy[:, 0] < self.width - 1)
            & (xy[:, 1] >= 1)
            & (xy[:, 1] < self.height - 1)
        )
        xy, z, rgb = xy[valid], z[valid], rgb[valid]
        if not len(xy):
            return
        pixel = xy[:, 1] * self.width + xy[:, 0]
        order = np.lexsort((z, pixel))
        ordered = pixel[order]
        nearest = order[np.r_[True, ordered[1:] != ordered[:-1]]]
        xy, rgb = xy[nearest], rgb[nearest]
        if highlight:
            color = (
                canvas[xy[:, 1], xy[:, 0]].astype(float) * 0.55 + np.array(TEAL) * 0.45
            ).astype(np.uint8)
        else:
            # Same fixed gamma on both maps; preserve underlying RGB texture.
            color = np.clip((rgb[:, ::-1] / 255.0) ** 0.65 * 215 + 12, 0, 255).astype(
                np.uint8
            )
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            canvas[xy[:, 1] + dy, xy[:, 0] + dx] = color


def frustum(pose, K, shape, length=0.45):
    h, w = shape
    uv = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]])
    corners = (uv @ np.linalg.inv(K).T) * length
    points = np.vstack((np.zeros((1, 3)), corners))
    return points @ pose[:3, :3].T + pose[:3, 3]


def draw_map(accum, current, projection, poses, K, shape, center, radius):
    image = np.full((530, 924, 3), PANEL, np.uint8)
    # Ground grid, 1 m spacing, shared bounds and world frame.
    z = center[2] - radius * 0.48
    grid_range = min(30, max(3, int(np.ceil(radius))))
    for offset in range(-grid_range, grid_range + 1):
        points = np.array(
            [
                [center[0] - grid_range, center[1] + offset, z],
                [center[0] + grid_range, center[1] + offset, z],
                [center[0] + offset, center[1] - grid_range, z],
                [center[0] + offset, center[1] + grid_range, z],
            ]
        )
        projection.lines(image, points, [(0, 1), (2, 3)], (47, 40, 30))
    projection.dots(image, accum.points, accum.rgb)
    if len(current):
        projection.dots(
            image,
            current[::8],
            np.zeros((len(current[::8]), 3), np.uint8),
            highlight=True,
        )
    trajectory = np.array([pose[:3, 3] for pose in poses])
    if len(trajectory) > 1:
        projection.lines(
            image, trajectory, [(i, i + 1) for i in range(len(trajectory) - 1)], GOLD, 2
        )
    projection.lines(
        image,
        frustum(poses[-1], K, shape),
        [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)],
        TEAL,
        2,
    )
    # Optical coordinate triad at current camera origin.
    pose = poses[-1]
    axes = np.vstack((pose[:3, 3], pose[:3, 3] + pose[:3, :3].T * 0.28))
    for j, color in enumerate(((80, 90, 245), (100, 220, 90), (245, 145, 70))):
        projection.lines(image, axes, [(0, j + 1)], color, 2)
    label(image, "1 m grid   |   world coordinates", (18, 510), 0.4, MUTED)
    label(image, f"{len(accum.points):,} voxels", (730, 510), 0.44, TEXT)
    return image


def colorbar(image, x, y, width, maximum, cmap, caption):
    gradient = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    bar = cv2.applyColorMap(gradient, cmap)
    image[y : y + 7, x : x + width] = cv2.resize(bar, (width, 7))
    label(image, f"0", (x, y + 23), 0.36, MUTED)
    label(image, f"{maximum:g} m", (x + width - 48, y + 23), 0.36, MUTED)
    label(image, caption, (x + 80, y + 23), 0.36, MUTED)


def sensor_panels(canvas, sample, prediction, minimum, maximum):
    y, h = 718, 292
    for x, title, subtitle in (
        (24, "CAMERA / RIGHT", "Full image + network crop"),
        (656, "FORWARD-LOOKING SONAR", "Cartesian image / rectangular image"),
        (1288, "DEPTH & ABSOLUTE ERROR", "Raw radial depth, before multi-view fusion"),
    ):
        panel(canvas, x, y, 608, h, title, subtitle)
    image = cv2.imread(str(sample / "cam_right.png"))
    crop = cv2.imread(str(sample / "cropped_cam_right.png"))
    raw_K = np.loadtxt(sample / "cam_intrinsic.txt")
    K = np.loadtxt(sample / "cropped_cam_intrinsic.txt")
    offset = np.rint(raw_K[:2, 2] - K[:2, 2]).astype(int)
    image = image.copy()
    cv2.rectangle(
        image,
        tuple(offset),
        tuple(offset + [crop.shape[1] - 1, crop.shape[0] - 1]),
        TEAL,
        2,
    )
    canvas[778:994, 36:324] = fit_image(image, 288, 216)
    canvas[813:923, 340:616] = fit_image(crop, 276, 110)
    label(canvas, "NETWORK FIELD OF VIEW", (345, 800), 0.39, TEAL)
    label(canvas, "Crop matches predicted depth", (345, 952), 0.37, MUTED)
    sonar = cv2.imread(str(sample / "sonar.png"))
    rect = cv2.imread(str(sample / "sonar_rect.png"))
    # Native orientation is preserved; no arbitrary sonar image flipping.
    canvas[778:994, 668:884] = fit_image(sonar, 216, 216)
    canvas[778:994, 914:1004] = fit_image(rect, 90, 216)
    label(canvas, "CARTESIAN", (1020, 824), 0.4, TEAL)
    label(canvas, "0 - 5 m", (1020, 849), 0.42, MUTED)
    label(canvas, "RECTANGULAR", (1020, 899), 0.4, TEAL)
    label(canvas, "Native orientation", (1020, 924), 0.36, MUTED)
    pred = np.load(prediction / "output_depth.npy").squeeze()
    gt = np.load(prediction / "gt_depth.npy").squeeze()
    valid = (
        np.isfinite(pred)
        & np.isfinite(gt)
        & (gt > minimum)
        & (gt < maximum)
        & (pred > 0)
    )
    depth = cv2.applyColorMap(
        (np.clip(np.nan_to_num(pred) / maximum, 0, 1) * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    depth[~np.isfinite(pred) | (pred <= 0)] = PANEL
    error = np.abs(pred - gt)
    error_image = cv2.applyColorMap(
        (np.clip(np.nan_to_num(error) / 0.5, 0, 1) * 255).astype(np.uint8),
        cv2.COLORMAP_INFERNO,
    )
    error_image[~valid] = PANEL
    label(canvas, "PREDICTED DEPTH", (1304, 785), 0.38, TEAL)
    canvas[796:868, 1304:1880] = fit_image(depth, 576, 72)
    colorbar(canvas, 1304, 873, 576, maximum, cv2.COLORMAP_TURBO, "Radial depth")
    label(canvas, "ABSOLUTE ERROR / GT", (1304, 920), 0.38, TEAL)
    canvas[930:974, 1304:1880] = fit_image(error_image, 576, 44)
    colorbar(
        canvas,
        1304,
        978,
        576,
        0.5,
        cv2.COLORMAP_INFERNO,
        "Clipped above 0.5 m; invalid masked",
    )
    return float(np.mean(error[valid])) if np.any(valid) else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mapping",
        type=Path,
        default=Path("/data/jl/SonarSweep/analysis_output/mapping"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--orbit-seconds", type=float, default=4)
    parser.add_argument(
        "--max-frames", type=int, default=0, help="Render a short preview"
    )
    args = parser.parse_args()
    if args.fps <= 0 or args.orbit_seconds < 0:
        parser.error("Invalid playback duration")
    metadata = [
        json.loads((args.mapping / mode / "metadata.json").read_text())
        for mode in ("pred", "gt")
    ]
    ids = [[row["reference_result"] for row in m["frames"]] for m in metadata]
    if ids[0] != ids[1]:
        raise ValueError("Prediction/GT reference frames do not match")
    for key in ("data", "predictions", "views", "sequence", "voxel"):
        if metadata[0][key] != metadata[1][key]:
            raise ValueError(f"Incompatible run metadata: {key}")
    m = metadata[0]
    data, predictions = Path(m["data"]), Path(m["predictions"])
    names = sorted(
        (s.strip() for s in (data / "test.txt").read_text().splitlines() if s.strip()),
        key=lambda s: int(s.rsplit("_", 1)[1]),
    )
    frames = ids[0][: args.max_frames] if args.max_frames else ids[0]
    for mode in ("pred", "gt"):
        for index in frames:
            if not (args.mapping / mode / "fused_depth" / f"{index:04d}.npy").is_file():
                raise FileNotFoundError(
                    "Fused cache missing; run sonarsweep_mapping.py --save-frames --skip-video for pred and gt first"
                )
    # Common framing based on both complete maps AND the camera trajectory.
    reference_poses = []
    for index in frames:
        sample = data / "vfov12hfov60_test" / names[index]
        pose = np.loadtxt(sample / "cam_right_pose.txt") @ BODY_FROM_OPTICAL
        reference_poses.append(pose)
    union = np.concatenate(
        [read_ply(args.mapping / mode / "map.ply") for mode in ("pred", "gt")]
        + [np.array([pose[:3, 3] for pose in reference_poses])]
    )
    lo, hi = np.min(union, axis=0), np.max(union, axis=0)
    center, radius = (lo + hi) / 2, max(np.linalg.norm(hi - lo) / 2, 0.5)
    # Fit both maps, every pose and each camera frustum together; do not zoom
    # either comparison independently. Keep this camera fixed during mapping.
    first_sample = data / "vfov12hfov60_test" / names[frames[0]]
    fit_K = np.loadtxt(first_sample / "cropped_cam_intrinsic.txt")
    fit_shape = np.load(
        args.mapping / "pred" / "fused_depth" / f"{frames[0]:04d}.npy"
    ).shape
    union = np.concatenate(
        [union] + [frustum(pose, fit_K, fit_shape) for pose in reference_poses]
    )
    fixed_projection = Perspective(center, radius, framing=union)
    output = args.output or args.mapping / "dashboard.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1080",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    accumulators = [MapAccumulator(m["voxel"]) for _ in range(2)]
    trail, currents, total_distance = [], [], 0.0
    manifest = []
    try:
        for step, index in enumerate(frames):
            sample = data / "vfov12hfov60_test" / names[index]
            prediction = predictions / f"{index:04d}"
            frame = read_frame(
                sample, prediction, "pred", m["min_depth"], m["max_depth"]
            )
            K, pose, shape = frame[3], frame[5], frame[0].shape
            if trail:
                total_distance += np.linalg.norm(pose[:3, 3] - trail[-1][:3, 3])
            trail.append(pose)
            currents = []
            for mode, acc in zip(("pred", "gt"), accumulators):
                depth = np.load(
                    args.mapping / mode / "fused_depth" / f"{index:04d}.npy"
                )
                valid = np.isfinite(depth) & (depth > 0)
                v, u = np.nonzero(valid)
                z = depth[valid]
                xyz = np.column_stack(
                    ((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z)
                )
                world = xyz @ pose[:3, :3].T + pose[:3, 3]
                acc.add(world, frame[4][valid, ::-1])
                currents.append(world)
            base = np.full((1080, 1920, 3), BG, np.uint8)
            label(base, "SONARSWEEP", (24, 45), 1.05, TEAL, 2)
            label(base, "SONAR + VISION  /  DENSE MAPPING", (290, 44), 0.62, TEXT)
            label(
                base,
                f'SIMULATION GT POSES  |  {m["views"]}-VIEW DEPTH FUSION',
                (1190, 39),
                0.46,
                MUTED,
            )
            label(
                base,
                "Synchronized sensor inputs, camera motion and progressive reconstruction",
                (26, 76),
                0.45,
                MUTED,
            )
            for x, title, subtitle in (
                (
                    24,
                    "PREDICTED DEPTH",
                    "SonarSweep network output + known camera poses",
                ),
                (
                    972,
                    "GROUND-TRUTH DEPTH",
                    "Simulator reference + identical fusion settings",
                ),
            ):
                panel(base, x, 102, 924, 594, title, subtitle)
            error = sensor_panels(
                base, sample, prediction, m["min_depth"], m["max_depth"]
            )
            x, y, z = pose[:3, 3]
            label(
                base,
                f'FRAME {index+1:03d}/{m["input_frames"]:03d}   |   FUSED {step+1:03d}/{len(frames):03d}',
                (24, 1037),
                0.46,
            )
            label(
                base,
                f"CAMERA WORLD XYZ  {x:+.2f}  {y:+.2f}  {z:+.2f} m",
                (510, 1037),
                0.46,
            )
            label(
                base,
                f"PATH {total_distance:.2f} m   |   DEPTH MAE {error:.3f} m",
                (1130, 1037),
                0.46,
            )
            label(
                base,
                f"REPLAY {args.fps} FPS  /  OFFLINE RENDER",
                (1570, 1068),
                0.37,
                MUTED,
            )
            cv2.line(base, (24, 1058), (1896, 1058), (57, 49, 38), 3)
            cv2.line(
                base,
                (24, 1058),
                (24 + round(1872 * (step + 1) / len(frames)), 1058),
                TEAL,
                3,
            )
            label(
                base,
                "AMBER: camera trajectory    CYAN: current frame + camera frustum",
                (24, 1069),
                0.36,
                MUTED,
            )
            projection = fixed_projection
            for j, acc in enumerate(accumulators):
                base[160:690, 24 + j * 948 : 948 + j * 948] = draw_map(
                    acc, currents[j], projection, trail, K, shape, center, radius
                )
            encoder.stdin.write(base.tobytes())
            if step in {0, len(frames) // 2, len(frames) - 1}:
                cv2.imwrite(
                    str(output.with_name(output.stem + f"_{step:03d}.jpg")), base
                )
            manifest.append(
                {
                    "video_frame": step,
                    "reference_result": index,
                    "sample": names[index],
                    "camera_xyz": pose[:3, 3].tolist(),
                    "raw_depth_mae_m": error,
                    "map_voxels": [len(a.points) for a in accumulators],
                }
            )
            if (step + 1) % 25 == 0:
                print(f"Rendered {step+1}/{len(frames)}", flush=True)
        # Freeze the sensor inputs at the final reference frame while orbiting both maps together.
        orbit_frames = round(args.fps * args.orbit_seconds)
        for orbit in range(orbit_frames):
            result = base.copy()
            projection = Perspective(
                center, radius, angle=-60 + 360 * (orbit + 1) / orbit_frames,
                framing=union,
            )
            for j, acc in enumerate(accumulators):
                result[160:690, 24 + j * 948 : 948 + j * 948] = draw_map(
                    acc, np.empty((0, 3)), projection, trail, K, shape, center, radius
                )
            cv2.rectangle(result, (1150, 14), (1900, 54), BG, -1)
            label(
                result,
                "FINAL MAP ORBIT  |  SENSOR PANELS HELD AT LAST FRAME",
                (1160, 39),
                0.44,
                TEAL,
            )
            encoder.stdin.write(result.tobytes())
    finally:
        encoder.stdin.close()
        status = encoder.wait()
    if status:
        raise RuntimeError("Video encoding failed")
    (output.with_suffix(".json")).write_text(
        json.dumps(
            {
                "fps": args.fps,
                "mapping_frames": len(frames),
                "orbit_frames": orbit_frames,
                "shared_camera": True,
                "map_framing": "joint fit of full maps, trajectory and camera frusta",
                "voxel_m": m["voxel"],
                "pose_source": "simulator GT, optical coordinate conversion applied",
                "frames": manifest,
            },
            indent=2,
        )
    )
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
