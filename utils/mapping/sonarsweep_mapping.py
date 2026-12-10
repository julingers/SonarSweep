#!/usr/bin/env python3
"""Adapt SonarSweep predictions to RTDense3DMapping's native confidence fusion."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


def native_fusion(repo, build):
    """Compile the upstream fusion kernel without its unused PCL/SfM dependencies."""
    source = (repo / "src/fusion.cpp").read_text()
    source = source[source.index("void confidence_fusion(") :]
    # Forward splatting writes shared destination pixels; serial execution avoids races.
    source = "\n".join(
        s for s in source.splitlines() if not s.startswith("#pragma omp") # Remove OpenMP pragmas to avoid race conditions
    )
    # All depth_refs have already been warped into ReferenceFrame, including initial_f.
    source = source.replace(
        "Mat Trw = mapLocalId2Frame[initial_lid].mTcw;",
        "Mat Trw = ReferenceFrame.mTcw;",
    )
    # Free-space lookup must sample the original supporting image, not its warped copy.
    source = source.replace(
        "C -= conf_refs[lid].at<float>(v_c,u_c);",
        "C -= views.at(lid).mConfMap.at<float>(v_c,u_c);",
    )
    prefix = r"""
#include <opencv2/opencv.hpp>
#include <vector>
#include <deque>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <cmath>
using namespace std;
using namespace cv;
struct Frame { Mat mDepthMap, mConfMap, mTcw; unsigned long mIndex; };
float med_filt(const Mat &p, int w, int minimum) {
    vector<float> values;
    for(int y=0;y<w;++y) for(int x=0;x<w;++x)
        if(p.at<float>(y,x)>0) values.push_back(p.at<float>(y,x));
    sort(values.begin(),values.end());
    return int(values.size())<minimum ? p.at<float>(w/2,w/2) : values[values.size()/2];
}
"""
    wrapper = r"""
extern "C" int fuse(int n,int h,int w,float* depths,float* confs,float* poses,
                    float* k,float* out,float pre,float post,float support) {
    try {
        deque<Frame> frames;
        for(int i=0;i<n;++i) {
            Frame f; f.mIndex=i;
            f.mDepthMap=Mat(h,w,CV_32F,depths+i*h*w);
            f.mConfMap=Mat(h,w,CV_32F,confs+i*h*w);
            f.mTcw=Mat(4,4,CV_32F,poses+i*16);
            frames.push_back(f);
        }
        Mat K(3,3,CV_32F,k), result=Mat::zeros(h,w,CV_32F), confidence=Mat::zeros(h,w,CV_32F);
        vector<Mat> unused;
        confidence_fusion(Size(w,h),result,confidence,K,unused,frames,n/2,pre,post,support);
        result.copyTo(Mat(h,w,CV_32F,out));
        return 0;
    } catch(const std::exception& e) { cerr<<e.what()<<endl; return 1; }
}
"""
    code = prefix + source + wrapper
    build.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(code.encode()).hexdigest()[:12]
    cpp, library = build / f"fusion_{digest}.cpp", build / f"fusion_{digest}.so"
    if not library.exists():
        cpp.write_text(code)
        flags = subprocess.check_output(
            ["pkg-config", "--cflags", "--libs", "opencv4"], text=True
        ).split()
        subprocess.run(
            [
                "g++",
                "-std=c++11",
                "-O3",
                "-shared",
                "-fPIC",
                str(cpp),
                "-o",
                str(library),
            ]
            + flags,
            check=True,
        )
    lib = ctypes.CDLL(str(library.resolve()))
    pointer = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.fuse.argtypes = [ctypes.c_int] * 3 + [pointer] * 5 + [ctypes.c_float] * 3
    lib.fuse.restype = ctypes.c_int
    return lib, digest


def read_frame(sample, prediction, mode, minimum, maximum):
    K = np.loadtxt(sample / "cropped_cam_intrinsic.txt")
    pose = np.loadtxt(prediction / "cam_right_pose.txt")
    if not np.allclose(pose, np.loadtxt(sample / "cam_right_pose.txt"), atol=2e-6):
        raise ValueError(f"Prediction/sample pose mismatch: {sample}")
    radial = np.load(
        prediction / ("output_depth.npy" if mode == "pred" else "gt_depth.npy")
    ).squeeze()
    if radial.ndim != 2:
        raise ValueError(f"Expected HxW depth: {prediction}")
    color = cv2.imread(str(sample / "cropped_cam_right.png"))
    if color is None or color.shape[:2] != radial.shape:
        raise ValueError(f"Crop/depth resolution mismatch: {sample}")
    v, u = np.indices(radial.shape)
    rays = np.stack(
        ((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)), -1
    )
    valid = np.isfinite(radial) & (radial > minimum) & (radial < maximum)
    depth = np.where(valid, radial / np.linalg.norm(rays, axis=-1), 0).astype(
        np.float32
    )
    # Original ROS pose is world <- body; body axes: forward, left, up.
    body_from_optical = np.eye(4)
    body_from_optical[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    world_from_optical = pose @ body_from_optical
    return (
        depth,
        valid.astype(np.float32),
        np.linalg.inv(world_from_optical).astype(np.float32),
        K.astype(np.float32),
        color,
        world_from_optical,
    )


def voxel_reduce(points, colors, voxel):
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    xyz = np.column_stack(
        [np.bincount(inverse, weights=points[:, i]) / counts for i in range(3)]
    )
    rgb = np.column_stack(
        [np.bincount(inverse, weights=colors[:, i]) / counts for i in range(3)]
    )
    return xyz.astype(np.float32), rgb.astype(np.uint8)


def write_ply(path, points, colors):
    data = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    for i, key in enumerate(("x", "y", "z")):
        data[key] = points[:, i]
    for i, key in enumerate(("red", "green", "blue")):
        data[key] = colors[:, i]
    with path.open("wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                % len(points)
                + "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
        )
        data.tofile(f)


def video(path, clouds, colors, title, fps):
    points = np.concatenate(clouds)
    # Fixed orthographic view and bounds so scene growth stays visible.
    view = np.array(
        [[0.707, -0.408, 0.577], [-0.707, -0.408, 0.577], [0, 0.816, 0.577]]
    )
    projected = points @ view
    low, high = np.percentile(projected[:, :2], [1, 99], axis=0)
    scale = min(850 / max(high[0] - low[0], 0.01), 580 / max(high[1] - low[1], 0.01))
    center = (low + high) / 2
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1000, 720)
    )
    if not writer.isOpened():
        raise RuntimeError("VideoWriter could not open output")
    canvas = np.full((720, 1000, 3), 24, np.uint8)
    for i, (cloud, rgb) in enumerate(zip(clouds, colors)):
        p = cloud @ view
        xy = (p[:, :2] - center) * scale + [500, 360]
        xy[:, 1] = 720 - xy[:, 1]
        xy = xy.astype(int)
        valid = (
            (xy[:, 0] >= 0) & (xy[:, 0] < 1000) & (xy[:, 1] >= 60) & (xy[:, 1] < 720)
        )
        canvas[xy[valid, 1], xy[valid, 0]] = rgb[valid, ::-1]
        frame = canvas.copy()
        cv2.putText(
            frame,
            f"{title} | fused frame {i+1}/{len(clouds)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 240, 240),
            1,
        )
        writer.write(frame)
    writer.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("/data/jl/RTDense3DMapping"))
    p.add_argument("--data", type=Path, default=Path("/data/jl/data/sonarsweep"))
    p.add_argument(
        "--predictions",
        type=Path,
        default=Path("/data/jl/SonarSweep/result/vfov12hfov60_test/test"),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("/data/jl/SonarSweep/analysis_output/mapping"),
    )
    p.add_argument("--mode", choices=["pred", "gt"], default="pred")
    p.add_argument(
        "--save-frames",
        action="store_true",
        help="Cache fused Z maps for dashboard rendering",
    )
    p.add_argument(
        "--skip-video", action="store_true", help="Skip the original simple playback"
    )
    p.add_argument("--sequence", default="test")
    p.add_argument("--views", type=int, default=5)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--min-depth", type=float, default=0.5)
    p.add_argument("--max-depth", type=float, default=5.0)
    p.add_argument("--support-ratio", type=float, default=0.05)
    p.add_argument("--post-confidence", type=float, default=1.0)
    p.add_argument("--voxel", type=float, default=0.02)
    p.add_argument("--fps", type=float, default=15.0)
    args = p.parse_args()
    if args.views < 1 or args.views % 2 != 1 or args.voxel <= 0:
        p.error("--views must be positive and odd; --voxel must be positive")
    # Match exactly RetrieveFolderFull sorting and test.py batch-size=1 numbering.
    names = (args.data / "test.txt").read_text().splitlines()
    names = sorted(
        (s.strip() for s in names if s.strip()), key=lambda s: int(s.rsplit("_", 1)[1])
    )
    rows = [
        (i, args.data / "vfov12hfov60_test" / name, args.predictions / f"{i:04d}")
        for i, name in enumerate(names)
        if name.rsplit("_", 1)[0] == args.sequence
    ]
    if args.max_frames:
        rows = rows[: args.max_frames]
    if len(rows) < args.views:
        p.error("Not enough frames for selected window")
    output = args.output / args.mode
    output.mkdir(parents=True, exist_ok=True)
    library, digest = native_fusion(args.repo, args.output / "build")
    cache, clouds, colors, stats = [], [], [], []
    reference_K = None
    for index, sample, prediction in rows:
        frame = read_frame(
            sample, prediction, args.mode, args.min_depth, args.max_depth
        )
        if reference_K is None:
            reference_K = frame[3]
        if not np.allclose(frame[3], reference_K):
            raise ValueError("Intrinsics changed within sequence")
        if cache and frame[0].shape != cache[0][0].shape:
            raise ValueError("Image dimensions changed")
        cache.append(frame)
        if len(cache) < args.views:
            continue
        depth, conf, pose = [
            np.ascontiguousarray(np.stack([f[i] for f in cache]), dtype=np.float32)
            for i in range(3)
        ]
        result = np.zeros_like(depth[0])
        h, w = result.shape
        status = library.fuse(
            args.views,
            h,
            w,
            depth,
            conf,
            pose,
            reference_K,
            result,
            0.5,
            args.post_confidence,
            args.support_ratio,
        )
        if status:
            raise RuntimeError("Native fusion failed")
        ref = cache[args.views // 2]
        if args.save_frames:
            (output / "fused_depth").mkdir(exist_ok=True)
            np.save(output / "fused_depth" / f"{index-args.views//2:04d}.npy", result)
        valid = np.isfinite(result) & (result > 0)
        v, u = np.nonzero(valid)
        z = result[valid]
        K = ref[3]
        xyz = np.column_stack(
            ((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z)
        )
        world = xyz @ ref[5][:3, :3].T + ref[5][:3, 3]
        clouds.append(world.astype(np.float32))
        colors.append(ref[4][valid, ::-1])
        stats.append(
            {"reference_result": index - args.views // 2, "points": len(world)}
        )
        cache.pop(0)
    if not any(len(c) for c in clouds):
        raise RuntimeError("Fusion produced no valid points")
    xyz, rgb = voxel_reduce(np.concatenate(clouds), np.concatenate(colors), args.voxel)
    write_ply(output / "map.ply", xyz, rgb)
    if not args.skip_video:
        video(
            output / "mapping.mp4",
            clouds,
            colors,
            f"SonarSweep {args.mode} + RTDense3DMapping",
            args.fps,
        )
    metadata = dict(vars(args))
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in metadata.items()}
    metadata.update(
        kernel_hash=digest,
        input_frames=len(rows),
        fused_frames=len(clouds),
        map_points=len(xyz),
        confidence="uniform 1 for valid depth; network uncertainty is not calibrated confidence",
        frames=stats,
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(xyz)} points: {output}/map.ply")


if __name__ == "__main__":
    main()
