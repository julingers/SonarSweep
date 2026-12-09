# SonarSweep → RTDense3DMapping demo

This adapter calls the C++ `confidence_fusion` implementation from the local
RTDense3DMapping repository. It skips stereo matching and plane sweep because
SonarSweep already supplies metric depth. This is sliding-window depth fusion
and world-space point accumulation, not TSDF or SLAM.

## Run

From `/data/jl/SonarSweep`:

```bash
python3 utils/mapping/sonarsweep_mapping.py
python3 utils/mapping/sonarsweep_mapping.py --mode gt
```

Requires Python 3, NumPy, OpenCV Python, g++, pkg-config and OpenCV C++ development
libraries (`pkg-config --cflags --libs opencv4`). No PCL, ROS, GPU or retraining is
needed for this adapter. Defaults point to the existing local data, prediction
and RTDense3DMapping directories; use `--help` to override them.

Outputs under `analysis_output/mapping/{pred,gt}/`:

- `map.ply`: RGB world-coordinate point cloud, averaged in 2 cm voxels. Open with
  CloudCompare or MeshLab for interactive viewing.
- `mapping.mp4`: fixed-view progressive reconstruction playback, at 15 fps.
  This is offline playback, not a measured real-time system.
- `metadata.json`: configuration, frame counts and per-reference point counts.

Use `--max-frames 30` for a short run, `--views 5` for the fusion window,
`--support-ratio 0.05` for a 5% depth consistency interval, and `--voxel 0.02`
for 2 cm output voxels. With 5 views, the first and last two frames are not
reference frames. The source confidence threshold remains 0.5 and the default
post-fusion confidence threshold is 1.0.

## Geometry and matching

- Predict with `test.py --batch-size 1`, preserving its default numeric sample
  sorting and numbering. The adapter reproduces that sorting of `test.txt`, then
  checks each saved prediction pose against its source sample pose. If predictions
  came from another split or ordering, regenerate them or explicitly adapt matching.
- Uses `cropped_cam_intrinsic.txt` and `cropped_cam_right.png`; rejects a color/depth
  size mismatch. Full-size `cam_image_full.png` must not be resized arbitrarily.
- Model depth and simulator depth are treated as radial camera distance. They are
  converted to optical-axis Z before calling the upstream fusion kernel.
- Saved pose is world-from-camera-body. Assumes the simulator's ROS body axes
  (X forward, Y left, Z up), converts optical points (X right, Y down, Z forward)
  to body, then inverts the resulting pose to supply the kernel's world-to-optical
  `mTcw`. A simulator with another TF convention requires changing that rotation.
- Uses known simulator poses; localization and loop closure are not evaluated.
- `--sequence test` selects `test_<number>` samples only. Different trajectories
  must be processed separately.
- Confidence is 1 for finite radial depth in (0.5, 5) metres and 0 otherwise.
  SonarSweep uncertainty is not automatically equivalent to this repository's
  stereo confidence. Its raw variance is deliberately not substituted.

## Validation

A synthetic constant-depth plane with five translated cameras retains its 2 m
depth after native fusion. On six sampled adjacent test-frame pairs, the median
radial-depth reprojection discrepancy with the documented axis conversion is
about 1.6 mm (about 24 mm without it). This is a consistency check, not a complete
reconstruction accuracy evaluation.

## How upstream code is reused

The first run extracts `src/fusion.cpp` from `--repo`, generates a minimal native
wrapper and compiles a cached shared library under the output build directory.
It retains upstream confidence fusion, hole filling and median smoothing. It
omits unused PCL/SfM headers, and applies three explicit fixes in the generated
copy (the original repository is unchanged):

1. Serializes forward splatting to avoid concurrent depth/confidence writes.
2. Uses the actual reference camera for the free-space backprojection, because
   all candidate depths have already been warped into that reference image.
3. Samples free-space confidence in the original supporting image rather than
   indexing its already-warped confidence image with supporting-view coordinates.

The demo builds world points with NumPy instead of calling upstream
`generated_point_clouds`: that function accesses a 4x1 matrix as `(0,3)` and
performs invalid homogeneous normalization. The adapter also avoids the upstream
worker's unjoined-thread/global-map saving race by running fusion synchronously.
The upstream statistical outlier filter is not reproduced; final voxel averaging
is an additional output reduction step.

Consequently this is an adapted demo using the repository's fusion kernel, not
an unchanged execution or benchmark of its complete stereo pipeline.

## Pose and sensor dashboard

```bash
# Cache fused Z images once for both streams (also rebuilds their final maps).
python3 utils/mapping/sonarsweep_mapping.py --save-frames --skip-video
python3 utils/mapping/sonarsweep_mapping.py --mode gt --save-frames --skip-video

# Render full-HD comparison with a four-second synchronized final orbit.
python3 utils/mapping/render_dashboard.py
```

The default output is `analysis_output/mapping/dashboard.mp4` (H.264, 1920x1080,
15 fps). `dashboard.json` records the exact source reference frame and sample
name for every mapping frame; snapshots are saved at the start, middle and end.
Use `--max-frames 30 --orbit-seconds 0 --output /tmp/preview.mp4` for a preview.

The dashboard adds world-space camera trajectories, optical-axis triads and
intrinsics-derived frusta, current-frame point highlighting, full camera images
with crop outlines, native Cartesian/rectangular sonar, raw predicted radial
depth and absolute error. Every panel uses the same window-center reference
frame. The error panel uses finite prediction values and GT in the configured
valid range; errors above 0.5 m saturate. MAE describes the raw prediction, not
fused-map accuracy. Depth colors are fixed to 0–5 m for the default run.

Both maps share the exact perspective camera and framing; the final orbit keeps
sensor images at the last reference frame and labels that hold explicitly.
Historical points are accumulated as weighted 2 cm voxel means. RGB texture gets
the same fixed display gamma on both sides. Frames are rendered with NumPy
perspective projection and per-pixel nearest-depth selection, then composed with
OpenCV and streamed to ffmpeg. No graphics display, VTK, or GPU is required.
Trajectory/frustum overlays are drawn on top for visibility. A 1 m grid is a
visual reference plane, not an estimated seabed.
