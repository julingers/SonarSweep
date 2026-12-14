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

Both maps share the exact perspective camera and framing. The camera fits both
complete maps, their trajectory and camera frusta to fill the map panels, while
reserving space for the panel footers. The original sensor and depth/error panels
are retained. The view stays fixed during mapping; the final orbit keeps
sensor images at the last reference frame and labels that hold explicitly.
Historical points are accumulated as weighted 2 cm voxel means. RGB texture gets
the same fixed display gamma on both sides. Frames are rendered with NumPy
perspective projection and per-pixel nearest-depth selection, then composed with
OpenCV and streamed to ffmpeg. No graphics display, VTK, or GPU is required.
Trajectory/frustum overlays are drawn on top for visibility. A 1 m grid is a
visual reference plane, not an estimated seabed.

## Quantitative map evaluation

```bash
python3 utils/mapping/evaluate_mapping.py
# Short validation run / alternate distance thresholds:
python3 utils/mapping/evaluate_mapping.py --max-frames 20 --output /tmp/map-eval
python3 utils/mapping/evaluate_mapping.py --thresholds 0.02 0.05 0.10
# Analytical metric tests:
python3 -m unittest discover -s utils/mapping -p 'test_evaluate_mapping.py' -v
```

Requires NumPy, SciPy and OpenCV (already listed in the project requirements), plus
fused caches generated with `--save-frames`. No C++ compilation is needed during
evaluation. Paths and depth limits default to `pred/metadata.json`; `--data` and
`--predictions` can override input roots. The default output directory is
`analysis_output/mapping/evaluation/`.

Reference: original `cropped_depth_right.npy` transformed by simulator poses,
without depth fusion, smoothing or hole filling. Evaluation uses exactly the
same middle/reference frames for the raw-prediction baseline, cached fused maps
and GT. This prevents endpoint or trajectory coverage differences from favoring
either candidate. All clouds use one global voxel grid (default 2 cm). Fused Z
is converted to radial distance when checking the common valid range (0.5–5 m).
No ICP, estimated scale or registration correction is applied.

Two protocols are reported by default (`--domain both`):

- `gt-valid`: only candidate pixels whose corresponding original GT pixel is
  valid are evaluated. Missing/invalid predictions do **not** remove GT reference
  points, so incomplete predictions are still penalized by recall.
- `independent`: candidates keep all their own valid points, including pixels
  without valid GT. This exposes unsupported predictions, although some points
  without GT evidence cannot be conclusively classified as incorrect.

`raw` directly accumulates predicted depths; `fused` accumulates cached five-view
fusion outputs. Neither candidate uses GT to fill or correct predicted depths.
The GT-valid support mask is for evaluation only, not part of deployed mapping.

Outputs:

- `metrics.csv`: one row per domain/method/distance threshold. Distances in metres;
  precision, recall and F-score are fractions in [0,1].
- `metrics.json`: settings, exact reference-frame IDs, per-frame validity counts,
  directed distance mean/median/RMSE/P95/max and threshold scores.
- `reference_raw_gt.ply`: the unfused GT reference cloud.
- `{domain}/{raw,fused}/map.ply`: evaluated RGB cloud.
- `accuracy_error.ply`: candidate points colored by distance to nearest GT point.
- `completeness_error.ply`: GT points colored by distance to nearest candidate.
- `distances.npz`: the two full directed distance arrays, matching the point order
  in the evaluated map / reference PLY respectively.
- `error_legend.png`: fixed shared blue-to-red error scale, default 0–10 cm.

Accuracy is mean candidate-to-GT nearest-neighbor Euclidean distance;
completeness is mean GT-to-candidate distance. P95 is reported in each direction.
`chamfer_l1_mean_m` is **half the sum of these two means**, not squared Chamfer.
Thresholds use `distance <= threshold`; F-score is the harmonic mean of precision
and recall. An empty prediction has zero threshold scores and undefined distance
means (JSON null), never a perfect score. An empty GT reference is an error.

This is a point-to-point comparison against observed GT geometry, not against
unseen scene surfaces or a simulator mesh. Voxel sampling affects scores,
especially at the 2 cm threshold. Use the same voxel setting for comparisons.

To instead treat the existing dashboard GT **fused map** as reference and directly
evaluate the existing predicted fused map:

```bash
python3 utils/mapping/evaluate_mapping.py --reference fused-map
```

This reads `gt/map.ply` and `pred/map.ply` exactly, without extra masking,
revoxelization, ICP or scale alignment. It verifies matching mapping settings,
reference frame IDs and point counts; reports include SHA-256 hashes of both
source maps. Output goes to `evaluation_fused_gt/` so previous raw-GT evaluation
results are preserved. It exports `metrics.json`, `metrics.csv`, `distances.npz`
and the two directed error-colored PLY clouds (fixed 0–10 cm color range by
default). The GT reference in this mode has itself undergone five-frame fusion,
hole filling, smoothing and voxel averaging; it is not the raw-depth reference.
