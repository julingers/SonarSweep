#!/usr/bin/env python3
"""Evaluate SonarSweep raw/fused maps against raw simulated depth, without ICP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from sonarsweep_mapping import write_ply

BODY_FROM_OPTICAL = np.eye(4)
BODY_FROM_OPTICAL[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]


class VoxelAccumulator:
    """Exact point-weighted voxel averages, with bounded input buffers."""
    def __init__(self, size, batch_frames=12):
        self.size = size
        self.batch_frames = batch_frames
        self.buffers = []
        self.keys = np.empty((0, 3), np.int64)
        self.xyz_sums = np.empty((0, 3), np.float64)
        self.rgb_sums = np.empty((0, 3), np.float64)
        self.counts = np.empty(0, np.float64)
        self.input_points = 0

    def add(self, points, colors):
        if not len(points):
            return
        self.buffers.append((points, colors))
        self.input_points += len(points)
        if len(self.buffers) >= self.batch_frames:
            self.flush()

    def flush(self):
        if not self.buffers:
            return
        points = np.concatenate([b[0] for b in self.buffers])
        colors = np.concatenate([b[1] for b in self.buffers])
        keys, inverse = np.unique(
            np.floor(points / self.size).astype(np.int64), axis=0, return_inverse=True
        )
        count = np.bincount(inverse)
        xyz = np.column_stack([
            np.bincount(inverse, weights=points[:, j]) for j in range(3)
        ])
        rgb = np.column_stack([
            np.bincount(inverse, weights=colors[:, j]) for j in range(3)
        ])
        self.keys, inverse = np.unique(
            np.concatenate((self.keys, keys)), axis=0, return_inverse=True
        )
        self.counts = np.bincount(inverse, weights=np.concatenate((self.counts, count)))
        xyz = np.concatenate((self.xyz_sums, xyz))
        rgb = np.concatenate((self.rgb_sums, rgb))
        self.xyz_sums = np.column_stack([
            np.bincount(inverse, weights=xyz[:, j]) for j in range(3)
        ])
        self.rgb_sums = np.column_stack([
            np.bincount(inverse, weights=rgb[:, j]) for j in range(3)
        ])
        self.buffers.clear()

    def finish(self):
        self.flush()
        if not len(self.counts):
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
        return (
            (self.xyz_sums / self.counts[:, None]).astype(np.float32),
            np.clip(self.rgb_sums / self.counts[:, None], 0, 255).astype(np.uint8),
        )


def distance_stats(distances):
    if not len(distances):
        return {key: None for key in ('mean_m', 'median_m', 'rmse_m', 'p95_m', 'max_m')}
    return dict(
        mean_m=float(np.mean(distances)), median_m=float(np.median(distances)),
        rmse_m=float(np.sqrt(np.mean(distances ** 2))),
        p95_m=float(np.percentile(distances, 95)), max_m=float(np.max(distances)),
    )


def evaluate_cloud(predicted, reference, thresholds, workers=1, reference_tree=None):
    """Directed Euclidean NN distances; inclusive thresholds, no registration."""
    if not len(reference):
        raise ValueError('Reference point cloud is empty')
    if not len(predicted):
        accuracy = np.empty(0)
        completeness = np.full(len(reference), np.inf)
    else:
        reference_tree = reference_tree or cKDTree(reference)
        accuracy = reference_tree.query(predicted, k=1, workers=workers)[0]
        completeness = cKDTree(predicted).query(reference, k=1, workers=workers)[0]
    result = dict(
        status='ok' if len(predicted) else 'empty_prediction',
        predicted_points=len(predicted), reference_points=len(reference),
        accuracy=distance_stats(accuracy),
        completeness=distance_stats(completeness) if len(predicted) else distance_stats([]),
        chamfer_l1_mean_m=(float((accuracy.mean() + completeness.mean()) / 2)
                           if len(predicted) else None),
        thresholds=[],
    )
    for threshold in thresholds:
        precision = float(np.mean(accuracy <= threshold)) if len(accuracy) else 0.
        recall = float(np.mean(completeness <= threshold))
        result['thresholds'].append(dict(
            distance_m=float(threshold), precision=precision, recall=recall,
            fscore=2 * precision * recall / (precision + recall) if precision + recall else 0.,
        ))
    return result, accuracy, completeness


def read_mapping_ply(path):
    """Read the exact binary XYZ/RGB format produced by write_ply()."""
    expected = [
        'property float x', 'property float y', 'property float z',
        'property uchar red', 'property uchar green', 'property uchar blue',
    ]
    with path.open('rb') as stream:
        header = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f'Incomplete PLY header: {path}')
            line = line.decode('ascii').strip()
            header.append(line)
            if line == 'end_header':
                break
        if (header[0] != 'ply' or 'format binary_little_endian 1.0' not in header
                or [line for line in header if line.startswith('property ')] != expected):
            raise ValueError(f'Expected mapping binary XYZ/RGB PLY: {path}')
        elements = [line for line in header if line.startswith('element ')]
        if len(elements) != 1 or not elements[0].startswith('element vertex '):
            raise ValueError(f'Expected a vertex-only mapping PLY: {path}')
        count = int(elements[0].split()[-1])
        dtype = [('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                 ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
        data = np.fromfile(stream, dtype=dtype, count=count)
        if len(data) != count or stream.read(1):
            raise ValueError(f'PLY vertex count/file size mismatch: {path}')
    points = np.column_stack([data[k] for k in ('x', 'y', 'z')])
    if not np.isfinite(points).all():
        raise ValueError(f'Non-finite PLY coordinates: {path}')
    colors = np.column_stack([data[k] for k in ('red', 'green', 'blue')])
    return points, colors


def evaluate_saved_maps(args):
    """Compare existing full maps exactly; no masking, revoxelization or ICP."""
    if (args.max_frames or args.voxel is not None or args.data is not None
            or args.predictions is not None or args.domain != 'both'):
        raise ValueError('fused-map mode uses complete saved maps; frame/domain/data/voxel overrides do not apply')
    if (not np.isfinite(args.error_max) or args.error_max <= 0
            or any(not np.isfinite(t) or t <= 0 for t in args.thresholds)
            or args.workers == 0 or args.workers < -1):
        raise ValueError('Invalid threshold, color limit or workers')
    sources = {mode: args.mapping / mode / 'map.ply' for mode in ('pred', 'gt')}
    metadata = {mode: json.loads((args.mapping / mode / 'metadata.json').read_text())
                for mode in ('pred', 'gt')}
    for key in ('sequence', 'views', 'min_depth', 'max_depth', 'voxel', 'kernel_hash'):
        if metadata['pred'].get(key) != metadata['gt'].get(key):
            raise ValueError(f'Pred/GT mapping metadata differs: {key}')
    frame_ids = {mode: [f['reference_result'] for f in m['frames']]
                 for mode, m in metadata.items()}
    if not frame_ids['pred'] or frame_ids['pred'] != frame_ids['gt']:
        raise ValueError('Pred/GT reference frames do not match')
    predicted, _ = read_mapping_ply(sources['pred'])
    reference, _ = read_mapping_ply(sources['gt'])
    for mode, points in (('pred', predicted), ('gt', reference)):
        if len(points) != metadata[mode]['map_points']:
            raise ValueError(f'{mode} PLY count differs from mapping metadata')
    metrics, accuracy, completeness = evaluate_cloud(
        predicted, reference, args.thresholds, args.workers
    )
    args.output.mkdir(parents=True, exist_ok=True)
    metrics.update(method='fused', domain='saved_maps')
    report = dict(
        reference='existing GT five-frame fused map.ply, also used for dashboard',
        prediction='existing predicted five-frame fused map.ply, also used for dashboard',
        units='metres', alignment='existing simulator world coordinates; no ICP or scale alignment',
        processing='full saved points, no extra masks, filtering or voxel averaging',
        settings=dict(voxel_m=metadata['pred']['voxel'], views=metadata['pred']['views'],
                      reference_frames=frame_ids['pred'], thresholds_m=args.thresholds,
                      error_color_max_m=args.error_max),
        sources={mode: dict(path=str(path.resolve()),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                 for mode, path in sources.items()},
        chamfer_definition='half the sum of the two directed mean Euclidean distances; unsquared',
        threshold_comparison='distance <= threshold; precision/recall/fscore in [0,1]',
        results=[metrics],
        limitations=['GT map itself has undergone depth fusion, smoothing and voxel averaging.',
                     'Point-to-point distances depend on the sampling of both saved point clouds.'],
    )
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    rows = [dict(
        predicted_points=len(predicted), reference_points=len(reference),
        accuracy_mean_m=metrics['accuracy']['mean_m'],
        completeness_mean_m=metrics['completeness']['mean_m'],
        accuracy_p95_m=metrics['accuracy']['p95_m'],
        completeness_p95_m=metrics['completeness']['p95_m'],
        chamfer_l1_mean_m=metrics['chamfer_l1_mean_m'], **threshold,
    ) for threshold in metrics['thresholds']]
    with (args.output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_ply(args.output / 'accuracy_error.ply', predicted, error_colors(accuracy, args.error_max))
    write_ply(args.output / 'completeness_error.ply', reference, error_colors(completeness, args.error_max))
    np.savez_compressed(args.output / 'distances.npz',
                        prediction_to_gt_m=accuracy, gt_to_prediction_m=completeness)
    print(json.dumps(metrics, indent=2, allow_nan=False))
    print(f'Saved evaluation: {args.output}', flush=True)
    return report


def radial_valid(depth, minimum, maximum):
    return np.isfinite(depth) & (depth > minimum) & (depth < maximum)


def rays_for(K, shape):
    v, u = np.indices(shape)
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    return pixels @ np.linalg.inv(K).T


def world_points(z, rays, pose, mask):
    points = rays[mask] * z[mask, None]
    return points @ pose[:3, :3].T + pose[:3, 3]


def error_colors(distances, maximum):
    values = np.nan_to_num(distances, nan=maximum, posinf=maximum, neginf=0)
    values = np.rint(np.clip(values / maximum, 0, 1) * 255).astype(np.uint8)
    if not len(values):
        return np.empty((0, 3), np.uint8)
    return cv2.applyColorMap(values[:, None], cv2.COLORMAP_TURBO)[:, 0, ::-1]


def evaluate(args):
    metadata_path = args.mapping / 'pred/metadata.json'
    metadata = json.loads(metadata_path.read_text())
    data = args.data or Path(metadata['data'])
    predictions = args.predictions or Path(metadata['predictions'])
    voxel = args.voxel if args.voxel is not None else metadata['voxel']
    minimum, maximum = metadata['min_depth'], metadata['max_depth']
    if voxel <= 0 or args.error_max <= 0 or any(t <= 0 for t in args.thresholds):
        raise ValueError('Voxel size, thresholds and error color limit must be positive')
    if args.max_frames < 0 or args.workers == 0 or args.workers < -1:
        raise ValueError('Invalid max-frames or workers')
    names = sorted(
        (s.strip() for s in (data / 'test.txt').read_text().splitlines() if s.strip()),
        key=lambda s: int(s.rsplit('_', 1)[1]),
    )
    frames = [row['reference_result'] for row in metadata['frames']]
    if args.max_frames:
        frames = frames[:args.max_frames]
    if not frames or len(frames) != len(set(frames)):
        raise ValueError('Empty or duplicated reference-frame selection')
    domains = ['gt-valid', 'independent'] if args.domain == 'both' else [args.domain]
    reference_acc = VoxelAccumulator(voxel)
    accumulators = {(domain, method): VoxelAccumulator(voxel)
                    for domain in domains for method in ('raw', 'fused')}
    observations = []
    for offset, index in enumerate(frames):
        sample = data / 'vfov12hfov60_test' / names[index]
        if names[index].rsplit('_', 1)[0] != metadata['sequence']:
            raise ValueError(f'Reference frame belongs to another sequence: {sample}')
        prediction = predictions / f'{index:04d}'
        K = np.loadtxt(sample / 'cropped_cam_intrinsic.txt')
        body_pose = np.loadtxt(sample / 'cam_right_pose.txt')
        if not np.allclose(body_pose, np.loadtxt(prediction / 'cam_right_pose.txt'), atol=2e-6):
            raise ValueError(f'Prediction/sample pose mismatch: {sample}')
        pose = body_pose @ BODY_FROM_OPTICAL
        gt = np.load(sample / 'cropped_depth_right.npy').squeeze()
        raw = np.load(prediction / 'output_depth.npy').squeeze()
        fused = np.load(args.mapping / 'pred/fused_depth' / f'{index:04d}.npy')
        rgb = cv2.imread(str(sample / 'cropped_cam_right.png'))
        if (gt.ndim != 2 or raw.shape != gt.shape or fused.shape != gt.shape
                or rgb is None or rgb.shape[:2] != gt.shape):
            raise ValueError(f'Depth/color dimensions do not match: {sample}')
        rgb = rgb[:, :, ::-1]
        rays = rays_for(K, gt.shape)
        ray_norm = np.linalg.norm(rays, axis=-1)
        gt_mask = radial_valid(gt, minimum, maximum)
        raw_mask = radial_valid(raw, minimum, maximum)
        fused_mask = radial_valid(fused * ray_norm, minimum, maximum)
        reference_acc.add(world_points(gt / ray_norm, rays, pose, gt_mask), rgb[gt_mask])
        for domain in domains:
            # Restrict evaluation support, never fill missing predictions using GT.
            support = gt_mask if domain == 'gt-valid' else np.ones_like(gt_mask)
            for method, z, own_mask in (
                ('raw', raw / ray_norm, raw_mask), ('fused', fused, fused_mask)
            ):
                mask = own_mask & support
                accumulators[domain, method].add(world_points(z, rays, pose, mask), rgb[mask])
        observations.append(dict(
            reference_result=index, sample=names[index], pixels=int(gt.size),
            gt_valid=int(gt_mask.sum()), raw_valid=int(raw_mask.sum()),
            fused_valid=int(fused_mask.sum()),
            raw_valid_outside_gt=int((raw_mask & ~gt_mask).sum()),
            fused_valid_outside_gt=int((fused_mask & ~gt_mask).sum()),
        ))
        if (offset + 1) % 50 == 0:
            print(f'Built clouds from {offset + 1}/{len(frames)} reference frames', flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    reference, reference_rgb = reference_acc.finish()
    if not len(reference):
        raise ValueError('No valid raw GT points in the selected frames')
    write_ply(args.output / 'reference_raw_gt.ply', reference, reference_rgb)
    reference_tree = cKDTree(reference)
    report = dict(
        units='metres', alignment='simulator GT poses; no ICP or scale alignment',
        reference='unfused original cropped_depth_right.npy at the same reference frame IDs',
        methods=dict(raw='unfused predicted radial depth, directly accumulated',
                     fused='cached predicted fusion optical-axis Z maps, directly accumulated'),
        protocols={
            'gt-valid': 'Candidate points require valid GT at the same reference pixel; missing predictions do NOT remove GT points.',
            'independent': 'Each candidate uses its own valid depths; predictions outside GT validity remain and can be penalized.',
        },
        sampling='same world-origin voxel grid; point-weighted coordinate/RGB means',
        distance_definition='Euclidean nearest-neighbor point-to-point distance, not point-to-mesh distance',
        chamfer_definition='half the sum of the two directed MEAN distances; unsquared',
        threshold_comparison='distance <= threshold; precision/recall/fscore in [0,1]',
        settings=dict(mapping=str(args.mapping), data=str(data), predictions=str(predictions),
                      voxel_m=voxel, min_radial_depth_m=minimum, max_radial_depth_m=maximum,
                      thresholds_m=args.thresholds, error_color_max_m=args.error_max,
                      reference_frames=frames, source_metadata=str(metadata_path),
                      fusion_kernel_hash=metadata.get('kernel_hash')),
        reference_input_points=reference_acc.input_points,
        observations=observations, results=[],
        limitations=[
            'Reference covers the selected camera observations, not unseen simulator surfaces.',
            'Point sampling and voxel size affect scores, especially thresholds near the voxel size.',
            'Fusion includes smoothing/hole filling; GT is never fused or smoothed for this evaluation.',
            'Raw and fused candidates both use only the fusion window-center frames for fair coverage.',
        ],
    )
    rows = []
    for (domain, method), accumulator in accumulators.items():
        points, rgb = accumulator.finish()
        metrics, accuracy, completeness = evaluate_cloud(
            points, reference, args.thresholds, args.workers, reference_tree
        )
        metrics.update(domain=domain, method=method, input_points=accumulator.input_points)
        report['results'].append(metrics)
        destination = args.output / domain / method
        destination.mkdir(parents=True, exist_ok=True)
        write_ply(destination / 'map.ply', points, rgb)
        write_ply(destination / 'accuracy_error.ply', points, error_colors(accuracy, args.error_max))
        write_ply(destination / 'completeness_error.ply', reference, error_colors(completeness, args.error_max))
        np.savez_compressed(destination / 'distances.npz',
                            prediction_to_gt_m=accuracy, gt_to_prediction_m=completeness)
        for threshold in metrics['thresholds']:
            row = dict(domain=domain, method=method, predicted_points=len(points),
                       reference_points=len(reference),
                       accuracy_mean_m=metrics['accuracy']['mean_m'],
                       completeness_mean_m=metrics['completeness']['mean_m'],
                       accuracy_p95_m=metrics['accuracy']['p95_m'],
                       completeness_p95_m=metrics['completeness']['p95_m'],
                       chamfer_l1_mean_m=metrics['chamfer_l1_mean_m'], **threshold)
            rows.append(row)
        print(f'{domain}/{method}: accuracy={metrics["accuracy"]["mean_m"]}, '
              f'completeness={metrics["completeness"]["mean_m"]}', flush=True)
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    with (args.output / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Shared fixed color legend for error PLY files: blue=zero, red=clipped maximum.
    legend = np.full((90, 600, 3), 245, np.uint8)
    gradient = np.linspace(0, 255, 560, dtype=np.uint8)[None, :]
    legend[15:40, 20:580] = cv2.resize(cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO), (560, 25))
    for x, text in ((20, '0 m'), (220, 'Point-to-point error'), (490, f'{args.error_max:g} m+')):
        cv2.putText(legend, text, (x, 65), cv2.FONT_HERSHEY_SIMPLEX, .45, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(str(args.output / 'error_legend.png'), legend)
    print(f'Saved evaluation: {args.output}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping', type=Path, default=Path('/data/jl/SonarSweep/analysis_output/mapping'))
    parser.add_argument('--data', type=Path, help='Override source dataset root from metadata')
    parser.add_argument('--predictions', type=Path, help='Override prediction root from metadata')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reference', choices=['raw-depth', 'fused-map'], default='raw-depth',
                        help='Raw GT depth reference, or compare existing GT/Pred maps exactly')
    parser.add_argument('--domain', choices=['both', 'gt-valid', 'independent'], default='both')
    parser.add_argument('--voxel', type=float, help='Default: mapping metadata voxel size')
    parser.add_argument('--thresholds', nargs='+', type=float, default=[.02, .05, .10])
    parser.add_argument('--error-max', type=float, default=.10, help='Fixed error color maximum in metres')
    parser.add_argument('--workers', type=int, default=1, help='KD-tree query workers; -1 uses all CPUs')
    parser.add_argument('--max-frames', type=int, default=0)
    args = parser.parse_args()
    args.output = args.output or args.mapping / ('evaluation_fused_gt' if args.reference == 'fused-map' else 'evaluation')
    if args.reference == 'fused-map':
        evaluate_saved_maps(args)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
