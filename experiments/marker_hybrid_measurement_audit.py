"""Replay the 173 measurement diagnostic from the archived public RGB-D data."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from EvoReuse.verification.object_witness import DEFAULTS, _match, _patch


@dataclass(frozen=True)
class Capture:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: list
    origin: np.ndarray
    rotation: np.ndarray


def _rotation(quaternion):
    w, x, y, z = quaternion
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def _capture(archive, observations, action, camera):
    frame = next(row for row in observations[action]['rgb'] if row['camera'] == camera)
    meta, depth_spec = frame['calibration'], frame['depth']
    if (depth_spec['capture_id'] != meta['capture_id']
            or depth_spec['time_s'] != meta['simulation_time_s']
            or depth_spec['quantity'] != 'optical_axis_z' or depth_spec['unit'] != 'm'
            or depth_spec['aligned_to'] != 'rgb' or any(meta['distortion'])):
        raise ValueError('Expected synchronized and rectified public optical-axis depth')
    with Image.open(archive / frame['path']) as image:
        rgb = np.array(image.convert('RGB'))
    depth = np.load(archive / depth_spec['path'], allow_pickle=False)
    if rgb.shape[:2] != depth.shape or list(depth.shape[::-1]) != meta['resolution']:
        raise ValueError('Public frame dimensions and calibration disagree')
    pose = meta['T_world_camera_pose_wxyz']
    return Capture(rgb, depth, meta['intrinsics_fx_fy_cx_cy'], np.array(pose[:3]), _rotation(pose[3:]))


def _point(frame, col, row, depth_gate=None):
    i, j = round(float(row)), round(float(col))
    if not (1 <= i < frame.depth.shape[0]-1 and 1 <= j < frame.depth.shape[1]-1):
        return None
    z = float(frame.depth[i, j])
    if not np.isfinite(z) or z <= 0:
        return None
    if depth_gate is not None:
        patch = frame.depth[i-1:i+2, j-1:j+2]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        minimum, spread = depth_gate
        if len(valid) < minimum or np.ptp(valid) > spread:
            return None
        z = float(np.median(valid))
    fx, fy, cx, cy = frame.intrinsics
    local = np.array([(col-cx)*z/fx, (cy-row)*z/fy, -z])
    return frame.origin + frame.rotation @ local


def _register_barrel(before, after, polygon, parameters):
    gray_before = cv2.cvtColor(before.rgb, cv2.COLOR_RGB2GRAY)
    gray_after = cv2.cvtColor(after.rgb, cv2.COLOR_RGB2GRAY)
    mask = np.zeros(gray_before.shape, np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 255)
    points = cv2.goodFeaturesToTrack(gray_before, parameters['max_corners'], parameters['quality_level'],
                                    parameters['minimum_separation_px'], mask=mask,
                                    blockSize=parameters['block_size_px'])
    if points is None:
        return {'retained_tracks': 0}
    flow = dict(winSize=tuple(parameters['flow_window_px']), maxLevel=parameters['flow_pyramid_level'],
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                          parameters['flow_max_iterations'], parameters['flow_epsilon']))
    target, found, _ = cv2.calcOpticalFlowPyrLK(gray_before, gray_after, points, None, **flow)
    returned, returned_ok, _ = cv2.calcOpticalFlowPyrLK(gray_after, gray_before, target, None, **flow)
    depth_gate = (parameters['depth_minimum_valid_samples'], parameters['depth_maximum_local_spread_m'])
    displacements = []
    for first, next_, back, ok, back_ok in zip(points[:, 0], target[:, 0], returned[:, 0],
                                              found[:, 0], returned_ok[:, 0], strict=True):
        if not ok or not back_ok or np.linalg.norm(first-back) > parameters['max_forward_backward_error_px']:
            continue
        world_first = _point(before, *first, depth_gate)
        world_next = _point(after, *next_, depth_gate)
        if world_first is not None and world_next is not None:
            displacements.append((world_next-world_first)*1000)
    if not displacements:
        return {'retained_tracks': 0}
    vectors = np.asarray(displacements)
    lengths = np.linalg.norm(vectors, axis=1)
    marker_axis = np.array([.7688, .449, .454])  # Approximate public overview rear-to-cap direction at d8.
    marker_axis /= np.linalg.norm(marker_axis)
    return {'retained_tracks': len(lengths), 'median_norm_mm': float(np.median(lengths)),
            'p80_norm_mm': float(np.quantile(lengths, .80)), 'max_norm_mm': float(np.max(lengths)),
            'median_axial_mm': float(np.median(vectors @ marker_axis))}


def _observations(archive):
    def transitions(stream):
        for line in stream:
            row = json.loads(line)
            if row['event'] == 'transition':
                yield row['step'], row['observation']

    with (archive / 'episode.jsonl').open() as stream:
        return dict(transitions(stream))


def analyze(archive_root, receipt):
    cv2.setNumThreads(1)
    sources, method = receipt['sources'], receipt['method']
    archives = {seed: archive_root / sources[f'seed{seed}_archive'] for seed in (173, 174)}
    observations = {seed: _observations(archive) for seed, archive in archives.items()}
    masks = {'overview': method['overview_barrel_roi'], 'right_wrist': method['holder_wrist_barrel_roi']}
    native_names = {'overview': 'overview', 'right_wrist': 'left_wrist'}
    measurements = []
    for row in receipt['barrel_registrations']:
        public_name = row['camera']
        frames = [_capture(archives[s], observations[s], d, native_names[public_name]) for s, d in row['frame_pair']]
        values = _register_barrel(*frames, masks[public_name], method['feature_parameters'])
        measurements.append({'frame_pair': row['frame_pair'], 'camera': public_name, **values})

    closed = _capture(archives[173], observations[173], sources['close_native_decision'], 'overview')
    endpoint = _capture(archives[173], observations[173], sources['after_native_decision'], 'overview')
    pixel = tuple(receipt['seed173_original_witness']['outlier_before_row_col'])
    template = _patch(closed.rgb, pixel, 7).astype(float)
    config = {**DEFAULTS, 'patch_radius_px': 7, 'search_radius_px': 22}
    matches = {}
    for label, comparison in (('after', endpoint), ('same_frame', closed)):
        matched, statistics = _match(comparison.rgb, template, pixel, config)
        shift = _point(comparison, *matched[::-1]) - _point(closed, *pixel[::-1])
        matches[label] = {'after_row_col': matched, 'norm_mm': float(np.linalg.norm(shift))*1000, **statistics}

    spans = {}
    for seed in (173, 174):
        frame = _capture(archives[seed], observations[seed], 8, 'overview')
        marks = receipt['landmark_span'][f'seed{seed}']
        row0, col0 = marks['body_row_col']
        row1, col1 = marks['cap_row_col']
        body = [_point(frame, col0+i, row0+j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        cap = [_point(frame, col1+i, row1+j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        lengths = 1000*np.linalg.norm(np.asarray(body)[:, None] - np.asarray(cap)[None], axis=2)
        spans[seed] = {'span_mm': float(lengths[4, 4]),
                       'plus_minus_1_pixel_range_mm': [float(lengths.min()), float(lengths.max())]}
    return {'kind': 'offline_public_rgbd_measurement_diagnostic', 'barrel_registrations': measurements,
            'original_matcher_comparison': matches, 'landmark_span': spans}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root', required=True, type=Path)
    parser.add_argument('--receipt', required=True, type=Path)
    args = parser.parse_args()
    report = analyze(args.archive_root, json.loads(args.receipt.read_bytes()))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
