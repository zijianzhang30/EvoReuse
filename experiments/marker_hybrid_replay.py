"""Replay only the public d8 observations of the hybrid marker grasp."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from EvoReuse.experiments.marker_hybrid_geometry import GeometryView, refine_landmarks
from EvoReuse.verification.object_report import _transform


def rgb_digest(rgb):
    return sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def _archived_file(archive, relative):
    path = (archive/relative).resolve()
    if not path.is_relative_to(archive) or not path.is_file():
        raise ValueError('Missing RGB-D evidence or unexpected archive path')
    return path


def _read_json(path):
    return json.loads(path.read_bytes())


def _pixels(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def archived_views(archive, named_masks):
    archive = archive.resolve()
    before_dir = archive/'hybrid_grasp/before'
    selection = _read_json(archive/'hybrid_grasp/landmarks/landmarks.json')
    image_path = before_dir/'overview.png'
    if selection['status'] != 'selected' or sha256(image_path.read_bytes()).hexdigest() != selection['metadata']['image_sha256']:
        raise ValueError('GPT landmarks are missing or refer to a different overview')
    pose = _read_json(before_dir/'robot.json')['arms']['right']['tcp_pos']
    with (archive/'episode.jsonl').open() as stream:
        records = (json.loads(line) for line in stream)
        decision = next(row for row in records if row.get('event') == 'transition' and row.get('step') == 8)
    observation = decision['observation']
    holder, = [arm for arm, state in observation['robot'].items()
               if np.allclose(state['tcp_pose_world_wxyz'][:3], pose, rtol=0, atol=1e-7)]
    cameras = {view['camera']: view for view in observation['rgb']}
    selected_cameras = ('overview', holder+'_wrist')
    if set(named_masks) - set(selected_cameras):
        raise ValueError('Masks must come from overview or the observed holder wrist')
    visible = [cameras[camera] for camera in selected_cameras]
    if len({(item['calibration']['capture_id'], item['time_s']) for item in visible}) != 1:
        raise ValueError('The archive does not contain synchronized RGB-D views')

    result, provenance = [], []
    for camera, view in zip(selected_cameras, visible, strict=True):
        calibration, depth_meta = view['calibration'], view['depth']
        if (depth_meta['aligned_to'] != 'rgb' or depth_meta['quantity'] != 'optical_axis_z' or depth_meta['unit'] != 'm'
                or depth_meta['capture_id'] != calibration['capture_id'] or any(calibration['distortion'])):
            raise ValueError('Expected registered full-resolution metric RGB-D')
        rgb = _pixels(_archived_file(archive, view['path']))
        depth = np.load(_archived_file(archive, depth_meta['path']), allow_pickle=False)
        if rgb.shape[:2] != depth.shape or list(depth.shape[::-1]) != calibration['resolution']:
            raise ValueError('RGB, depth and calibration dimensions disagree')
        depth_digest = sha256(np.ascontiguousarray(depth).tobytes()).hexdigest()
        pixel_digest = rgb_digest(rgb)
        if camera == 'overview' and rgb_digest(_pixels(image_path)) != pixel_digest:
            raise ValueError('The archived native overview does not match the image seen by GPT')
        fx, fy, cx, cy = calibration['intrinsics_fx_fy_cx_cy']
        intr = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        ext = _transform(calibration['T_world_camera_pose_wxyz'])
        masks = named_masks.get(camera, {})
        if any(digest != pixel_digest or shape.shape != depth.shape for digest, shape in masks.values()):
            raise ValueError(f'A {camera} mask belongs to a different RGB frame')
        arrays = {part: mask for part, (_, mask) in masks.items()}
        result.append(GeometryView(camera, rgb, depth, intr, ext, arrays))
        provenance.append({'camera': camera, 'capture_id': calibration['capture_id'],
                           'simulation_time_s': view['time_s'], 'image_rgb_sha256': pixel_digest,
                           'depth_sha256': depth_digest, 'calibration': calibration,
                           'mask_parts': {part: rgb_digest(mask) for part, mask in arrays.items()}})
    return result, provenance, selection['arguments']


def _load_masks(summary_path, inputs):
    summary = _read_json(summary_path)
    reports = {row['id']: row for row in summary['reports']}
    masks = {}
    for camera, part, record_id in inputs:
        receipt = reports[record_id]
        if not receipt['found'] or Path(receipt['mask_file']).name != receipt['mask_file']:
            raise ValueError('Use an observed, local SAM3 mask')
        array_path = summary_path.parent/receipt['mask_file']
        if sha256(array_path.read_bytes()).hexdigest() != receipt['mask_file_sha256']:
            raise ValueError('The SAM3 mask archive changed after the segmentation run')
        with np.load(array_path, allow_pickle=False) as files:
            mask = files['mask']
        if (mask.ndim != 2 or mask.dtype != bool or not mask.any()
                or rgb_digest(mask) != receipt['mask_sha256']):
            raise ValueError('Expected a nonempty, hash-bound native SAM3 binary mask')
        camera_masks = masks.setdefault(camera, {})
        if part in camera_masks:
            raise ValueError('Multiple masks for the same view part')
        camera_masks[part] = (receipt['image_rgb_sha256'], mask)
    return masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--mask-summary', type=Path, required=True)
    parser.add_argument('--mask', action='append', nargs=3, metavar=('CAMERA', 'PART', 'RECORD_ID'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    views, provenance, points = archived_views(args.archive, _load_masks(args.mask_summary, args.mask))
    primary, *other = views
    result = {'episode': args.archive.name, 'inputs': provenance, 'gpt_points': points,
              'overview_only': refine_landmarks(primary, points),
              'with_wrist': refine_landmarks(primary, points, auxiliary=other), 'simulation_actions': 0}
    with args.out.open('x') as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
