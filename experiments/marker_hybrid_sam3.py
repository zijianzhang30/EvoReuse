"""Read full official SAM3 masks in an experiment-side policy interpreter."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import time

import numpy as np


IMAGE_LIMIT = 32 * 1024 * 1024
METADATA_LIMIT = 64 * 1024


def _send(connection, data):
    connection.sendall(struct.pack('!I', len(data)))
    connection.sendall(data)


def _read_exact(connection, length):
    data = bytearray(length)
    remaining = memoryview(data)
    while remaining:
        count = connection.recv_into(remaining)
        if not count:
            raise EOFError('Dense SAM3 worker closed the connection')
        remaining = remaining[count:]
    return data


def _receive(connection, bound):
    length, = struct.unpack('!I', _read_exact(connection, 4))
    if length > bound:
        raise ValueError('Dense SAM3 response exceeds its registered bound')
    return _read_exact(connection, length)


def _json_send(connection, value):
    _send(connection, json.dumps(value, allow_nan=False).encode())


def _serve(connection, checkpoint):
    from pyrualean.hosts.sam3_local import shared

    while True:
        try:
            request = json.loads(_receive(connection, METADATA_LIMIT))
        except EOFError:
            return
        try:
            data = _receive(connection, IMAGE_LIMIT)
            rgb = np.frombuffer(data, dtype=np.uint8).reshape(request['shape'])
            result = shared(checkpoint).segment(rgb, text_prompt=request['text_prompt'],
                                                point=request['point'], min_score=request['min_score'])
            response = {'engine_found': result.found, 'score': result.score, 'box': result.box,
                        'engine_reason': result.reason}
            payload = b''
            if result.found:
                mask = np.asarray(result.mask)
                if mask.dtype != np.bool_ or mask.shape != rgb.shape[:2] or not mask.any():
                    raise ValueError('The official mask is not a nonempty bool array aligned to the RGB view')
                payload = np.packbits(mask, axis=None, bitorder='little').tobytes()
            _json_send(connection, response)
            _send(connection, payload)
        except (EOFError, OSError, ValueError, RuntimeError) as error:
            _json_send(connection, {'error': f'{type(error).__name__}: {error}'})
            _send(connection, b'')


class DenseSAM3:
    """Run the existing policy SAM3 on public RGB. A returned mask never implies object identity."""

    def __init__(self, checkpoint, *, python, official_source, log_path, timeout_s=120):
        self.checkpoint = Path(checkpoint).resolve()
        self.python = Path(python).resolve()
        self.official_source = Path(official_source).resolve()
        self.log_path = Path(log_path)
        if not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('Dense SAM3 requires a finite positive timeout')
        self.timeout_s = timeout_s
        self.process = self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _start(self):
        parent, child = socket.socketpair()
        try:
            with self.log_path.open('ab') as log:
                arguments = [str(self.python), str(Path(__file__).resolve()), '--worker-fd', str(child.fileno()),
                             '--checkpoint', str(self.checkpoint)]
                self.process = subprocess.Popen(arguments, pass_fds=(child.fileno(),), stdout=log, stderr=log,
                                                env={**os.environ, 'PYTHONPATH': str(self.official_source),
                                                     'PYTHONDONTWRITEBYTECODE': '1'})
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        parent.settimeout(self.timeout_s)
        self.connection = parent

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None

    def segment(self, rgb, *, point=None, text_prompt=None, min_score=.2):
        rgb = np.asarray(rgb)
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                or not 0 < rgb.nbytes <= IMAGE_LIMIT):
            raise ValueError('Supply a nonempty native H×W×3 uint8 RGB view')
        shape = rgb.shape[:2]
        if (point is None) == (text_prompt is None):
            raise ValueError('Provide exactly one positive point or one text prompt')
        if point is not None:
            point = _pixel(point, shape)
        if text_prompt is not None and (not isinstance(text_prompt, str) or not 0 < len(text_prompt.strip()) <= 500):
            raise ValueError('Supply a short nonempty text prompt')
        if isinstance(min_score, bool) or not isinstance(min_score, (float, int)) or not 0 <= min_score <= 1:
            raise ValueError('SAM3 minimum score must be between zero and one')
        start = time.perf_counter()
        rgb_bytes = rgb.tobytes(order='C')
        try:
            if self.connection is None:
                self._start()
            _json_send(self.connection, {'shape': rgb.shape, 'point': point, 'text_prompt': text_prompt,
                                         'min_score': min_score})
            _send(self.connection, rgb_bytes)
            response = json.loads(_receive(self.connection, METADATA_LIMIT))
            count = shape[0] * shape[1]
            payload = _receive(self.connection, (count+7)//8)
            if response.get('error'):
                raise RuntimeError(response['error'])
            if len(payload) != ((count+7)//8 if response['engine_found'] else 0):
                raise ValueError('The mask byte count disagrees with the public RGB view')
            mask = (np.unpackbits(np.frombuffer(payload, dtype=np.uint8), count=count, bitorder='little')
                    .reshape(shape).astype(bool) if payload else None)
        except (OSError, EOFError, ValueError, RuntimeError) as error:
            self.close()
            raise RuntimeError(f'Dense SAM3 unavailable: {error}') from error

        geometry = _mask_geometry(mask, point)
        return {**response, **geometry, 'mask': mask,
                'image_rgb_sha256': sha256(rgb_bytes).hexdigest(),
                'mask_sha256': sha256(mask.tobytes(order='C')).hexdigest() if mask is not None else None,
                'elapsed_s': round(time.perf_counter()-start, 6)}


def _pixel(value, shape):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer))
                   or not 0 <= item < limit for item, limit in zip(value, shape, strict=True))):
        raise ValueError('Points must be zero-based [row, col] pixels in the native RGB view')
    return tuple(map(int, value))


def _mask_geometry(mask, point):
    if mask is None:
        return {'found': False, 'area_px': 0, 'centroid': None, 'mask_box_xyxy': None,
                'coverage_fraction': 0., 'contains_point': None, 'reason': 'no_mask'}
    rows, cols = np.nonzero(mask)
    contains = bool(mask[point]) if point is not None else None
    accepted = bool(rows.size) and contains is not False
    return {'found': accepted, 'area_px': int(rows.size),
            'centroid': [int(rows.mean()), int(cols.mean())] if rows.size else None,
            'mask_box_xyxy': [int(cols.min()), int(rows.min()), int(cols.max()+1), int(rows.max()+1)]
            if rows.size else None, 'coverage_fraction': float(rows.size/mask.size), 'contains_point': contains,
            'reason': None if accepted else 'empty_mask' if not rows.size else 'mask_excludes_positive_point'}


def _manifest_run(manifest, output, worker):
    from PIL import Image

    raw_manifest = manifest.read_bytes()
    specification = json.loads(raw_manifest)
    if specification.get('task_id') != 'L2-01' or specification.get('phase') != 'development':
        raise ValueError('Use recorded public L2-01 development images only')
    entries = specification['requests']
    ids = [row['id'] for row in entries]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', name) for name in ids):
        raise ValueError('Use unique simple mask request IDs')
    output.mkdir(parents=True, exist_ok=False)
    (output/'requests.json').write_bytes(raw_manifest)
    reports = []
    for row in entries:
        file = (manifest.parent/row['image']).resolve()
        with file.open('rb') as stream:
            raw = stream.read(IMAGE_LIMIT + 1)
        if not 0 < len(raw) <= IMAGE_LIMIT:
            raise ValueError(f'Public image exceeds its input bound: {file.name}')
        image_sha = sha256(raw).hexdigest()
        if image_sha != row['image_sha256']:
            raise ValueError(f'Public image hash changed for {row["id"]}')
        with Image.open(BytesIO(raw)) as image:
            if image.mode != 'RGB' or image.width*image.height*3 > IMAGE_LIMIT or image.getexif().get(274, 1) != 1:
                raise ValueError('Use the recorded native RGB image, without EXIF orientation changes')
            rgb = np.asarray(image)
        points = {label: _pixel(value, rgb.shape[:2]) for label, value in row.get('anchors', {}).items()}
        try:
            result = worker.segment(rgb, point=row.get('point'), text_prompt=row.get('text_prompt'),
                                    min_score=row.get('min_score', .2))
        except RuntimeError as error:
            result = {'found': False, 'engine_found': False, 'mask': None, 'reason': str(error)}
        mask = result.pop('mask')
        mask_file = None
        if mask is not None:
            mask_file = output/f'{row["id"]}.npz'
            np.savez_compressed(mask_file, mask=mask)
        report = {**result, 'id': row['id'], 'role': row.get('role'), 'camera': row['camera'],
                  'image': str(file), 'image_asset_sha256': image_sha,
                  'image_rgb_sha256': sha256(rgb.tobytes(order='C')).hexdigest(),
                  'shape': list(rgb.shape[:2]), 'point': row.get('point'), 'text_prompt': row.get('text_prompt'),
                  'min_score': row.get('min_score', .2), 'mask_file': mask_file.name if mask_file else None,
                  'mask_file_sha256': sha256(mask_file.read_bytes()).hexdigest() if mask_file else None,
                  'anchor_membership': {label: (bool(mask[point]) if mask is not None else None)
                                        for label, point in points.items()}}
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    (output/'summary.json').write_text(json.dumps({'schema_version': 1, 'task_id': 'L2-01',
                                                 'phase': 'development', 'reports': reports},
                                                ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-fd', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--python', type=Path)
    parser.add_argument('--official-source', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.worker_fd is not None:
        with socket.socket(fileno=args.worker_fd) as connection:
            _serve(connection, str(args.checkpoint))
    else:
        if not all((args.python, args.official_source, args.manifest, args.out)):
            parser.error('Specify --python, --official-source, --manifest and --out for an experiment')
        with DenseSAM3(args.checkpoint, python=args.python, official_source=args.official_source,
                       log_path=args.out/'worker.log') as worker:
            _manifest_run(args.manifest, args.out, worker)


if __name__ == '__main__':
    main()
