"""Refine GPT marker hints using only current segmented public RGB-D."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeometryView:
    """One calibrated RGB-D capture, with dense boolean masks at native size."""

    camera: str
    rgb: np.ndarray
    depth: np.ndarray
    intrinsic_matrix: np.ndarray
    extrinsic_matrix: np.ndarray
    marker_masks: dict


def _prepare(view):
    rgb, depth = np.asarray(view.rgb), np.asarray(view.depth)
    intrinsic = np.asarray(view.intrinsic_matrix, dtype=float)
    extrinsic = np.asarray(view.extrinsic_matrix, dtype=float)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != depth.shape
            or intrinsic.shape != (3, 3) or extrinsic.shape != (4, 4)
            or not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all()
            or not np.allclose(intrinsic[2], [0, 0, 1]) or min(intrinsic[0, 0], intrinsic[1, 1]) <= 0
            or not np.allclose(extrinsic[3], [0, 0, 0, 1])
            or not np.allclose(extrinsic[:3, :3].T@extrinsic[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(extrinsic[:3, :3]) < .99):
        raise ValueError('Public image and depth are not paired with valid camera calibration')
    masks = {}
    for label, data in view.marker_masks.items():
        mask = np.asarray(data)
        if label not in ('marker', 'body', 'cap') or mask.shape != depth.shape or mask.dtype != np.bool_:
            raise ValueError('Expected native-resolution boolean marker/body/cap masks')
        masks[label] = mask
    if 'marker' not in masks:
        if not {'body', 'cap'} <= masks.keys():
            raise ValueError('No whole-marker or paired body-and-cap mask')
        masks['marker'] = masks['body'] | masks['cap']
    return rgb, depth, intrinsic, extrinsic, masks


def _world(depth, intrinsic, extrinsic, pixels):
    rows, cols = pixels.T
    z = depth[rows, cols]
    x = (cols-intrinsic[0, 2])*z/intrinsic[0, 0]
    y = (intrinsic[1, 2]-rows)*z/intrinsic[1, 1]
    return np.column_stack((x, y, -z)) @ extrinsic[:3, :3].T + extrinsic[:3, 3]


def _project(points, intrinsic, extrinsic):
    local = (points-extrinsic[:3, 3]) @ extrinsic[:3, :3]
    if np.any(local[:, 2] >= -.01):
        raise ValueError('Marker extent crosses the camera plane')
    cols = intrinsic[0, 2]-intrinsic[0, 0]*local[:, 0]/local[:, 2]
    rows = intrinsic[1, 2]+intrinsic[1, 1]*local[:, 1]/local[:, 2]
    return np.rint(np.column_stack((rows, cols))).astype(int)


def _support(prepared, origin, direction):
    _, depth, intrinsic, extrinsic, masks = prepared
    pix = np.argwhere(masks['marker'] & np.isfinite(depth) & (depth > 0))
    points = _world(depth, intrinsic, extrinsic, pix)
    delta = points-origin
    t = delta@direction
    radius = np.linalg.norm(delta-t[:, None]*direction, axis=1)
    keep = (radius < .015) & (t > -.115) & (t < .145)
    coverage = int(keep.sum())/max(1, len(pix))
    return points[keep], pix[keep], coverage, len(pix)


def _axis_fit(points, origin, seed_axis):
    position = (points-origin)@seed_axis
    bins = np.floor(position/.004).astype(int)
    centers = np.array([np.median(points[bins == i], axis=0)
                        for i in np.unique(bins) if (bins == i).sum() >= 4])
    if len(centers) < 4:
        raise ValueError('Insufficient depth-supported marker-axis bands')
    span = float(np.ptp((centers-origin)@seed_axis))
    if span < .014:
        raise ValueError('Segment only provides a point observation in this view')
    center = np.median(centers, axis=0)
    _, _, vh = np.linalg.svd(centers-center, full_matrices=False)
    direction = vh[0]
    direction *= 1 if direction@seed_axis > 0 else -1
    residual = np.linalg.norm(np.cross(centers-center, direction), axis=1)
    return direction, span, len(centers), float(np.quantile(residual, .80))


def _angle(a, b):
    return float(np.rad2deg(np.arccos(np.clip(a@b, -1, 1))))


def _register_tip(prepared, points, origin, direction, cap_anchor):
    _, depth, intrinsic, extrinsic, masks = prepared
    t = (points-origin)@direction
    cap_position = float((cap_anchor-origin)@direction)
    distal = t[t >= cap_position-.004]
    if len(distal) < 40:
        raise ValueError('Too few segmented cap depth samples')
    # A well-populated last axial interval must be followed by measured scene
    # depth outside the candidate surface, not just the end of a 2-D mask.
    tip = float(np.quantile(distal, .997))
    if not -.003 <= tip-cap_position <= .032:
        raise ValueError('Observed distal extent disagrees with GPT cap identity')
    end = points[(t >= tip-.006) & (t <= tip)]
    if len(end) < 15:
        raise ValueError('Distal surface is too sparse to certify a cap endpoint')
    rails = end[np.argsort((end-origin)@direction)]
    rails = rails[np.linspace(0, len(rails)-1, min(len(rails), 24)).astype(int)]
    extension = rails + (tip-(rails-origin)@direction+.004)[:, None]*direction
    seen = _project(extension, intrinsic, extrinsic)
    valid = ((seen >= 0)&(seen < np.array(depth.shape))).all(axis=1)
    if not np.any(valid):
        raise ValueError('Distal extent reaches the image boundary')
    seen = seen[valid]
    z = depth[seen[:, 0], seen[:, 1]]
    expected = -((extension[valid]-extrinsic[:3, 3])@extrinsic[:3, :3])[:, 2]
    clear = (np.isfinite(z)&(z > 0)&(z-expected > .017)
             & ~masks['marker'][seen[:, 0], seen[:, 1]])
    clear_rays = len(np.unique(seen[clear], axis=0))
    if clear_rays < 4:
        raise ValueError('No calibrated foreground-to-background boundary beyond the distal cap')
    return tip, clear_rays


def _stable_pixels(rgb, depth, pix):
    valid = ((pix >= 4)&(pix < np.array(depth.shape)-4)).all(axis=1)
    span = np.arange(-2, 3)
    rows = np.clip(pix[:, 0, None, None]+span[None, :, None], 0, depth.shape[0]-1)
    cols = np.clip(pix[:, 1, None, None]+span[None, None, :], 0, depth.shape[1]-1)
    z = depth[pix[:, 0], pix[:, 1], None, None]
    neighborhoods = depth[rows, cols]
    dark = rgb[rows, cols].mean(axis=(1, 2, 3)) <= 155
    return valid & dark & (np.count_nonzero(abs(neighborhoods-z) < .008, axis=(1,2)) >= 9)


def _pixel_pair(prepared, points, pixels, origin, direction, anchors, tip):
    rgb, depth, _, _, masks = prepared
    ts = (points-origin)@direction
    supported = _stable_pixels(rgb, depth, pixels)
    # Choose a measured upper-surface point a few mm inboard of the observed
    # rounded tip, so its pixel has depth on both sides in the local patch.
    cap_t = tip-.006
    body_t = cap_t-.080
    cap = supported & (abs(ts-cap_t) <= .004)
    body = supported & (abs(ts-body_t) <= .010)
    if 'cap' in masks:
        cap &= masks['cap'][pixels[:, 0], pixels[:, 1]]
    if 'body' in masks:
        body &= masks['body'][pixels[:, 0], pixels[:, 1]]
    body_anchor, cap_anchor, collar = anchors
    if collar is not None:
        collar_t = float((collar-origin)@direction)
        body &= ts < collar_t-.012
        cap &= ts > collar_t+.016
    body_ids, cap_ids = np.flatnonzero(body), np.flatnonzero(cap)
    if not len(body_ids) or not len(cap_ids):
        raise ValueError('No adequately spaced body and distal cap surfaces are visible in the overview')
    # Favor the same visible surface rail as the semantic inputs and a chord
    # that follows the fitted 3-D axis, without optimizing any motion target.
    raw = cap_anchor-body_anchor
    raw /= np.linalg.norm(raw)
    distance = np.linalg.norm(np.cross(points-body_anchor, raw), axis=1)
    b_rank = abs(ts[body_ids]-body_t)+.28*distance[body_ids]
    c_rank = abs(ts[cap_ids]-cap_t)+.28*distance[cap_ids]
    body_ids = body_ids[np.argsort(b_rank, kind='stable')[:160]]
    cap_ids = cap_ids[np.argsort(c_rank, kind='stable')[:100]]
    chord = points[cap_ids, None]-points[None, body_ids]
    length = np.linalg.norm(chord, axis=2)
    angle = np.rad2deg(np.arccos(np.clip((chord@direction)/np.maximum(length, 1e-9), -1, 1)))
    permitted = ((length >= .055)&(length <= .105)&(angle <= 5.)
                 &(abs(chord[..., 2]) <= .62*length))
    if collar is not None:
        dc = collar-points[body_ids]
        axes = chord/np.maximum(length[..., None], 1e-9)
        along = np.sum(dc[None]*axes, axis=2)
        radial = np.linalg.norm(dc[None]-along[..., None]*axes, axis=2)
        permitted &= (along >= .26*length)&(along <= .78*length)&(radial <= .012)
    score = (abs(ts[cap_ids, None]-cap_t)+abs(ts[None, body_ids]-body_t)
             + .0009*angle + .28*(distance[cap_ids, None]+distance[None, body_ids]))
    if not np.any(permitted):
        raise ValueError('The measured overview pair cannot meet the existing Skill geometry gate')
    ci, bi = np.unravel_index(np.argmin(np.where(permitted, score, np.inf)), score.shape)
    return pixels[body_ids[bi]], pixels[cap_ids[ci]], float(length[ci, bi]), float(angle[ci, bi])


def refine_landmarks(overview, anchors, auxiliary=()):
    """Measure a canonical surface pair or abstain. Never issues robot actions."""
    metrics = {'views': {}}
    try:
        prepared = _prepare(overview)
        _, depth, intrinsic, extrinsic, masks = prepared
        if ('collar_row' in anchors) != ('collar_col' in anchors):
            raise ValueError('Collar landmarks must use both pixel coordinates')
        names = ('body', 'cap', 'collar') if 'collar_row' in anchors else ('body', 'cap')
        coords = np.array([[anchors[f'{name}_row'], anchors[f'{name}_col']] for name in names])
        if (coords.dtype.kind not in 'iu' or np.any(coords < 4)
                or np.any(coords >= np.array(depth.shape)-4) or len(np.unique(coords, axis=0)) != len(coords)):
            raise ValueError('GPT landmarks are not distinct native overview pixels')
        for name, (row, col) in zip(names, coords):
            mask = masks.get(name, masks['marker'])
            if (not np.isfinite(depth[row, col]) or depth[row, col] <= 0
                    or not mask[row-2:row+3, col-2:col+3].any()):
                raise ValueError(f'GPT {name} hint is not supported by current segmented depth')
        points = _world(depth, intrinsic, extrinsic, coords)
        body, cap = points[:2]
        collar = points[2] if len(points) == 3 else None
        seed = cap-body
        raw_span = float(np.linalg.norm(seed))
        if not .035 <= raw_span <= .120:
            raise ValueError('Unusable coarse orientation from GPT landmarks')
        seed /= raw_span
        if collar is not None:
            along = float((collar-body)@seed)
            if not 0 < along < raw_span or np.linalg.norm(collar-body-along*seed) > .012:
                raise ValueError('The GPT collar is inconsistent with the visible object axis')
        metrics['raw_span_m'] = raw_span
        metrics['raw_axis_world'] = seed.tolist()
        cloud, pixels, purity, samples = _support(prepared, body, seed)
        direction, span, bands, residual = _axis_fit(cloud, body, seed)
        if (purity < .57 or span < .063 or bands < 14 or residual > .006
                or _angle(direction, seed) > 8.):
            raise ValueError('Overview mask lacks a coherent elongated marker component')
        metrics['views'][overview.camera] = {'status': 'measured', 'span_m': span, 'bands': bands,
                                             'mask_tube_fraction': purity, 'mask_depth_samples': samples,
                                             'residual_p80_m': residual, 'axis_world': direction.tolist()}
        fused = direction*span**2
        for view in auxiliary:
            extra = {}
            if view.camera in metrics['views']:
                raise ValueError('Multiple inputs claim the same camera identity')
            metrics['views'][view.camera] = extra
            try:
                aux_cloud, _, fraction, count = _support(_prepare(view), body, seed)
                axis, extent, slices, error = _axis_fit(aux_cloud, body, seed)
                extra.update(span_m=extent, bands=slices, mask_tube_fraction=fraction,
                             mask_depth_samples=count, residual_p80_m=error)
                if fraction < .45 or slices < 4 or error > .005 or extent < .016:
                    raise ValueError('Auxiliary view has insufficient supported marker length')
            except ValueError as e:
                extra.update(status='unobservable', reason=str(e))
                continue
            difference = _angle(axis, direction)
            extra.update(angle_from_overview_deg=difference, axis_world=axis.tolist())
            if difference > 12.:
                extra['status'] = 'contradictory'
                raise ValueError('Confident auxiliary and overview fits disagree')
            extra['status'] = 'corroborating'
            fused += axis*min(extent, span)**2
        fused /= np.linalg.norm(fused)
        metrics['refined_axis_world'] = fused.tolist()
        metrics['fusion_angle_from_overview_deg'] = _angle(fused, direction)
        tip, clear = _register_tip(prepared, cloud, body, fused, cap)
        metrics.update(distal_extent_m=tip, distal_background_rays=clear,
                       raw_cap_to_observed_tip_m=tip-float((cap-body)@fused))
        b, c, span, alignment = _pixel_pair(prepared, cloud, pixels, body, fused, (body, cap, collar), tip)
        arguments = {**anchors, 'body_row': int(b[0]), 'body_col': int(b[1]),
                     'cap_row': int(c[0]), 'cap_col': int(c[1])}
        bp, cp = _world(depth, intrinsic, extrinsic, np.stack((b, c)))
        metrics.update(refined_span_m=span, output_chord_angle_deg=alignment,
                       cap_retarget_m=float(np.linalg.norm(cp-cap)),
                       body_retarget_m=float(np.linalg.norm(bp-body)),
                       output_body_world_m=bp.tolist(), output_cap_world_m=cp.tolist())
        return {'status': 'refined', 'arguments': arguments, 'metrics': metrics, 'reason': None}
    except (ValueError, TypeError, KeyError, IndexError, np.linalg.LinAlgError) as error:
        return {'status': 'abstain', 'arguments': None, 'metrics': metrics, 'reason': str(error)}
