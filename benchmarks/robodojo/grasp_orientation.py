"""Retarget the wrist around the demonstrated grasp point using planar image rotation.

The training camera owns calibration. A local appearance match supplies an
orientation hypothesis. The host still checks all requested wrist poses.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .demonstration import rotation, wxyz
from .grasp_registration import approach_weight, register


def planar_yaw(camera, intrinsic, grasp, pixel, angle):
    """Map source and matched image tangents onto the training grasp plane."""
    basis = camera[:3, :3] @ np.diag([1., -1., -1.])
    origin = camera[:3, 3]

    def intersect(uv):
        ray = basis @ np.linalg.solve(intrinsic, [*uv, 1.])
        if abs(ray[2]) < 1e-8:
            raise ValueError("Unobservable direction on the grasp plane")
        depth = (grasp[2] - origin[2]) / ray[2]
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError("Invalid intersection with the grasp plane")
        return origin + ray * depth

    projected = intrinsic @ np.linalg.solve(basis, grasp - origin)
    source = projected[:2] / projected[2]
    # OpenCV's positive template angles turn the image x axis toward negative y.
    theta = np.deg2rad(angle)
    shift = np.array([np.cos(theta), -np.sin(theta)])
    before = (intersect(source + [1., 0.]) - intersect(source))[:2]
    after = (intersect(pixel + shift) - intersect(pixel))[:2]
    cross = before[0]*after[1] - before[1]*after[0]
    return float(np.arctan2(cross, np.dot(before, after)))


def register_orientation(plan, reference, image, *, aligned_by=None, rotate_approach=False, candidate=None):
    with np.load(reference, allow_pickle=False) as data:
        arm, grasp = str(data['arm']), data['grasp']
        closure = int(data['closure'])
        wrist, = (p['arms'][arm] for p in plan['waypoints'] if p['frame'] == closure)
        local_offset = rotation(wrist['quaternion_wxyz']).inv().apply(grasp - wrist['position'])
        result = register(plan, reference, image, aligned_by=aligned_by, candidate=candidate)
        match = result['candidate']
        yaw = (match['world_yaw_rad'] if 'world_yaw_rad' in match else
               planar_yaw(data['camera'], data['intrinsic'], grasp, np.asarray(match['pixel']), match['angle']))
    end = result['restore_frame']
    for point in plan['waypoints']:
        frame = point['frame']
        if frame == 0 or frame > end or (frame == end and end != closure):
            continue
        weight = approach_weight(frame, closure, end, closure if aligned_by is None else aligned_by)
        pose = point['arms'][arm]
        old = rotation(pose['quaternion_wxyz'])
        turn = Rotation.from_rotvec([0., 0., yaw*weight])
        updated = turn * old
        # Keep the registered grasp point fixed while rotating link6.
        if rotate_approach:
            # register() already moved the entire path by this fraction of the shift.
            pivot = grasp + np.asarray(result["proposed_shift_m"]) * weight
            pose["position"] = (pivot + turn.apply(np.asarray(pose["position"]) - pivot)).tolist()
        else:
            pose['position'] = (np.asarray(pose['position']) + old.apply(local_offset)
                                - updated.apply(local_offset)).tolist()
        pose['quaternion_wxyz'] = wxyz(updated).tolist()
    if rotate_approach:
        result['approach_rotation'] = 'around_registered_grasp'
    return dict(result, planar_yaw_rad=yaw, orientation_source=('segmented_object_axis' if 'world_yaw_rad' in match else 'training_plane_and_rgb_template'))
