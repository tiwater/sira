"""Zero-actuation wrist planning with a free rotation about the closing axis.

The perception owner supplies the registered landmark. This planner only uses
robot geometry and demonstrated fingertip targets. The native host retains
collision, tracking and actuation authority.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def contact_path(points, arm, anchor, fk_world, bounds, closure_seed, sign=1):
    """Solve backward from closure while preserving fingertip center and jaw line."""
    if sign not in (-1, 1) or not len(points):
        raise ValueError("Expected a directed jaw axis and an approach")
    from .demonstration import rotation, wxyz

    q = np.asarray(closure_seed)
    result = []
    for point in reversed(points):
        pose = point["arms"][arm]
        wrist = rotation(pose["quaternion_wxyz"])
        center = pose["position"] + wrist.apply(anchor)
        axis = sign * wrist.apply([0., 1., 0.])

        def residual(joints):
            matrix = fk_world(joints)
            tip = matrix[:3,3] + matrix[:3,:3] @ anchor
            return np.r_[tip-center, .10*(matrix[:3,1]-axis), .0008*(joints-q)]

        q = least_squares(residual, np.clip(q,*bounds), bounds=bounds, max_nfev=80).x
        matrix = fk_world(q)
        error = np.linalg.norm(matrix[:3,3] + matrix[:3,:3] @ anchor - center)
        angle = np.rad2deg(np.arccos(np.clip(matrix[:3,1] @ axis,-1.,1.)))
        if error > .0005 or angle > 3.:
            raise ValueError(f"Unresolved finger geometry at source frame {point['frame']}")
        result.append(dict(frame=point["frame"], position=matrix[:3,3].tolist(),
                           quaternion_wxyz=wxyz(Rotation.from_matrix(matrix[:3,:3])).tolist(),
                           center_error_m=float(error),axis_error_deg=float(angle)))
    return list(reversed(result))
