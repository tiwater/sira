"""Pure-functional, embodiment-agnostic robotics standard library (`robo`) for the SIRA AST sandbox.

100% Python stdlib, strictly side-effect-free:
  - ZERO MCP calls, ZERO actuation, ZERO I/O, ZERO mutable state
  - ZERO task, object, size-class, benchmark, or specific robot-arm magic constants
  - Enforced by `tools/check_arch.py` (`[robo-std-purity]` and `AGNOSTIC_CORE_FILES`).

Exposed inside `execute_sandboxed_python` as an immutable read-only `robo` namespace
with four submodules: `robo.se3`, `robo.waypoints`, `robo.kinematics`, `robo.guards`.
"""
from __future__ import annotations

import inspect
import math
from typing import Any, Mapping, Sequence


def _is_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def wrap_angle_rad(angle_rad: float) -> float:
    val = float(angle_rad)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite angle_rad: {angle_rad!r}")
    return (val + math.pi) % (2.0 * math.pi) - math.pi


def coerce_vec3(values: Sequence[float], label: str = "vec3") -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3 or not all(_is_finite(v) for v in values):
        raise ValueError(f"{label} must be 3 finite numbers")
    return (float(values[0]), float(values[1]), float(values[2]))


def coerce_unit3(values: Sequence[float], label: str = "unit3") -> tuple[float, float, float]:
    x, y, z = coerce_vec3(values, label)
    n = math.sqrt(x * x + y * y + z * z)
    if n <= 1e-12:
        raise ValueError(f"{label} must have non-zero norm")
    return (x / n, y / n, z / n)


def coerce_quat_xyzw(values: Sequence[float], label: str = "quat_xyzw") -> tuple[float, float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 4 or not all(_is_finite(v) for v in values):
        raise ValueError(f"{label} must be 4 finite numbers")
    qx, qy, qz, qw = (float(values[0]), float(values[1]), float(values[2]), float(values[3]))
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-12:
        raise ValueError(f"{label} must be non-zero")
    return (qx / n, qy / n, qz / n, qw / n)


def _vec3_add(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    ax, ay, az = coerce_vec3(a, "a")
    bx, by, bz = coerce_vec3(b, "b")
    return (ax + bx, ay + by, az + bz)


def _vec3_sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    ax, ay, az = coerce_vec3(a, "a")
    bx, by, bz = coerce_vec3(b, "b")
    return (ax - bx, ay - by, az - bz)


def _vec3_norm(v: Sequence[float]) -> float:
    vx, vy, vz = coerce_vec3(v, "v")
    return math.sqrt(vx * vx + vy * vy + vz * vz)


def _vec3_dot(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, az = coerce_vec3(a, "a")
    bx, by, bz = coerce_vec3(b, "b")
    return ax * bx + ay * by + az * bz


def _vec3_cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    ax, ay, az = coerce_vec3(a, "a")
    bx, by, bz = coerce_vec3(b, "b")
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)


def mat3_vec(m: Sequence[Sequence[float]], v: Sequence[float]) -> tuple[float, float, float]:
    vx, vy, vz = coerce_vec3(v, "v")
    return (
        float(m[0][0]) * vx + float(m[0][1]) * vy + float(m[0][2]) * vz,
        float(m[1][0]) * vx + float(m[1][1]) * vy + float(m[1][2]) * vz,
        float(m[2][0]) * vx + float(m[2][1]) * vy + float(m[2][2]) * vz,
    )


def quat_xyzw_to_mat3(quat_xyzw: Sequence[float]) -> tuple[tuple[float, float, float], ...]:
    x, y, z, w = coerce_quat_xyzw(quat_xyzw, "quaternion_xyzw")
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def mat3_to_quat_xyzw(m: Sequence[Sequence[float]]) -> list[float]:
    m00, m01, m02 = float(m[0][0]), float(m[0][1]), float(m[0][2])
    m10, m11, m12 = float(m[1][0]), float(m[1][1]), float(m[1][2])
    m20, m21, m22 = float(m[2][0]), float(m[2][1]), float(m[2][2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
        qw, qx, qy, qz = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
        qw, qx, qy, qz = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
        qw, qx, qy, qz = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    if qw < 0.0:
        qx, qy, qz, qw = -qx, -qy, -qz, -qw
    return [qx, qy, qz, qw]


def mat3_to_quat_wxyz(m: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    qx, qy, qz, qw = mat3_to_quat_xyzw(m)
    return (qw, qx, qy, qz)


def rodrigues_rotation_matrix(axis_xyz: Sequence[float], angle_rad: float) -> tuple[tuple[float, float, float], ...]:
    ax, ay, az = float(axis_xyz[0]), float(axis_xyz[1]), float(axis_xyz[2])
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm <= 1e-12 or abs(float(angle_rad)) <= 1e-15:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    kx, ky, kz = ax / norm, ay / norm, az / norm
    c = math.cos(float(angle_rad))
    s = math.sin(float(angle_rad))
    v = 1.0 - c
    return (
        (c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s),
        (ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s),
        (kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v),
    )


class _ReadOnlyNamespace:
    """Immutable attribute container safe for injection into the SIRA AST sandbox."""

    __slots__ = ("_members",)

    def __init__(self, members: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_members", dict(members))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        members = object.__getattribute__(self, "_members")
        if name in members:
            return members[name]
        raise AttributeError(f"robo namespace has no attribute `{name}`")

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("`robo` sandbox standard library is read-only")

    def __delattr__(self, name: str) -> None:
        raise TypeError("`robo` sandbox standard library is read-only")

    def __dir__(self) -> list[str]:
        return sorted(object.__getattribute__(self, "_members").keys())


# ======================================================================
# 1. robo.se3 — Pure 3D Vector, Angle, Quaternion & Rigid Transform Math
# ======================================================================
def wrap_angle(rad: float) -> float:
    """Wrap angle in radians into (-pi, pi]."""
    return float(wrap_angle_rad(float(rad)))


def vec3_add(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return list(_vec3_add(coerce_vec3(a), coerce_vec3(b)))


def vec3_sub(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return list(_vec3_sub(coerce_vec3(a), coerce_vec3(b)))


def vec3_scale(a: Sequence[float], s: float) -> list[float]:
    x, y, z = coerce_vec3(a)
    sc = float(s)
    return [x * sc, y * sc, z * sc]


def vec3_norm(a: Sequence[float]) -> float:
    return float(_vec3_norm(coerce_vec3(a)))


def vec3_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return float(_vec3_norm(_vec3_sub(coerce_vec3(a), coerce_vec3(b))))


def vec3_dist_xy(a: Sequence[float], b: Sequence[float]) -> float:
    va = coerce_vec3(a)
    vb = coerce_vec3(b)
    return float(math.hypot(va[0] - vb[0], va[1] - vb[1]))


def vec3_lerp(a: Sequence[float], b: Sequence[float], alpha: float) -> list[float]:
    va = coerce_vec3(a)
    vb = coerce_vec3(b)
    t = float(alpha)
    return [va[0] + (vb[0] - va[0]) * t, va[1] + (vb[1] - va[1]) * t, va[2] + (vb[2] - va[2]) * t]


def vec3_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(_vec3_dot(coerce_vec3(a), coerce_vec3(b)))


def vec3_cross(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return list(_vec3_cross(coerce_vec3(a), coerce_vec3(b)))


def quat_to_mat3(q_xyzw: Sequence[float]) -> list[list[float]]:
    r = quat_xyzw_to_mat3(coerce_quat_xyzw(q_xyzw))
    return [list(row) for row in r]


def mat3_to_quat(rot_3x3: Sequence[Sequence[float]]) -> list[float]:
    r = (
        (float(rot_3x3[0][0]), float(rot_3x3[0][1]), float(rot_3x3[0][2])),
        (float(rot_3x3[1][0]), float(rot_3x3[1][1]), float(rot_3x3[1][2])),
        (float(rot_3x3[2][0]), float(rot_3x3[2][1]), float(rot_3x3[2][2])),
    )
    return list(mat3_to_quat_xyzw(r))


def yaw_from_axis(axis_xyz: Sequence[float]) -> float:
    """Compute planar yaw angle in radians from a 2D/3D direction vector."""
    ax = float(axis_xyz[0])
    ay = float(axis_xyz[1])
    if math.hypot(ax, ay) < 1e-9:
        return 0.0
    return float(wrap_angle_rad(math.atan2(ay, ax)))


def minor_axis_grasp_yaw(
    principal_axis_xyz: Sequence[float],
    *,
    jaw_offset_rad: float = math.pi / 2.0,
) -> float:
    """Fold principal-axis grasp yaw into [-pi/2, pi/2] to minimize wrist twist across narrow axis."""
    raw = wrap_angle_rad(yaw_from_axis(principal_axis_xyz) + float(jaw_offset_rad))
    while raw > math.pi / 2.0:
        raw -= math.pi
    while raw < -math.pi / 2.0:
        raw += math.pi
    return round(float(raw), 5)


def jaw_angle_diff(
    yaw_a: float,
    yaw_b: float,
    *,
    symmetry_period_rad: float | None = math.pi,
) -> float:
    """Signed shortest angular difference (rad) respecting effector yaw symmetry (pi for parallel jaws, None/2*pi for asymmetric)."""
    diff = float(wrap_angle_rad(float(yaw_a) - float(yaw_b)))
    if symmetry_period_rad is None:
        return diff
    period = float(symmetry_period_rad)
    if not math.isfinite(period) or period <= 0.0 or period >= 2.0 * math.pi - 1e-6:
        return diff
    half = 0.5 * period
    folded = (diff + half) % period - half
    return float(half if abs(folded + half) <= 1e-12 and diff > 0.0 else folded)


def transform_point(rot_3x3: Sequence[Sequence[float]], trans_xyz: Sequence[float], pt_xyz: Sequence[float]) -> list[float]:
    """Apply rigid transform `R @ pt + t`."""
    r = tuple((float(rot_3x3[i][0]), float(rot_3x3[i][1]), float(rot_3x3[i][2])) for i in range(3))
    return list(_vec3_add(mat3_vec(r, coerce_vec3(pt_xyz)), coerce_vec3(trans_xyz)))


def rotate_axis_angle(axis_xyz: Sequence[float], angle_rad: float) -> list[list[float]]:
    """Return 3x3 right-handed rotation matrix rotating around `axis_xyz` by `angle_rad` (Rodrigues)."""
    return [[round(float(v), 7) for v in row] for row in rodrigues_rotation_matrix(coerce_unit3(axis_xyz), float(angle_rad))]


def pose_4x4_from_axes(
    xyz: Sequence[float],
    approach_axis_xyz: Sequence[float],
    jaw_open_axis_xyz: Sequence[float] | None = None,
    *,
    roll_rad: float = 0.0,
) -> list[list[float]]:
    """Construct canonical 4x4 SE(3) pose with tool +Z along `approach_axis_xyz` and +X along orthogonalized `jaw_open_axis_xyz`."""
    x, y, z = coerce_vec3(xyz)
    zx, zy, zz = coerce_unit3(approach_axis_xyz)
    rx, ry, rz = coerce_vec3(jaw_open_axis_xyz) if jaw_open_axis_xyz is not None else ((1.0, 0.0, 0.0) if abs(zx) < 0.9 else (0.0, 1.0, 0.0))
    dot = rx * zx + ry * zy + rz * zz
    xx, xy, xz = rx - dot * zx, ry - dot * zy, rz - dot * zz
    xn = math.sqrt(xx * xx + xy * xy + xz * xz)
    if xn <= 1e-9:
        rx, ry, rz = (0.0, 1.0, 0.0) if abs(zy) < 0.9 else (1.0, 0.0, 0.0)
        dot = rx * zx + ry * zy + rz * zz
        xx, xy, xz = rx - dot * zx, ry - dot * zy, rz - dot * zz
        xn = math.sqrt(xx * xx + xy * xy + xz * xz) or 1.0
    xx, xy, xz = xx / xn, xy / xn, xz / xn
    yx, yy, yz = zy * xz - zz * xy, zz * xx - zx * xz, zx * xy - zy * xx
    if abs(float(roll_rad)) > 1e-9:
        c, s = math.cos(float(roll_rad)), math.sin(float(roll_rad))
        xx, xy, xz, yx, yy, yz = c * xx + s * yx, c * xy + s * yy, c * xz + s * yz, -s * xx + c * yx, -s * xy + c * yy, -s * xz + c * yz
    return [
        [round(xx, 7), round(yx, 7), round(zx, 7), round(x, 6)],
        [round(xy, 7), round(yy, 7), round(zy, 7), round(y, 6)],
        [round(xz, 7), round(yz, 7), round(zz, 7), round(z, 6)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def compose_pose_4x4(pose_a: Sequence[Sequence[float]], pose_b: Sequence[Sequence[float]]) -> list[list[float]]:
    """Multiply two 4x4 homogeneous SE(3) transforms `pose_a @ pose_b`."""
    return [[round(sum(float(pose_a[i][k]) * float(pose_b[k][j]) for k in range(4)), 7) for j in range(4)] for i in range(4)]


# ======================================================================
# 2. robo.waypoints — Pure Geometric Waypoint & Arc Generators
# ======================================================================
def _fmt_wp(xyz: Sequence[float], yaw_rad: float | None = None) -> list[float]:
    out = [round(float(xyz[0]), 5), round(float(xyz[1]), 5), round(float(xyz[2]), 5)]
    if yaw_rad is not None:
        out.append(round(float(yaw_rad), 5))
    return out


def in_workspace(
    xyz: Sequence[float],
    bounds_m: Mapping[str, Sequence[float]] | None,
    *,
    margin_m: float = 0.0,
) -> bool:
    """Return True if `[x, y, z]` lies within declared `bounds_m` (with optional interior margin)."""
    x, y, z = coerce_vec3(xyz)
    if not isinstance(bounds_m, Mapping):
        return True
    m = max(0.0, float(margin_m))
    for val, axis in ((x, "x"), (y, "y"), (z, "z")):
        span = bounds_m.get(axis)
        if isinstance(span, Sequence) and len(span) >= 2:
            if val < float(span[0]) + m or val > float(span[1]) - m:
                return False
    return True


def clamp_workspace(
    xyz: Sequence[float],
    bounds_m: Mapping[str, Sequence[float]] | None,
    *,
    margin_m: float = 0.002,
) -> list[float]:
    """Clamp `[x, y, z]` inside declared workspace bounds without rounding already-valid floats."""
    x, y, z = coerce_vec3(xyz)
    if not isinstance(bounds_m, Mapping):
        return [x, y, z]
    m = max(0.0, float(margin_m))
    vals = [x, y, z]
    for idx, axis in enumerate(("x", "y", "z")):
        span = bounds_m.get(axis)
        if isinstance(span, Sequence) and len(span) >= 2:
            lo = float(span[0]) + m
            hi = float(span[1]) - m
            if lo <= hi:
                vals[idx] = max(lo, min(hi, vals[idx]))
            else:
                vals[idx] = max(float(span[0]), min(float(span[1]), vals[idx]))
    return vals


def linear_interp(
    start_xyz: Sequence[float],
    goal_xyz: Sequence[float],
    *,
    max_step_m: float = 0.04,
    yaw_start: float | None = None,
    yaw_goal: float | None = None,
    bounds_m: Mapping[str, Sequence[float]] | None = None,
) -> list[list[float]]:
    """Generate evenly spaced linear 3D waypoints from `start_xyz` to `goal_xyz` (excluding start)."""
    p0 = coerce_vec3(start_xyz)
    p1 = coerce_vec3(goal_xyz)
    dist = _vec3_norm(_vec3_sub(p1, p0))
    step = max(0.005, float(max_step_m))
    n = max(1, int(math.ceil(dist / step)))
    wps: list[list[float]] = []
    for i in range(1, n + 1):
        alpha = i / float(n)
        pt = clamp_workspace(vec3_lerp(p0, p1, alpha), bounds_m)
        if yaw_start is not None and yaw_goal is not None:
            dy = wrap_angle_rad(float(yaw_goal) - float(yaw_start))
            yw = wrap_angle_rad(float(yaw_start) + dy * alpha)
            wps.append(_fmt_wp(pt, yw))
        elif yaw_goal is not None:
            wps.append(_fmt_wp(pt, float(yaw_goal)))
        else:
            wps.append(_fmt_wp(pt))
    return wps


def approach_descend(target_xyz: Sequence[float], *, hover_dz_m: float = 0.09, yaw_rad: float | None = None, bounds_m: Mapping[str, Sequence[float]] | None = None) -> list[list[float]]:
    """Return a 2-point `[hover, target]` top-down approach trajectory."""
    tx, ty, tz = coerce_vec3(target_xyz)
    return [_fmt_wp(clamp_workspace([tx, ty, tz + max(0.01, float(hover_dz_m))], bounds_m), yaw_rad), _fmt_wp(clamp_workspace([tx, ty, tz], bounds_m), yaw_rad)]


def lift_retract(from_xyz: Sequence[float], *, lift_dz_m: float = 0.10, yaw_rad: float | None = None, bounds_m: Mapping[str, Sequence[float]] | None = None) -> list[list[float]]:
    """Return a single vertical clearance lift waypoint above `from_xyz`."""
    fx, fy, fz = coerce_vec3(from_xyz)
    return [_fmt_wp(clamp_workspace([fx, fy, fz + max(0.01, float(lift_dz_m))], bounds_m), yaw_rad)]


def over_rim_arc(start_xyz: Sequence[float], goal_xyz: Sequence[float], *, rim_z_m: float, clearance_dz_m: float = 0.06, yaw_rad: float | None = None, bounds_m: Mapping[str, Sequence[float]] | None = None) -> list[list[float]]:
    """Generate a collision-free 3-waypoint over-rim transit path `[start_high, goal_high, goal]`."""
    sx, sy, sz = coerce_vec3(start_xyz)
    gx, gy, gz = coerce_vec3(goal_xyz)
    safe_z = max(sz, gz, float(rim_z_m)) + max(0.01, float(clearance_dz_m))
    return [_fmt_wp(clamp_workspace([sx, sy, safe_z], bounds_m), yaw_rad), _fmt_wp(clamp_workspace([gx, gy, safe_z], bounds_m), yaw_rad), _fmt_wp(clamp_workspace([gx, gy, gz], bounds_m), yaw_rad)]


def revolute_arc(hinge_xyz: Sequence[float], axis_xyz: Sequence[float], start_xyz: Sequence[float], delta_angle_rad: float, *, steps: int = 6, bounds_m: Mapping[str, Sequence[float]] | None = None) -> list[list[float]]:
    """Generate a circular 3D arc rotating `start_xyz` around `(hinge_xyz, axis_xyz)` by `delta_angle_rad`."""
    h, ax, rel = coerce_vec3(hinge_xyz), coerce_unit3(axis_xyz), _vec3_sub(coerce_vec3(start_xyz), coerce_vec3(hinge_xyz))
    n = max(1, min(32, int(steps)))
    wps: list[list[float]] = []
    for i in range(1, n + 1):
        rot = rodrigues_rotation_matrix(ax, float(delta_angle_rad) * (i / float(n)))
        rot_t = tuple((float(rot[r][0]), float(rot[r][1]), float(rot[r][2])) for r in range(3))
        wps.append(_fmt_wp(clamp_workspace(_vec3_add(h, mat3_vec(rot_t, rel)), bounds_m)))
    return wps


def approach_along_axis(
    target_xyz: Sequence[float],
    approach_axis_xyz: Sequence[float],
    *,
    standoff_m: float = 0.09,
    jaw_open_axis_xyz: Sequence[float] | None = None,
    roll_rad: float = 0.0,
    bounds_m: Mapping[str, Sequence[float]] | None = None,
) -> list[list[list[float]]]:
    """Generate a 2-pose 6-DoF `[pre_pose_4x4, target_pose_4x4]` approach along arbitrary 3D unit `approach_axis_xyz`."""
    goal = clamp_workspace(coerce_vec3(target_xyz), bounds_m)
    ax = coerce_unit3(approach_axis_xyz)
    pre = clamp_workspace([goal[i] - ax[i] * max(0.005, float(standoff_m)) for i in range(3)], bounds_m)
    return [
        pose_4x4_from_axes(pre, ax, jaw_open_axis_xyz, roll_rad=roll_rad),
        pose_4x4_from_axes(goal, ax, jaw_open_axis_xyz, roll_rad=roll_rad),
    ]


def tilt_pose_arc(
    pivot_xyz: Sequence[float],
    start_pose_4x4: Sequence[Sequence[float]],
    tilt_axis_xyz: Sequence[float],
    delta_angle_rad: float,
    *,
    steps: int = 4,
) -> list[list[list[float]]]:
    """Generate `steps` 6-DoF 4x4 SE(3) poses rigidly rotating `start_pose_4x4` about `(pivot_xyz, tilt_axis_xyz)`."""
    px, py, pz = coerce_vec3(pivot_xyz)
    ax = coerce_unit3(tilt_axis_xyz)
    t_to = [[1.0, 0.0, 0.0, -px], [0.0, 1.0, 0.0, -py], [0.0, 0.0, 1.0, -pz], [0.0, 0.0, 0.0, 1.0]]
    t_back = [[1.0, 0.0, 0.0, px], [0.0, 1.0, 0.0, py], [0.0, 0.0, 1.0, pz], [0.0, 0.0, 0.0, 1.0]]
    n = max(1, min(32, int(steps)))
    out: list[list[list[float]]] = []
    for i in range(1, n + 1):
        r = rotate_axis_angle(ax, float(delta_angle_rad) * (i / float(n)))
        r4 = [[r[0][0], r[0][1], r[0][2], 0.0], [r[1][0], r[1][1], r[1][2], 0.0], [r[2][0], r[2][1], r[2][2], 0.0], [0.0, 0.0, 0.0, 1.0]]
        out.append(compose_pose_4x4(t_back, compose_pose_4x4(r4, compose_pose_4x4(t_to, start_pose_4x4))))
    return out


# ======================================================================
# 3. robo.kinematics — Embodiment-Agnostic Arm Selection & Base Standoff
# ======================================================================
def select_arm(target_xyz: Sequence[float], eef_poses_by_arm: Mapping[str, Mapping[str, Any]]) -> str:
    """Select the arm whose current EEF pose is closest to `target_xyz`."""
    if not eef_poses_by_arm:
        raise ValueError("eef_poses_by_arm is empty")
    t, best_arm, best_d = coerce_vec3(target_xyz), "", float("inf")
    for arm_name in sorted(eef_poses_by_arm.keys()):
        pose = eef_poses_by_arm[arm_name] or {}
        xyz = pose.get("xyz_m") or pose.get("xyz") or pose.get("position")
        if not isinstance(xyz, Sequence) or len(xyz) < 3:
            best_arm = best_arm or str(arm_name)
            continue
        d = _vec3_norm(_vec3_sub(coerce_vec3(xyz), t))
        if d < best_d:
            best_d, best_arm = d, str(arm_name)
    return best_arm or str(next(iter(eef_poses_by_arm.keys())))


def base_standoff(target_xyz: Sequence[float], current_base_xyyaw: Sequence[float], *, preferred_reach_range_m: Sequence[float] = (0.35, 0.65)) -> dict[str, Any]:
    """Compute local mobile-base `(dx_m, dy_m, dyaw_rad)` to place `target_xyz` in preferred reach."""
    tx, ty, _ = coerce_vec3(target_xyz)
    bx, by, byaw = float(current_base_xyyaw[0]), float(current_base_xyyaw[1]), float(current_base_xyyaw[2])
    r_min, r_max = float(preferred_reach_range_m[0]), float(preferred_reach_range_m[1])
    r_mid, wx, wy = 0.5 * (r_min + r_max), tx - bx, ty - by
    dist = math.hypot(wx, wy)
    dyaw = wrap_angle_rad((math.atan2(wy, wx) if dist > 1e-6 else byaw) - byaw)
    move_fwd = (dist - r_mid) if (dist > r_max or (1e-6 < dist < r_min)) else 0.0
    c, s = math.cos(byaw), math.sin(byaw)
    step_wx, step_wy = ((wx / dist) * move_fwd, (wy / dist) * move_fwd) if dist > 1e-6 else (0.0, 0.0)
    return {"in_reach": bool(r_min <= dist <= r_max), "distance_xy_m": round(dist, 4), "dx_m": round(c * step_wx + s * step_wy, 4), "dy_m": round(-s * step_wx + c * step_wy, 4), "dyaw_rad": round(dyaw, 4)}


# ======================================================================
# 4. robo.guards — Pure Proprioception & EvidenceScene Entity Helpers
# ======================================================================
def is_grasp_retained(width_m: float, max_jaw_width_m: float, min_closed_frac: float = 0.04, max_open_frac: float = 0.92) -> bool:
    """Test whether the aperture falls within the specified interval. Attachment requires independent evidence."""
    return bool(float(min_closed_frac) <= (float(width_m) / max(1e-6, float(max_jaw_width_m))) <= float(max_open_frac))


def has_step_budget(remaining_steps: int, estimated_needed_steps: int, reserve_steps: int = 8) -> bool:
    """Return True when remaining episode steps cover estimated work plus safe home reserve."""
    return int(remaining_steps) >= int(estimated_needed_steps) + max(0, int(reserve_steps))


def entity_center(ent: Mapping[str, Any] | None) -> list[float] | None:
    """Safely extract 3D OBB centroid `[x, y, z]` from an EvidenceScene entity state dict."""
    if not isinstance(ent, Mapping):
        return None
    obb = ent.get("obb")
    if isinstance(obb, Mapping):
        c = obb.get("center_xyz_m")
        if isinstance(c, Sequence) and len(c) >= 3:
            return [float(c[0]), float(c[1]), float(c[2])]
    return None


def entity_top_z(ent: Mapping[str, Any] | None) -> float | None:
    """Safely extract top Z elevation in meters from an EvidenceScene entity state dict."""
    if not isinstance(ent, Mapping):
        return None
    h = ent.get("height")
    if isinstance(h, Mapping) and h.get("z_max_m") is not None:
        return float(h["z_max_m"])
    obb = ent.get("obb")
    if isinstance(obb, Mapping):
        c = obb.get("center_xyz_m")
        ext = obb.get("extents_xyz_m")
        if isinstance(c, Sequence) and len(c) >= 3 and isinstance(ext, Sequence) and len(ext) >= 3:
            return float(c[2]) + 0.5 * float(ext[2])
    return None


def entity_footprint_xy(ent: Mapping[str, Any] | None) -> list[float] | None:
    """Safely extract planar `[extent_x_m, extent_y_m]` from an EvidenceScene entity state dict."""
    if not isinstance(ent, Mapping):
        return None
    obb = ent.get("obb")
    if isinstance(obb, Mapping):
        ext = obb.get("extents_xyz_m")
        if isinstance(ext, Sequence) and len(ext) >= 2:
            return [max(0.01, float(ext[0])), max(0.01, float(ext[1]))]
    return None


def entity_yaw(ent: Mapping[str, Any] | None) -> float:
    """Safely extract principal planar axis yaw in radians from an EvidenceScene entity state dict."""
    if not isinstance(ent, Mapping):
        return 0.0
    obb = ent.get("obb")
    if isinstance(obb, Mapping):
        ax = obb.get("principal_axis_xyz")
        if isinstance(ax, Sequence) and len(ax) >= 2:
            return yaw_from_axis(ax)
    return 0.0


def extract_best_grasp(affordance_resp: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Extract the highest-ranked grasp proposal dict from an `es_query_affordances` response."""
    if not isinstance(affordance_resp, Mapping):
        return None
    best = affordance_resp.get("best_proposal")
    if isinstance(best, Mapping) and best:
        return dict(best)
    props = affordance_resp.get("proposals")
    if isinstance(props, Sequence) and props and isinstance(props[0], Mapping):
        return dict(props[0])
    return None


def extract_best_slot(slots_resp: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Extract the highest-ranked Minkowski drop slot dict from an `es_propose_drop_slots` response."""
    if not isinstance(slots_resp, Mapping):
        return None
    best = slots_resp.get("best_slot")
    if isinstance(best, Mapping) and best:
        return dict(best)
    slots = slots_resp.get("slots")
    if isinstance(slots, Sequence) and slots and isinstance(slots[0], Mapping):
        return dict(slots[0])
    return None


ROBO_SANDBOX_NAMESPACE = _ReadOnlyNamespace(
    {
        "se3": _ReadOnlyNamespace(
            {
                "wrap_angle": wrap_angle,
                "vec3_add": vec3_add,
                "vec3_sub": vec3_sub,
                "vec3_scale": vec3_scale,
                "vec3_norm": vec3_norm,
                "vec3_dist": vec3_dist,
                "vec3_dist_xy": vec3_dist_xy,
                "vec3_lerp": vec3_lerp,
                "vec3_dot": vec3_dot,
                "vec3_cross": vec3_cross,
                "quat_to_mat3": quat_to_mat3,
                "mat3_to_quat": mat3_to_quat,
                "yaw_from_axis": yaw_from_axis,
                "minor_axis_grasp_yaw": minor_axis_grasp_yaw,
                "jaw_angle_diff": jaw_angle_diff,
                "transform_point": transform_point,
                "rotate_axis_angle": rotate_axis_angle,
                "pose_4x4_from_axes": pose_4x4_from_axes,
                "compose_pose_4x4": compose_pose_4x4,
            }
        ),
        "waypoints": _ReadOnlyNamespace(
            {
                "in_workspace": in_workspace,
                "clamp_workspace": clamp_workspace,
                "linear_interp": linear_interp,
                "approach_descend": approach_descend,
                "lift_retract": lift_retract,
                "over_rim_arc": over_rim_arc,
                "revolute_arc": revolute_arc,
                "approach_along_axis": approach_along_axis,
                "tilt_pose_arc": tilt_pose_arc,
            }
        ),
        "kinematics": _ReadOnlyNamespace(
            {
                "select_arm": select_arm,
                "base_standoff": base_standoff,
            }
        ),
        "guards": _ReadOnlyNamespace(
            {
                "is_grasp_retained": is_grasp_retained,
                "has_step_budget": has_step_budget,
                "entity_center": entity_center,
                "entity_top_z": entity_top_z,
                "entity_footprint_xy": entity_footprint_xy,
                "entity_yaw": entity_yaw,
                "extract_best_grasp": extract_best_grasp,
                "extract_best_slot": extract_best_slot,
            }
        ),
    }
)


def _build_robo_std_api_summary(ns: _ReadOnlyNamespace) -> str:
    lines = [
        "PRE-INJECTED PURE-MATH ROBOTICS STDLIB (`math` + read-only `robo`, zero actuation; DO NOT reimplement `sin`/`cos`/vector math):",
        "- `math` (and direct builtins `pi`, `sin`, `cos`, `tan`, `atan2`, `sqrt`, `hypot`, `fabs`)",
    ]
    for sub_name in ("se3", "waypoints", "kinematics", "guards"):
        sub_ns = getattr(ns, sub_name)
        sigs: list[str] = []
        for fn_name in dir(sub_ns):
            raw_sig = inspect.signature(getattr(sub_ns, fn_name))
            clean_params = [p.replace(annotation=inspect.Parameter.empty) for p in raw_sig.parameters.values()]
            clean_sig = raw_sig.replace(parameters=clean_params, return_annotation=inspect.Signature.empty)
            sigs.append(f"`{fn_name}{clean_sig}`")
        lines.append(f"- `robo.{sub_name}`: " + ", ".join(sigs))
        # Advertise every helper's one-line contract (frame conventions, return shapes); signature-only
        # advertising is what makes a model guess conventions and burn repair iterations.
        for fn_name in dir(sub_ns):
            description = (inspect.getdoc(getattr(sub_ns, fn_name)) or "").splitlines()
            if description:
                lines.append(f"  {fn_name} — {description[0]}")
    return "\n".join(lines) + "\n"


ROBO_STD_API_SUMMARY = _build_robo_std_api_summary(ROBO_SANDBOX_NAMESPACE)
