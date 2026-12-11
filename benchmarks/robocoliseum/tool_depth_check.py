"""Pure-stdlib calibrated RGB-D view validation, Brown-Conrady projection, and depth-patch sampling.

Producer & State Ownership (`AGENTS.md`):
  - Robot Host / Simulator owns calibrated RGB/depth frames, camera intrinsics/extrinsics,
    distortion coefficients, snapshot synchronization IDs, and URDF tool-frame transforms.
  - EvidenceScene (`SiraEvidenceSceneBridge.verify_tool_tip_clearance` / `verify_lift_evacuation`)
    owns 3D pre-closure tip clearance and post-lift evacuation verification.
  - This slim Genie Sim shim owns ONLY calibrated RGB-D frame validation (`validate_calibrated_rgbd_view`),
    Brown-Conrady distortion/projection (`project_point_to_view`), and pixel depth sampling
    (`sample_depth_patch_in_view`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
import struct
from typing import Any, Mapping, Sequence


TOOL_DEPTH_CONTRACT_VERSION = "sira.tool_depth_check.v2"


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _vec3(values: Sequence[float], label: str) -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3 or not all(_is_finite_number(v) for v in values):
        raise ValueError(f"{label} must be 3 finite numbers")
    return (float(values[0]), float(values[1]), float(values[2]))


def _mat4(raw: Any) -> tuple[tuple[float, float, float, float], ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("optical_to_frame must be a 4x4 matrix")
    rows: list[tuple[float, float, float, float]] = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) != 4 or not all(_is_finite_number(v) for v in row):
            raise ValueError("optical_to_frame rows must each have 4 finite numbers")
        rows.append((float(row[0]), float(row[1]), float(row[2]), float(row[3])))
    if (
        abs(rows[3][0]) > 1e-4
        or abs(rows[3][1]) > 1e-4
        or abs(rows[3][2]) > 1e-4
        or abs(rows[3][3] - 1.0) > 1e-4
    ):
        raise ValueError("optical_to_frame bottom row must be [0, 0, 0, 1]")
    # Validate right-handed orthonormal rotation block R^T R = I and det(R) = +1.
    for i in range(3):
        for j in range(3):
            dot_ij = rows[0][i] * rows[0][j] + rows[1][i] * rows[1][j] + rows[2][i] * rows[2][j]
            expected = 1.0 if i == j else 0.0
            if abs(dot_ij - expected) > 1e-3:
                raise ValueError("optical_to_frame rotation block is not orthonormal")
    det = (
        rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
        - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
        + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0])
    )
    if det < 0.99:
        raise ValueError(f"optical_to_frame rotation must be right-handed (det={det:.5f})")
    return tuple(rows)


def _norm_distortion(raw: Any) -> tuple[float, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)) or len(raw) > 8 or not all(_is_finite_number(v) for v in raw):
        raise ValueError("distortion must be a sequence of up to 8 finite numbers")
    return tuple(float(v) for v in raw)


def distort_normalized(x: float, y: float, distortion: Sequence[float]) -> tuple[float, float]:
    """Apply OpenCV Brown-Conrady distortion to rectified normalized camera coordinates."""
    if not distortion:
        return (x, y)
    coeffs = list(distortion) + [0.0] * max(0, 8 - len(distortion))
    k1, k2, p1, p2, k3, k4, k5, k6 = coeffs[:8]
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    denom = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    if abs(denom) <= 1e-12:
        raise ValueError("degenerate rational distortion denominator")
    radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / denom
    x2 = x * x
    y2 = y * y
    xy2 = 2.0 * x * y
    xd = x * radial + p1 * xy2 + p2 * (r2 + 2.0 * x2)
    yd = y * radial + p1 * (r2 + 2.0 * y2) + p2 * xy2
    return (xd, yd)


def undistort_normalized(
    xd: float,
    yd: float,
    distortion: Sequence[float],
    *,
    iterations: int = 12,
) -> tuple[float, float]:
    """Invert OpenCV Brown-Conrady distortion by fixed-point iteration."""
    if not distortion or all(abs(c) == 0.0 for c in distortion):
        return (xd, yd)
    coeffs = list(distortion) + [0.0] * max(0, 8 - len(distortion))
    k1, k2, p1, p2, k3, k4, k5, k6 = coeffs[:8]
    x, y = float(xd), float(yd)
    for _ in range(max(1, int(iterations))):
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        denom = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
        radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / denom if abs(denom) > 1e-12 else 1.0
        if abs(radial) <= 1e-9:
            break
        dx_t = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy_t = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x_next = (xd - dx_t) / radial
        y_next = (yd - dy_t) / radial
        if abs(x_next - x) <= 1e-12 and abs(y_next - y) <= 1e-12:
            x, y = x_next, y_next
            break
        x, y = x_next, y_next
    return (x, y)


@dataclass(frozen=True)
class CalibratedDepthView:
    """Validated calibrated pinhole depth frame in a named robot/scene reference frame."""

    camera_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...]
    optical_to_frame: tuple[tuple[float, float, float, float], ...]
    depth_u16: bytes
    depth_scale_m: float
    snapshot_id: str
    frame: str = "base_link"
    camera_role: str = "generic"
    already_rectified: bool = False
    depth_kind: str = "distance_to_image_plane"
    min_valid_depth_m: float = 0.02
    max_valid_depth_m: float = 5.0

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera dimensions must be positive")
        if not all(_is_finite_number(v) for v in (self.fx, self.fy, self.cx, self.cy, self.depth_scale_m)):
            raise ValueError("camera intrinsics and depth_scale_m must be finite")
        if self.fx <= 0.0 or self.fy <= 0.0 or self.depth_scale_m <= 0.0:
            raise ValueError("fx, fy, and depth_scale_m must be strictly positive")
        if self.depth_kind != "distance_to_image_plane":
            raise ValueError(f"unsupported depth_kind: {self.depth_kind!r}")
        if not isinstance(self.depth_u16, (bytes, bytearray, memoryview)):
            raise ValueError("depth_u16 must be raw uint16 little-endian bytes")
        expected_bytes = 2 * self.width * self.height
        if len(self.depth_u16) != expected_bytes:
            raise ValueError(f"depth_u16 length {len(self.depth_u16)} != expected {expected_bytes}")
        if not self.snapshot_id:
            raise ValueError("snapshot_id must be non-empty")

    def depth_at_raw_pixel_m(self, u_raw: int, v_raw: int) -> float | None:
        if u_raw < 0 or u_raw >= self.width or v_raw < 0 or v_raw >= self.height:
            return None
        offset = 2 * (v_raw * self.width + u_raw)
        raw_val = struct.unpack_from("<H", self.depth_u16, offset)[0]
        if raw_val == 0:
            return None
        depth_m = float(raw_val) * self.depth_scale_m
        if not (self.min_valid_depth_m <= depth_m <= self.max_valid_depth_m):
            return None
        return depth_m

    def depth_at_rectified_pixel_m(self, u_rect: float, v_rect: float) -> float | None:
        if self.already_rectified or not self.distortion or all(abs(c) == 0.0 for c in self.distortion):
            u_raw = int(math.floor(u_rect + 0.5))
            v_raw = int(math.floor(v_rect + 0.5))
            return self.depth_at_raw_pixel_m(u_raw, v_raw)
        xn = (u_rect - self.cx) / self.fx
        yn = (v_rect - self.cy) / self.fy
        xd, yd = distort_normalized(xn, yn, self.distortion)
        u_raw = int(math.floor(self.fx * xd + self.cx + 0.5))
        v_raw = int(math.floor(self.fy * yd + self.cy + 0.5))
        return self.depth_at_raw_pixel_m(u_raw, v_raw)

    def camera_origin_in_frame(self) -> tuple[float, float, float]:
        t = self.optical_to_frame
        return (t[0][3], t[1][3], t[2][3])

    def camera_to_frame_point(self, xc: float, yc: float, zc: float) -> tuple[float, float, float]:
        t = self.optical_to_frame
        return (
            t[0][0] * xc + t[0][1] * yc + t[0][2] * zc + t[0][3],
            t[1][0] * xc + t[1][1] * yc + t[1][2] * zc + t[1][3],
            t[2][0] * xc + t[2][1] * yc + t[2][2] * zc + t[2][3],
        )

    def camera_to_frame_vector(self, vx: float, vy: float, vz: float) -> tuple[float, float, float]:
        t = self.optical_to_frame
        return (
            t[0][0] * vx + t[0][1] * vy + t[0][2] * vz,
            t[1][0] * vx + t[1][1] * vy + t[1][2] * vz,
            t[2][0] * vx + t[2][1] * vy + t[2][2] * vz,
        )

    def frame_to_camera_point(self, p_frame: Sequence[float]) -> tuple[float, float, float]:
        px, py, pz = _vec3(p_frame, "p_frame")
        t = self.optical_to_frame
        dx = px - t[0][3]
        dy = py - t[1][3]
        dz = pz - t[2][3]
        return (
            t[0][0] * dx + t[1][0] * dy + t[2][0] * dz,
            t[0][1] * dx + t[1][1] * dy + t[2][1] * dz,
            t[0][2] * dx + t[1][2] * dy + t[2][2] * dz,
        )


def validate_calibrated_rgbd_view(
    camera_id: str,
    rgb_entry: Mapping[str, Any] | None,
    depth_entry: Mapping[str, Any] | None,
    *,
    expected_frame: str = "base_link",
    expected_snapshot_id: str | None = None,
    require_pose_checked: bool = False,
    camera_role: str = "generic",
    min_valid_depth_m: float = 0.02,
    max_valid_depth_m: float = 5.0,
) -> tuple[CalibratedDepthView | None, dict[str, Any]]:
    """Validate RGB/depth/calibration synchronization and construct a `CalibratedDepthView`."""
    if not isinstance(rgb_entry, Mapping) or not isinstance(depth_entry, Mapping):
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": "missing_rgb_or_depth_payload",
        }
    cal = rgb_entry.get("calibration")
    if not isinstance(cal, Mapping):
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": "missing_calibration",
        }
    if cal.get("available") is not True:
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": str(cal.get("reason") or "calibration_unavailable"),
        }
    if cal.get("rgb_depth_aligned") is not True:
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": str(cal.get("reason") or "rgb_depth_not_aligned"),
        }
    pose_checked = cal.get("pose_checked_against_render")
    if pose_checked is False or (require_pose_checked and pose_checked is not True):
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": "camera_pose_not_checked_against_render",
        }

    rgb_sid = str(rgb_entry.get("snapshot_id") or "")
    cal_sid = str(cal.get("snapshot_id") or "")
    dep_sid = str(depth_entry.get("snapshot_id") or "")
    if not rgb_sid or not cal_sid or not dep_sid:
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": "missing_snapshot_id",
        }
    if not (rgb_sid == cal_sid == dep_sid):
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": f"snapshot_id_mismatch(rgb={rgb_sid!r},cal={cal_sid!r},depth={dep_sid!r})",
        }
    if expected_snapshot_id is not None and rgb_sid != expected_snapshot_id:
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": f"cross_camera_snapshot_id_skew(got={rgb_sid!r},expected={expected_snapshot_id!r})",
        }

    frame = str(cal.get("frame") or "")
    if frame != expected_frame:
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": f"unexpected_calibration_frame({frame!r}!={expected_frame!r})",
        }
    if str(cal.get("model") or "opencv_pinhole") != "opencv_pinhole":
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": f"unsupported_camera_model({cal.get('model')!r})",
        }
    if str(cal.get("depth_kind") or "distance_to_image_plane") != "distance_to_image_plane":
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": f"unsupported_depth_kind({cal.get('depth_kind')!r})",
        }
    if str(depth_entry.get("encoding") or "").upper() != "RAW_UINT16":
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": f"unsupported_depth_encoding({depth_entry.get('encoding')!r})",
        }

    try:
        width = int(depth_entry["width"])
        height = int(depth_entry["height"])
        cal_w = int(cal.get("width", width))
        cal_h = int(cal.get("height", height))
        rgb_w = int(rgb_entry.get("width", width))
        rgb_h = int(rgb_entry.get("height", height))
        if (width, height) != (cal_w, cal_h) or (width, height) != (rgb_w, rgb_h):
            raise ValueError("rgb/depth/calibration resolution mismatch")
        depth_bytes = bytes(depth_entry["image_data"])
        view = CalibratedDepthView(
            camera_id=camera_id,
            width=width,
            height=height,
            fx=float(cal["fx"]),
            fy=float(cal["fy"]),
            cx=float(cal["cx"]),
            cy=float(cal["cy"]),
            distortion=_norm_distortion(cal.get("distortion")),
            optical_to_frame=_mat4(cal["optical_to_frame"]),
            depth_u16=depth_bytes,
            depth_scale_m=float(cal.get("depth_scale_m", 0.001)),
            snapshot_id=rgb_sid,
            frame=frame,
            camera_role=camera_role,
            already_rectified=False,
            depth_kind=str(cal.get("depth_kind") or "distance_to_image_plane"),
            min_valid_depth_m=min_valid_depth_m,
            max_valid_depth_m=max_valid_depth_m,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return None, {
            "camera_id": camera_id,
            "available": False,
            "status": "unavailable",
            "reason": f"invalid_calibration_or_depth({exc})",
        }

    return view, {
        "camera_id": camera_id,
        "available": True,
        "status": "ok",
        "snapshot_id": rgb_sid,
        "frame": frame,
        "camera_role": camera_role,
        "width": width,
        "height": height,
    }


def project_point_to_view(view: CalibratedDepthView, point_frame_m: Sequence[float]) -> dict[str, Any]:
    """Project a 3D point in `view.frame` into rectified and raw camera pixels."""
    xc, yc, zc = view.frame_to_camera_point(point_frame_m)
    if zc <= 1e-6:
        return {
            "in_front": False,
            "in_bounds": False,
            "expected_depth_m": round(zc, 6),
            "point_camera_m": [round(xc, 6), round(yc, 6), round(zc, 6)],
            "rectified_uv": None,
            "raw_uv": None,
        }
    xn = xc / zc
    yn = yc / zc
    u_rect = view.fx * xn + view.cx
    v_rect = view.fy * yn + view.cy
    if view.already_rectified or not view.distortion:
        u_raw, v_raw = u_rect, v_rect
    else:
        xd, yd = distort_normalized(xn, yn, view.distortion)
        u_raw = view.fx * xd + view.cx
        v_raw = view.fy * yd + view.cy
    in_bounds = (
        0.0 <= u_rect < float(view.width)
        and 0.0 <= v_rect < float(view.height)
        and 0.0 <= u_raw < float(view.width)
        and 0.0 <= v_raw < float(view.height)
    )
    return {
        "in_front": True,
        "in_bounds": in_bounds,
        "expected_depth_m": round(zc, 6),
        "point_camera_m": [round(xc, 6), round(yc, 6), round(zc, 6)],
        "rectified_uv": [round(u_rect, 3), round(v_rect, 3)],
        "raw_uv": [round(u_raw, 3), round(v_raw, 3)],
    }


def sample_depth_patch_in_view(
    view: CalibratedDepthView,
    u: float,
    v: float,
    *,
    patch_radius: int = 2,
    min_valid_fraction: float = 0.5,
    input_is_rectified: bool = True,
) -> dict[str, Any]:
    """Sample a calibrated `(2r+1)x(2r+1)` rectified depth patch and backproject to `view.frame`."""
    if not (_is_finite_number(u) and _is_finite_number(v)):
        return {"valid": False, "reason": "non_finite_pixel"}
    r = max(0, int(patch_radius))
    if input_is_rectified or view.already_rectified or not view.distortion:
        u_rect = float(u)
        v_rect = float(v)
    else:
        xd = (float(u) - view.cx) / view.fx
        yd = (float(v) - view.cy) / view.fy
        xn, yn = undistort_normalized(xd, yd, view.distortion)
        u_rect = view.fx * xn + view.cx
        v_rect = view.fy * yn + view.cy

    u0 = int(math.floor(u_rect + 0.5))
    v0 = int(math.floor(v_rect + 0.5))
    if not (0 <= u0 < view.width and 0 <= v0 < view.height):
        return {
            "valid": False,
            "reason": "pixel_out_of_bounds",
            "rectified_uv": [round(u_rect, 3), round(v_rect, 3)],
        }

    # Unit ray in `view.frame` for optional stereo two-ray triangulation.
    xn_c = (u_rect - view.cx) / view.fx
    yn_c = (v_rect - view.cy) / view.fy
    ray_dir_raw = view.camera_to_frame_vector(xn_c, yn_c, 1.0)
    ray_norm = math.sqrt(sum(c * c for c in ray_dir_raw))
    ray_dir = tuple(c / ray_norm for c in ray_dir_raw) if ray_norm > 1e-12 else (0.0, 0.0, 1.0)
    ray_origin = view.camera_origin_in_frame()

    depths: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    total_pixels = 0
    for dv in range(-r, r + 1):
        vv = v0 + dv
        if vv < 0 or vv >= view.height:
            continue
        for du in range(-r, r + 1):
            uu = u0 + du
            if uu < 0 or uu >= view.width:
                continue
            total_pixels += 1
            d_m = view.depth_at_rectified_pixel_m(float(uu), float(vv))
            if d_m is None:
                continue
            xc = (float(uu) - view.cx) / view.fx * d_m
            yc = (float(vv) - view.cy) / view.fy * d_m
            px, py, pz = view.camera_to_frame_point(xc, yc, d_m)
            depths.append(d_m)
            xs.append(px)
            ys.append(py)
            zs.append(pz)

    valid_fraction = (len(depths) / total_pixels) if total_pixels > 0 else 0.0
    if not depths or valid_fraction < float(min_valid_fraction):
        return {
            "valid": False,
            "reason": "insufficient_valid_depth_samples",
            "rectified_uv": [round(u_rect, 3), round(v_rect, 3)],
            "patch_center_uv": [u0, v0],
            "patch_hw": [2 * r + 1, 2 * r + 1],
            "valid_samples": len(depths),
            "total_samples": total_pixels,
            "valid_fraction": round(valid_fraction, 4),
            "ray_origin_m": [round(c, 6) for c in ray_origin],
            "ray_dir_unit": [round(c, 6) for c in ray_dir],
        }

    depths_sorted = sorted(depths)
    med_depth = float(median(depths_sorted))
    q25 = depths_sorted[len(depths_sorted) // 4]
    q75 = depths_sorted[(3 * len(depths_sorted)) // 4]
    surface_xyz = (float(median(xs)), float(median(ys)), float(median(zs)))

    return {
        "valid": True,
        "camera_id": view.camera_id,
        "snapshot_id": view.snapshot_id,
        "frame": view.frame,
        "rectified_uv": [round(u_rect, 3), round(v_rect, 3)],
        "patch_center_uv": [u0, v0],
        "patch_hw": [2 * r + 1, 2 * r + 1],
        "valid_samples": len(depths),
        "total_samples": total_pixels,
        "valid_fraction": round(valid_fraction, 4),
        "measured_depth_m": round(med_depth, 6),
        "depth_iqr_m": round(q75 - q25, 6),
        "surface_xyz_m": [round(c, 6) for c in surface_xyz],
        "ray_origin_m": [round(c, 6) for c in ray_origin],
        "ray_dir_unit": [round(c, 6) for c in ray_dir],
    }
