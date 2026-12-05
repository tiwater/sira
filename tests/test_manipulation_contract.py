"""Unit tests for pure-stdlib `sira.manipulation_contract` (`ADR 0007`).

Covers exact 3D stereo ray triangulation (convergent, skew-rejected, parallel-rejected,
negative-depth-rejected), SE(2) off-center rigid-body lever-arm kinematics, 2D corridor
stroke covering, and dataclass provenance invariants.
"""
from __future__ import annotations

import math
import pytest

from sira.manipulation_contract import (
    AntipodalGraspCandidate,
    Receptacle3DCalibration,
    compute_se2_rigid_placement,
    plan_linear_push_strokes,
    triangulate_two_rays_3d,
    wrap_angle_rad,
)


def test_stereo_ray_triangulation_exact_and_epipolar_rejections() -> None:
    target = [0.18, -0.05, 0.785]
    oa = [0.0, -0.41, 1.308]
    ob = [0.22, -0.09, 0.910]
    da = [target[i] - oa[i] for i in range(3)]
    db = [target[i] - ob[i] for i in range(3)]

    ok = triangulate_two_rays_3d(oa, da, ob, db)
    assert ok["valid"] is True
    for est, gt in zip(ok["xyz_m"], target):
        assert abs(est - gt) < 1e-4
    assert ok["skew_distance_m"] < 1e-4

    # Skewed rays (> max_skew_m) must be rejected rather than fabricating a midpoint
    db_skew = [target[0] + 0.08 - ob[0], target[1] - ob[1], target[2] - ob[2]]
    bad_skew = triangulate_two_rays_3d(oa, da, ob, db_skew, max_skew_m=0.025)
    assert bad_skew["valid"] is False
    assert bad_skew["reason"] == "epipolar_skew_exceeded"

    # Nearly parallel rays must be rejected
    bad_par = triangulate_two_rays_3d([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.01, 0.0, 1.0], [0.001, 0.0, -1.0])
    assert bad_par["valid"] is False
    assert bad_par["reason"] == "insufficient_parallax"

    # Behind-camera intersection must be rejected
    bad_depth = triangulate_two_rays_3d(oa, [-v for v in da], ob, db)
    assert bad_depth["valid"] is False
    assert bad_depth["reason"] == "ray_depth_out_of_range"


def test_se2_rigid_body_lever_arm_placement() -> None:
    # Object centered at [0.20, 0.00] facing +X (0 rad), pinched 0.05m behind center along handle at [0.15, 0.00]
    # Rotate object 180 deg to face -X (pi rad) with new object center at [-0.10, 0.04]:
    # Handle must now sit at +0.05m (+X) relative to new center -> [-0.05, 0.04]!
    res = compute_se2_rigid_placement(
        target_center_xy_m=[-0.10, 0.04],
        target_heading_rad=math.pi,
        pick_point_xy_m=[0.15, 0.00],
        pick_center_xy_m=[0.20, 0.00],
        pick_heading_rad=0.0,
        pick_jaw_yaw_rad=0.0,
    )
    assert abs(res["drop_fingertip_xy_m"][0] - (-0.05)) < 1e-4
    assert abs(res["drop_fingertip_xy_m"][1] - 0.04) < 1e-4
    assert abs(abs(res["drop_jaw_yaw_rad"]) - math.pi) < 1e-4

    # 90-degree CCW rotation (+X -> +Y): lever arm [-0.05, 0.0] rotates to [0.0, -0.05]
    res90 = compute_se2_rigid_placement(
        target_center_xy_m=[0.0, 0.10],
        target_heading_rad=0.5 * math.pi,
        pick_point_xy_m=[0.15, 0.00],
        pick_center_xy_m=[0.20, 0.00],
        pick_heading_rad=0.0,
        pick_jaw_yaw_rad=0.0,
    )
    assert abs(res90["drop_fingertip_xy_m"][0] - 0.0) < 1e-4
    assert abs(res90["drop_fingertip_xy_m"][1] - 0.05) < 1e-4
    assert abs(wrap_angle_rad(res90["drop_jaw_yaw_rad"] - 0.5 * math.pi)) < 1e-4


def test_linear_push_strokes_corridor_grouping_and_invariants() -> None:
    # Three collinear blocks along x=-0.20..-0.08, y=0.0 plus one separated block at y=0.14
    pts = [[-0.22, 0.00], [-0.14, 0.01], [-0.08, -0.01], [-0.15, 0.15]]
    out = plan_linear_push_strokes(pts, [0.05, 0.00], tool_width_m=0.09)
    assert out["status"] == "ok"
    assert out["authoritative_completion"] is False
    assert out["strokes_count"] == 2
    assert out["strokes"][0]["captured_count"] == 3

    with pytest.raises(ValueError):
        Receptacle3DCalibration(
            interior_center_xy_m=(0.0, 0.0),
            interior_bbox_xy_m=(-0.1, -0.1, 0.1, 0.1),
            floor_z_m=0.85,
            estimated_rim_z_m=0.80,  # invalid: rim below floor
            safe_release_z_m=0.90,
            safe_transit_z_m=0.98,
            reachable_arms=("left",),
        )

    cand = AntipodalGraspCandidate(
        xy_m=(0.12, -0.05),
        width_m=0.018,
        in_jaw_yaw_rad=3.5 * math.pi,
        along_fraction=-0.25,
        taper_slope=0.02,
        quality_score=0.92,
        reachable_arms=("right",),
    )
    assert -math.pi <= cand.to_dict()["in_jaw_yaw_rad"] <= math.pi
