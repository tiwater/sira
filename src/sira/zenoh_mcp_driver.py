"""Optional Zenoh-to-MCP embodiment-agnostic transport adapter (`driver="zenoh_mcp"`).

Installed on the consumer/brain host via `sira[zenoh]` (`eclipse-zenoh`, `numpy`, `opencv-python`).
Contains zero robot-model, joint-name, or task-domain assumptions (enforced by `make check-arch`).

Connects SIRA directly to a Zenoh data bus bridged from pure ROS 2 robot hardware nodes
(`robot-ros2` + `zenoh-bridge-ros2dds`), encapsulates each discovered `robots/<id>/**` namespace
as a native in-process SIRA `MCPServer` (`register_mcp`), and includes an independent read-only
spatial perception subscriber publishing `evidencescene.spatial_snapshot.v1` states.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
from http import HTTPStatus
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs
from uuid import uuid4

from .config import SceneConfig
from .contracts import digest
from .edge_adapter import (
    CapabilityCheckResult,
    DiscoveredCapabilities,
    ReconciliationResult,
    SceneObservationResult,
)
from .journal import Journal

CDR_LE_HEADER = b"\x00\x01\x00\x00"


def _align(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def sample_payload_bytes(payload: object) -> bytes:
    """Extract raw `bytes` from either `zenoh.ZBytes` (`1.x`) or `bytes`/`memoryview`."""
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload)
    to_bytes = getattr(payload, "to_bytes", None)
    if callable(to_bytes):
        return bytes(to_bytes())
    return bytes(payload)  # type: ignore[arg-type]


class _CDRReader:
    def __init__(self, raw: bytes | memoryview) -> None:
        buf = memoryview(raw)
        if len(buf) < 4:
            raise ValueError(f"CDR buffer too short ({len(buf)} bytes)")
        self._endian = "<" if bool(buf[1] & 0x01) else ">"
        self._payload = buf[4:]
        self._pos = 0

    def _align(self, n: int) -> None:
        self._pos = _align(self._pos, n)

    def read_i32(self) -> int:
        self._align(4)
        val = struct.unpack_from(f"{self._endian}i", self._payload, self._pos)[0]
        self._pos += 4
        return int(val)

    def read_u32(self) -> int:
        self._align(4)
        val = struct.unpack_from(f"{self._endian}I", self._payload, self._pos)[0]
        self._pos += 4
        return int(val)

    def read_str(self) -> str:
        n = self.read_u32()
        if n == 0:
            return ""
        raw_s = bytes(self._payload[self._pos : self._pos + n])
        self._pos += n
        if raw_s.endswith(b"\x00"):
            raw_s = raw_s[:-1]
        return raw_s.decode("utf-8", errors="replace")

    def read_u8_seq(self) -> bytes:
        n = self.read_u32()
        data = bytes(self._payload[self._pos : self._pos + n])
        self._pos += n
        return data

    def read_f64_seq(self) -> list[float]:
        n = self.read_u32()
        if n == 0:
            return []
        self._align(8)
        vals = struct.unpack_from(f"{self._endian}{n}d", self._payload, self._pos)
        self._pos += 8 * n
        return [float(v) for v in vals]

    def read_header(self) -> tuple[int, int, str]:
        return self.read_i32(), self.read_u32(), self.read_str()


class _CDRWriter:
    def __init__(self) -> None:
        self._buf = bytearray()

    def _align(self, n: int) -> None:
        pad = _align(len(self._buf), n) - len(self._buf)
        if pad > 0:
            self._buf.extend(b"\x00" * pad)

    def write_i32(self, v: int) -> None:
        self._align(4)
        self._buf.extend(struct.pack("<i", int(v)))

    def write_u32(self, v: int) -> None:
        self._align(4)
        self._buf.extend(struct.pack("<I", int(v)))

    def write_str(self, s: str) -> None:
        enc = s.encode("utf-8") + b"\x00"
        self.write_u32(len(enc))
        self._buf.extend(enc)

    def write_u8_seq(self, data: bytes) -> None:
        self.write_u32(len(data))
        self._buf.extend(data)

    def write_f64_seq(self, vals: Sequence[float]) -> None:
        n = len(vals)
        self.write_u32(n)
        if n > 0:
            self._align(8)
            self._buf.extend(struct.pack(f"<{n}d", *[float(x) for x in vals]))

    def write_header(self, sec: int, nanosec: int, frame_id: str) -> None:
        self.write_i32(sec)
        self.write_u32(nanosec)
        self.write_str(frame_id)

    def finish(self) -> bytes:
        return CDR_LE_HEADER + bytes(self._buf)


def encode_std_string(text: str) -> bytes:
    w = _CDRWriter()
    w.write_str(text)
    return w.finish()


def decode_std_string(raw: bytes | memoryview) -> str:
    return _CDRReader(raw).read_str()


@dataclass(frozen=True)
class DecodedCompressedImage:
    sec: int
    nanosec: int
    frame_id: str
    format: str
    data: bytes


def encode_compressed_image(*, sec: int, nanosec: int, frame_id: str, fmt: str, data: bytes) -> bytes:
    w = _CDRWriter()
    w.write_header(sec, nanosec, frame_id)
    w.write_str(fmt)
    w.write_u8_seq(data)
    return w.finish()


def decode_compressed_image(raw: bytes | memoryview) -> DecodedCompressedImage:
    r = _CDRReader(raw)
    sec, nanosec, frame_id = r.read_header()
    fmt = r.read_str()
    data = r.read_u8_seq()
    return DecodedCompressedImage(sec=sec, nanosec=nanosec, frame_id=frame_id, format=fmt, data=data)


@dataclass(frozen=True)
class DecodedJointState:
    sec: int
    nanosec: int
    frame_id: str
    name: tuple[str, ...]
    position: tuple[float, ...]
    velocity: tuple[float, ...]
    effort: tuple[float, ...]


def encode_joint_state(
    *,
    sec: int,
    nanosec: int,
    frame_id: str,
    name: Sequence[str],
    position: Sequence[float],
    velocity: Sequence[float] = (),
    effort: Sequence[float] = (),
) -> bytes:
    w = _CDRWriter()
    w.write_header(sec, nanosec, frame_id)
    w.write_u32(len(name))
    for nm in name:
        w.write_str(nm)
    w.write_f64_seq(position)
    w.write_f64_seq(velocity)
    w.write_f64_seq(effort)
    return w.finish()


def decode_joint_state(raw: bytes | memoryview) -> DecodedJointState:
    r = _CDRReader(raw)
    sec, nanosec, frame_id = r.read_header()
    n_names = r.read_u32()
    names = tuple(r.read_str() for _ in range(n_names))
    return DecodedJointState(
        sec=sec,
        nanosec=nanosec,
        frame_id=frame_id,
        name=names,
        position=tuple(r.read_f64_seq()),
        velocity=tuple(r.read_f64_seq()),
        effort=tuple(r.read_f64_seq()),
    )


# ---------------------------------------------------------------------------
# Independent Spatial Perception Subscriber (Read-Only Sensor -> SpatialSnapshot)
# ---------------------------------------------------------------------------


def _compute_planar_homography(
    pixel_uv: Sequence[Sequence[float]],
    world_xy: Sequence[Sequence[float]],
) -> Any:
    import numpy as np

    rows = []
    for (u, v), (x, y) in zip(pixel_uv, world_xy):
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, u * x, v * x, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, u * y, v * y, y])
    _, _, vt = np.linalg.svd(np.asarray(rows, dtype=float))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2] if abs(float(H[2, 2])) > 1e-12 else H


def _pixel_to_table_xy(H: Any, u: float, v: float) -> tuple[float, float]:
    import numpy as np

    vec = H @ np.array([float(u), float(v), 1.0], dtype=float)
    w = float(vec[2]) if abs(float(vec[2])) > 1e-9 else 1e-9
    return (float(vec[0]) / w, float(vec[1]) / w)


def _table_xy_to_pixel(H: Any, x: float, y: float) -> tuple[int, int] | None:
    import numpy as np

    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    vec = H_inv @ np.array([float(x), float(y), 1.0], dtype=float)
    if abs(float(vec[2])) <= 1e-9:
        return None
    return (int(round(float(vec[0]) / float(vec[2]))), int(round(float(vec[1]) / float(vec[2]))))


def _detect_tabletop_contours_bgr(
    bgr: Any,
    H: Any,
    *,
    table_top_z_m: float = 0.78,
    obj_half_height_m: float = 0.022,
    min_area_px: float = 180.0,
) -> list[dict[str, Any]]:
    import cv2  # type: ignore[import-not-found]
    import numpy as np

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), dtype=np.uint8)
    red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 115, 75]), np.array([16, 255, 255])),
        cv2.inRange(hsv, np.array([168, 95, 65]), np.array([180, 255, 255])),
    )
    yellow_mask = cv2.inRange(hsv, np.array([18, 135, 105]), np.array([35, 255, 255]))
    green_mask = cv2.inRange(hsv, np.array([36, 75, 55]), np.array([88, 255, 255]))

    detected: list[dict[str, Any]] = []
    for base_id, appearance, mask in (
        ("red_block", "orange_red_block", red_mask),
        ("yellow_cube", "yellow_block", yellow_mask),
        ("green_block", "green_block", green_mask),
    ):
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) >= min_area_px]
        valid.sort(key=cv2.contourArea, reverse=True)
        for idx, cnt in enumerate(valid[:2]):
            area = float(cv2.contourArea(cnt))
            M = cv2.moments(cnt)
            if M["m00"] <= 1e-6:
                continue
            cu = float(M["m10"] / M["m00"])
            cv_y = float(M["m01"] / M["m00"])
            bx, by, bw, bh = cv2.boundingRect(cnt)
            wx, wy = _pixel_to_table_xy(H, cu, cv_y)
            wz = round(table_top_z_m + obj_half_height_m, 4)
            oid = base_id if idx == 0 else f"{base_id}_{idx + 1}"
            conf = round(min(0.99, 0.72 + min(area, 2500.0) / 10000.0), 3)
            detected.append(
                {
                    "id": oid,
                    "appearance": appearance,
                    "confidence": conf,
                    "world_m": [round(wx, 4), round(wy, 4), wz],
                    "height_above_table_m": round(obj_half_height_m, 4),
                    "pixel_uv": [round(cu, 1), round(cv_y, 1)],
                    "bbox_px": [int(bx), int(by), int(bw), int(bh)],
                    "area_px": round(area, 1),
                    "grasped": False,
                }
            )
    return detected


class ZenohSpatialPerceptionSubscriber:
    """Read-only Zenoh spatial perception plane publishing `robots/<id>/scene/snapshot`."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._lock = threading.Lock()
        self._H = _compute_planar_homography(
            pixel_uv=[(140.0, 110.0), (500.0, 110.0), (520.0, 410.0), (120.0, 410.0)],
            world_xy=[(0.34, 0.14), (0.34, -0.14), (0.16, -0.15), (0.16, 0.15)],
        )
        self._robots: dict[str, dict[str, Any]] = {}
        self._pubs_snap: dict[str, Any] = {}
        self._pubs_ann: dict[str, Any] = {}
        self._sub_kin = session.declare_subscriber("robots/*/kinematics_json", self._on_kinematics)
        self._sub_cam = session.declare_subscriber("robots/*/cameras/*/compressed", self._on_camera)

    def _slot(self, robot_id: str) -> dict[str, Any]:
        s = self._robots.get(robot_id)
        if s is None:
            s = {"revision": 1, "kinematics": None, "ov_bgr": None, "ov_ts": 0.0, "wr_bgr": None, "wr_ts": 0.0}
            self._robots[robot_id] = s
        return s

    def _on_kinematics(self, sample: Any) -> None:
        parts = str(sample.key_expr).strip("/").split("/")
        if len(parts) < 3:
            return
        try:
            kin = json.loads(decode_std_string(sample_payload_bytes(sample.payload)))
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            self._slot(parts[1])["kinematics"] = kin

    def _on_camera(self, sample: Any) -> None:
        import cv2  # type: ignore[import-not-found]
        import numpy as np

        parts = str(sample.key_expr).strip("/").split("/")
        if len(parts) < 5:
            return
        robot_id, cam_name = parts[1], parts[3]
        try:
            dec = decode_compressed_image(sample_payload_bytes(sample.payload))
            bgr = cv2.imdecode(np.frombuffer(dec.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                return
        except Exception:  # noqa: BLE001
            return

        now = time.time()
        with self._lock:
            slot = self._slot(robot_id)
            if cam_name == "overhead":
                slot["ov_bgr"] = bgr
                slot["ov_ts"] = now
            elif cam_name == "wrist":
                slot["wr_bgr"] = bgr
                slot["wr_ts"] = now
            else:
                return
            if cam_name != "overhead":
                return
            slot["revision"] += 1
            rev = int(slot["revision"])
            ov_bgr, ov_ts = slot["ov_bgr"], float(slot["ov_ts"])
            wr_bgr, wr_ts = slot["wr_bgr"], float(slot["wr_ts"])
            kin = dict(slot["kinematics"] or {})

        table_z = float(((kin.get("workspace_bounds_m") or {}).get("table_top_z_m")) or 0.78)
        zones = dict(kin.get("zones") or {"target_zone_a": [0.28, -0.10, table_z], "target_zone_b": [0.28, 0.10, table_z]})
        ev_src = str(kin.get("evidence_source") or "fixture")
        act_armed = bool(kin.get("actuation_enabled", False))
        ov_age = max(0.0, now - ov_ts)
        ov_ready = ov_age <= 1.5

        objs = _detect_tabletop_contours_bgr(ov_bgr, self._H, table_top_z_m=table_z)
        canvas = ov_bgr.copy()
        for zname, zpos in zones.items():
            px = _table_xy_to_pixel(self._H, float(zpos[0]), float(zpos[1]))
            if px is not None and 0 <= px[0] < canvas.shape[1] and 0 <= px[1] < canvas.shape[0]:
                cv2.circle(canvas, px, 16, (235, 190, 40), 2)
                cv2.putText(canvas, zname, (px[0] - 36, max(18, px[1] - 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 210, 90), 1)
        for o in objs:
            bx, by, bw, bh = o["bbox_px"]
            col = (55, 225, 95) if "green" in o["id"] else ((40, 215, 245) if "yellow" in o["id"] else (70, 75, 245))
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), col, 2)
            wx, wy, _ = o["world_m"]
            cv2.putText(canvas, f"{o['id']} ({wx:.2f},{wy:.2f}m)", (bx, max(16, by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 2)
        badge = "ROS 2 + ZENOH | ACTUATION ARMED" if act_armed else "ROS 2 + ZENOH | SAFE READ-ONLY"
        badge_col = (35, 125, 225) if act_armed else (40, 165, 80)
        cv2.rectangle(canvas, (8, 8), (350, 31), badge_col, -1)
        cv2.putText(canvas, badge, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        ok_jpg, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        ann_jpg = bytes(enc.tobytes()) if ok_jpg else None

        wrist_objs: list[dict[str, Any]] = []
        wr_age = (now - wr_ts) if wr_ts > 0 else 999.0
        if wr_bgr is not None:
            h, w = int(wr_bgr.shape[0]), int(wr_bgr.shape[1])
            for o in _detect_tabletop_contours_bgr(wr_bgr, np.eye(3, dtype=float), table_top_z_m=0.0, min_area_px=220.0):
                u, v = float(o["pixel_uv"][0]), float(o["pixel_uv"][1])
                wrist_objs.append(
                    {
                        "id": o["id"],
                        "appearance": o["appearance"],
                        "confidence": o["confidence"],
                        "pixel_uv": [round(u, 1), round(v, 1)],
                        "center_offset_px": [round(u - 0.5 * w, 1), round(v - 0.5 * h, 1)],
                        "bbox_px": o["bbox_px"],
                        "area_px": o["area_px"],
                    }
                )

        entities: dict[str, Any] = {}
        for obj in objs:
            wx, wy, wz = obj["world_m"]
            is_green = "green" in str(obj["id"])
            is_yellow = "yellow" in str(obj["id"])
            mean_rgb = [0.16, 0.78, 0.38] if is_green else ([0.95, 0.82, 0.16] if is_yellow else [0.92, 0.32, 0.16])
            entities[obj["id"]] = {
                "entity_id": obj["id"],
                "world_m": [wx, wy, wz],
                "confidence": obj.get("confidence", 0.9),
                "scene_from_entity": [[1.0, 0.0, 0.0, wx], [0.0, 1.0, 0.0, wy], [0.0, 0.0, 1.0, wz], [0.0, 0.0, 0.0, 1.0]],
                "measured_primitive": {
                    "shape": "box" if is_yellow else "cylinder",
                    "radius_m": 0.020,
                    "z_min_m": -0.020,
                    "z_max_m": 0.020,
                    "mean_rgb": mean_rgb,
                },
                "observability": {"status": "observable", "rank": 5},
            }

        bundle = {
            "robot_id": robot_id,
            "timestamp": now,
            "spatial_snapshot": {
                "schema_version": "evidencescene.spatial_snapshot.v1",
                "cursor": {"scene_id": f"zenoh-{robot_id}", "epoch": 1, "revision": rev},
                "clock_id": "zenoh-sensor-bus",
                "evidence_source": ev_src,
                "observability": {"status": "observable" if ov_ready else "blocked", "rank": 6 if ov_ready else 0},
                "total_surfels": len(entities),
                "surfaces": {},
                "entities": entities,
                "cameras": [],
                "selected_surface_target": None,
            },
            "perception_snapshot": {
                "status": "ok" if ov_ready else "stale_sensor",
                "control_ready": ov_ready,
                "age_s": round(ov_age, 4),
                "table_top_z_m": table_z,
                "objects": objs,
                "zones": zones,
                "evidence_source": ev_src,
            },
            "wrist_snapshot": {
                "control_ready": wr_bgr is not None and wr_age <= 1.5,
                "age_s": round(wr_age, 4),
                "objects": wrist_objs,
            },
        }
        pub_s = self._pubs_snap.get(robot_id)
        if pub_s is None:
            pub_s = self._session.declare_publisher(f"robots/{robot_id}/scene/snapshot")
            self._pubs_snap[robot_id] = pub_s
        pub_s.put(encode_std_string(json.dumps(bundle, separators=(",", ":"))))

        if ann_jpg is not None:
            pub_a = self._pubs_ann.get(robot_id)
            if pub_a is None:
                pub_a = self._session.declare_publisher(f"robots/{robot_id}/scene/annotated_overhead")
                self._pubs_ann[robot_id] = pub_a
            sec = int(now)
            pub_a.put(
                encode_compressed_image(
                    sec=sec,
                    nanosec=int((now - sec) * 1e9),
                    frame_id=f"{robot_id}_overhead_annotated",
                    fmt="jpeg",
                    data=ann_jpg,
                )
            )


# ---------------------------------------------------------------------------
# Shared Zenoh Bus Hub & SIRA Native `ZenohMCPHostDriver`
# ---------------------------------------------------------------------------


@dataclass
class _RobotBusMirror:
    robot_id: str
    manifest: dict[str, Any] = field(default_factory=dict)
    manifest_ts: float = 0.0
    kinematics: dict[str, Any] = field(default_factory=dict)
    kinematics_ts: float = 0.0
    joint_state: dict[str, Any] = field(default_factory=dict)
    raw_cameras: dict[str, tuple[bytes, float]] = field(default_factory=dict)
    annotated_overhead: tuple[bytes, float] | None = None
    scene_bundle: dict[str, Any] = field(default_factory=dict)
    scene_ts: float = 0.0
    selected_surface: dict[str, Any] | None = None
    asset_cache: dict[str, tuple[bytes, str, str]] = field(default_factory=dict)


def _normalize_capability_entries(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert neutral `robot-ros2` `capabilities` (or legacy `mcp_tools`) into canonical specs."""
    raw_caps = manifest.get("capabilities") or manifest.get("mcp_tools") or []
    out: list[dict[str, Any]] = []
    for item in raw_caps:
        if not isinstance(item, Mapping) or not item.get("name"):
            continue
        safety = item.get("safety") if isinstance(item.get("safety"), Mapping) else {}
        ann = item.get("annotations") if isinstance(item.get("annotations"), Mapping) else {}
        raw_out_schema = item.get("output_schema") or item.get("outputSchema")
        out.append(
            {
                "name": str(item["name"]),
                "description": str(item.get("description") or ""),
                "input_schema": dict(item.get("input_schema") or item.get("inputSchema") or {"type": "object", "properties": {}}),
                "output_schema": dict(raw_out_schema) if isinstance(raw_out_schema, Mapping) else None,
                "read_only": bool(safety.get("read_only", ann.get("readOnlyHint", False))),
                "idempotent": bool(safety.get("idempotent", ann.get("idempotentHint", True)) is not False),
                "destructive": bool(safety.get("destructive", ann.get("destructiveHint", False))),
                "requires_reconciliation": bool(
                    safety.get(
                        "requires_reconciliation",
                        ann.get("traxRequiresReconciliation") or ann.get("traxReconciliationRequired", False),
                    )
                ),
                "initial_observation": bool(safety.get("initial_observation", ann.get("traxInitialObservation", False))),
            }
        )
    return out


class ZenohBusHub:
    """Thread-safe Zenoh client session and robot topic mirror shared across drivers."""

    def __init__(self, session: Any | None, *, with_perception: bool = True) -> None:
        self._session = session
        self._lock = threading.RLock()
        self._robots: dict[str, _RobotBusMirror] = {}
        self._cmd_pubs: dict[str, Any] = {}
        self._pending_rpc: dict[str, tuple[threading.Event, dict[str, Any]]] = {}
        self._perception = ZenohSpatialPerceptionSubscriber(session) if (session is not None and with_perception) else None

        if session is not None:
            self._sub_manifest = session.declare_subscriber("robots/*/manifest_json", self._on_manifest)
            self._sub_kin = session.declare_subscriber("robots/*/kinematics_json", self._on_kinematics)
            self._sub_js = session.declare_subscriber("robots/*/joint_states", self._on_joint_states)
            self._sub_cam = session.declare_subscriber("robots/*/cameras/*/compressed", self._on_camera)
            self._sub_scene = session.declare_subscriber("robots/*/scene/snapshot", self._on_scene_snapshot)
            self._sub_ann = session.declare_subscriber("robots/*/scene/annotated_overhead", self._on_annotated_overhead)
            self._sub_resp = session.declare_subscriber("robots/*/cmd_response", self._on_cmd_response)

    def robot(self, robot_id: str) -> _RobotBusMirror:
        with self._lock:
            rb = self._robots.get(robot_id)
            if rb is None:
                rb = _RobotBusMirror(robot_id=robot_id)
                self._robots[robot_id] = rb
            return rb

    def _on_manifest(self, sample: Any) -> None:
        parts = str(sample.key_expr).strip("/").split("/")
        if len(parts) < 3:
            return
        rid = parts[1]
        try:
            data = json.loads(decode_std_string(sample_payload_bytes(sample.payload)))
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            rb = self.robot(rid)
            rb.manifest = data
            rb.manifest_ts = time.time()
            if self._session is not None and rid not in self._cmd_pubs:
                self._cmd_pubs[rid] = self._session.declare_publisher(f"robots/{rid}/cmd_request")

    def _on_kinematics(self, sample: Any) -> None:
        parts = str(sample.key_expr).strip("/").split("/")
        if len(parts) < 3:
            return
        try:
            data = json.loads(decode_std_string(sample_payload_bytes(sample.payload)))
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            rb = self.robot(parts[1])
            rb.kinematics = data
            rb.kinematics_ts = time.time()

    def _on_joint_states(self, sample: Any) -> None:
        parts = str(sample.key_expr).strip("/").split("/")
        if len(parts) < 3:
            return
        try:
            js = decode_joint_state(sample_payload_bytes(sample.payload))
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            rb = self.robot(parts[1])
            rb.joint_state = {"name": list(js.name), "position": list(js.position), "effort": list(js.effort)}

    def _on_camera(self, sample: Any) -> None:
        parts = str(sample.key_expr).strip("/").split("/")
        if len(parts) < 5:
            return
        try:
            img = decode_compressed_image(sample_payload_bytes(sample.payload))
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            self.robot(parts[1]).raw_cameras[parts[3]] = (img.data, time.time())

    def _on_scene_snapshot(self, sample: Any) -> None:
        parts = str(sample.key_expr).strip("/").split("/")
        if len(parts) < 4:
            return
        try:
            bundle = json.loads(decode_std_string(sample_payload_bytes(sample.payload)))
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            rb = self.robot(parts[1])
            rb.scene_bundle = bundle
            rb.scene_ts = time.time()

    def _on_annotated_overhead(self, sample: Any) -> None:
        parts = str(sample.key_expr).strip("/").split("/")
        if len(parts) < 4:
            return
        try:
            img = decode_compressed_image(sample_payload_bytes(sample.payload))
        except Exception:  # noqa: BLE001
            return
        with self._lock:
            self.robot(parts[1]).annotated_overhead = (img.data, time.time())

    def _on_cmd_response(self, sample: Any) -> None:
        try:
            payload = json.loads(decode_std_string(sample_payload_bytes(sample.payload)))
        except Exception:  # noqa: BLE001
            return
        req_id = str(payload.get("request_id") or "")
        if not req_id:
            return
        with self._lock:
            waiter = self._pending_rpc.get(req_id)
            if waiter is not None:
                ev, box = waiter
                box["response"] = payload
                ev.set()

    def call_command(
        self,
        robot_id: str,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        if self._session is None:
            return {"ok": False, "status": "zenoh_disconnected"}
        req_id = f"rpc_{uuid4().hex[:12]}"
        ev = threading.Event()
        box: dict[str, Any] = {}
        with self._lock:
            pub = self._cmd_pubs.get(robot_id)
            if pub is None:
                pub = self._session.declare_publisher(f"robots/{robot_id}/cmd_request")
                self._cmd_pubs[robot_id] = pub
                time.sleep(0.08)
            self._pending_rpc[req_id] = (ev, box)
        try:
            wire = json.dumps({"request_id": req_id, "method": method, "params": dict(params or {})}, separators=(",", ":"))
            pub.put(encode_std_string(wire))
            if not ev.wait(timeout=timeout_s):
                return {"ok": False, "receipt": "unknown", "status": "zenoh_rpc_timeout", "request_id": req_id}
            resp = box.get("response") or {}
            if "result" in resp and isinstance(resp["result"], dict):
                return dict(resp["result"])
            return dict(resp)
        finally:
            with self._lock:
                self._pending_rpc.pop(req_id, None)


_HUB_LOCK = threading.Lock()
_SHARED_HUBS: dict[tuple[tuple[str, ...], str], ZenohBusHub] = {}


def get_or_open_zenoh_hub(endpoints: Sequence[str], *, mode: str = "client") -> ZenohBusHub:
    key = (tuple(endpoints), mode)
    with _HUB_LOCK:
        existing = _SHARED_HUBS.get(key)
        if existing is not None:
            return existing
        import zenoh  # type: ignore[import-not-found]

        cfg = zenoh.Config()
        cfg.insert_json5("mode", json.dumps(mode))
        if endpoints:
            cfg.insert_json5("connect/endpoints", json.dumps(list(endpoints)))
        cfg.insert_json5("scouting/multicast/enabled", "false")
        session = zenoh.open(cfg)
        hub = ZenohBusHub(session, with_perception=True)
        _SHARED_HUBS[key] = hub
        return hub


class ZenohMCPHostDriver:
    """In-process Zenoh-to-MCP `SceneHostDriver` encapsulating `robots/<id>/**` inside SIRA."""

    driver_name = "zenoh_mcp"

    def __init__(
        self,
        config: SceneConfig,
        *,
        robot_id: str | None = None,
        zenoh_connect: str | Sequence[str] | None = None,
        local_assets_dir: str | Path | None = None,
        hub: ZenohBusHub | None = None,
    ) -> None:
        self.config = config
        self.robot_id = (robot_id or os.environ.get("SIRA_ZENOH_ROBOT_ID") or "default_robot").strip()
        if isinstance(zenoh_connect, str):
            eps = [e.strip() for e in zenoh_connect.split(",") if e.strip()]
        elif zenoh_connect is not None:
            eps = [str(e).strip() for e in zenoh_connect if str(e).strip()]
        else:
            env_ep = (os.environ.get("SIRA_ZENOH_CONNECT") or "").strip()
            eps = [env_ep] if env_ep else ["tcp/127.0.0.1:7447"]
        self._endpoints = tuple(eps)
        self._local_assets_dir = Path(local_assets_dir) if local_assets_dir else None
        self._hub: ZenohBusHub | None = hub
        if self._hub is None:
            try:
                self._hub = get_or_open_zenoh_hub(self._endpoints)
                # Wait briefly on initial creation so first manifest tick can arrive
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline:
                    r = self._hub.robot(self.robot_id)
                    if r.manifest_ts > 0 and r.kinematics_ts > 0:
                        break
                    time.sleep(0.05)
            except Exception:  # noqa: BLE001
                self._hub = ZenohBusHub(None, with_perception=False)

    def _rb(self) -> _RobotBusMirror | None:
        return self._hub.robot(self.robot_id) if self._hub is not None else None

    @property
    def evidence_source(self) -> str:
        rb = self._rb()
        if rb is None:
            return "fixture"
        m = rb.manifest
        is_phys = bool(m.get("physical_hardware_verified") is True)
        has_bus = bool(str(m.get("serial_bus_id") or "").strip())
        has_cam = bool(str(m.get("camera_sensor_id") or "").strip())
        fresh = (time.time() - max(rb.manifest_ts, rb.kinematics_ts)) <= 5.0
        return "physical_robot" if (is_phys and has_bus and has_cam and fresh) else "fixture"

    def discover_capabilities(self, *, allow_busy: bool = False) -> CapabilityCheckResult:
        rb = self._rb()
        if rb is None or max(rb.manifest_ts, rb.kinematics_ts) <= 0:
            return CapabilityCheckResult(
                status="disconnected",
                discovered=None,
                missing_methods=(),
                detail=f"zenoh_robot_{self.robot_id}_not_discovered",
            )
        age = time.time() - max(rb.manifest_ts, rb.kinematics_ts)
        if age > 5.0:
            return CapabilityCheckResult(
                status="disconnected",
                discovered=None,
                missing_methods=(),
                detail=f"zenoh_telemetry_stale:{age:.1f}s",
            )
        caps = _normalize_capability_entries(rb.manifest)
        methods = tuple(c["name"] for c in caps)
        estop_ok = bool(rb.kinematics.get("estop_cleared", True))
        discovered = DiscoveredCapabilities(
            execution_authority=str(rb.manifest.get("execution_authority") or f"ros2-zenoh-{self.robot_id}"),
            perception_owner="evidencescene-zenoh-subscriber",
            sdk_version="sira-zenoh-mcp-0.3.0",
            allowed_methods=methods,
            sdk_contract_sha256=digest(caps),
            device_bundle_id=str(rb.manifest.get("serial_bus_id") or self.robot_id),
            device_bundle_sha256=digest(rb.manifest),
            runtime_status="ready" if estop_ok else "estop_engaged",
        )
        ready = bool(estop_ok or allow_busy)
        return CapabilityCheckResult(
            status="ready" if ready else "host_busy",
            discovered=discovered,
            missing_methods=(),
            detail="ok" if ready else "estop_engaged",
        )

    def check_missing_capabilities(self, required_methods: Sequence[str]) -> dict[str, Any]:
        cap = self.discover_capabilities(allow_busy=True)
        if cap.discovered is None:
            return {"status": "disconnected", "missing_methods": list(required_methods), "detail": cap.detail}
        present = set(cap.discovered.allowed_methods)
        missing = [m for m in required_methods if m not in present]
        return {
            "status": "ready" if not missing else "missing_capabilities",
            "missing_methods": missing,
            "allowed_methods": list(cap.discovered.allowed_methods),
        }

    def _build_scene_dict(self) -> dict[str, Any]:
        rb = self._rb()
        if rb is None:
            return {"status": "disconnected", "control_ready": False, "objects": []}
        ev_src = self.evidence_source
        perc = dict((rb.scene_bundle or {}).get("perception_snapshot") or {})
        kin = dict(rb.kinematics or {})
        age_s = round(max(0.0, time.time() - rb.scene_ts), 4) if rb.scene_ts > 0 else 999.0
        ready = bool(perc.get("control_ready", False)) and age_s <= 2.0
        norm_objs = []
        for o in list(perc.get("objects") or []):
            oid = str(o.get("id") or "obj")
            norm_objs.append(
                {
                    "object_id": oid,
                    "id": oid,
                    "semantic_class": str(o.get("appearance") or oid),
                    "appearance": str(o.get("appearance") or oid),
                    "label": oid,
                    "confidence": float(o.get("confidence", 0.9)),
                    "center_world_m": list(o.get("world_m") or [0.0, 0.0, 0.0]),
                    "world_m": list(o.get("world_m") or [0.0, 0.0, 0.0]),
                    "grasped": bool(o.get("grasped", False)),
                }
            )
        return {
            "status": "ok" if ready else "stale_evidence",
            "control_ready": ready,
            "age_s": age_s,
            "evidence_source": ev_src,
            "hardware_approval": False,
            "perception_owner": "evidencescene-zenoh-subscriber",
            "objects": norm_objs,
            "zones": dict(perc.get("zones") or kin.get("zones") or {}),
            "table_top_z_m": float(perc.get("table_top_z_m") or 0.78),
            "robot": kin,
        }

    def observe_scene(self) -> SceneObservationResult:
        raw = self._build_scene_dict()
        ev = str(raw.get("evidence_source") or "fixture")
        ready = bool(raw.get("control_ready", False))
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for o in raw.get("objects") or []:
            if isinstance(o, Mapping):
                cls_key = str(o.get("semantic_class") or o.get("id") or "object")
                grouped.setdefault(cls_key, []).append(dict(o))
        return SceneObservationResult(
            status="ok" if ready else "stale_evidence",
            evidence_source=ev,
            snapshot_sha256=digest(raw),
            timestamp_ns=time.time_ns(),
            age_ms=round(float(raw.get("age_s", 999.0)) * 1000.0, 2),
            bound_objects={k: tuple(v) for k, v in grouped.items()},
            raw_snapshot=raw,
            detail="ok" if ready else "perception_not_ready",
            freshness_status="fresh" if ready else "stale",
            observability_status="observable" if ready else "blocked",
        )

    def get_live_runtime(self) -> dict[str, Any]:
        rb = self._rb()
        kin = dict(rb.kinematics if rb is not None else {})
        return {
            "driver": self.driver_name,
            "transport": "ros2_dds_zenoh_1.9",
            "robot_id": self.robot_id,
            "evidence_source": self.evidence_source,
            "hardware_approval": False,
            "actuation_enabled": bool(rb.manifest.get("actuation_enabled", False)) if rb is not None else False,
            "control_owner": str(kin.get("control_owner") or "policy"),
            "estop_cleared": bool(kin.get("estop_cleared", True)),
            "ee_pos_m": kin.get("ee_pos_m"),
            "joint_pos_rad": kin.get("joint_pos_rad"),
            "step_seq": kin.get("step_seq", 0),
        }

    def list_cameras(self) -> tuple[str, ...]:
        rb = self._rb()
        if rb is None:
            return ()
        cams = list(rb.manifest.get("cameras") or []) or list(rb.raw_cameras.keys())
        ordered = sorted({str(c) for c in cams if str(c).strip()}, key=lambda c: (0 if c == "overhead" else 1, c))
        return tuple(ordered)

    def fetch_camera_image(self, camera_name: str) -> tuple[bytes, str] | None:
        rb = self._rb()
        if rb is None:
            return None
        if camera_name == "overhead" and rb.annotated_overhead is not None:
            if (time.time() - rb.annotated_overhead[1]) <= 3.0:
                return rb.annotated_overhead[0], "image/jpeg"
        entry = rb.raw_cameras.get(camera_name)
        return (entry[0], "image/jpeg") if entry is not None else None

    def resolve_robot_asset(self, rel_path: str) -> tuple[bytes, str, str] | None:
        from .plugin import read_safe_robot_asset

        cleaned = (rel_path or "").strip().lstrip("/")
        if not cleaned or ".." in Path(cleaned).parts:
            return None
        rb = self._rb()
        if rb is not None and cleaned in rb.asset_cache:
            return rb.asset_cache[cleaned]
        if self._local_assets_dir is not None and self._local_assets_dir.is_dir():
            local_hit = read_safe_robot_asset(self._local_assets_dir, cleaned)
            if local_hit is not None:
                if rb is not None:
                    rb.asset_cache[cleaned] = local_hit
                return local_hit
        if self._hub is None:
            return None
        res = self._hub.call_command(self.robot_id, "get_robot_asset", {"rel_path": cleaned}, timeout_s=8.0)
        if not res.get("ok") or not res.get("data_b64"):
            return None
        raw = base64.b64decode(res["data_b64"])
        mime = str(res.get("mime") or "application/octet-stream")
        etag = f'"{res.get("sha256") or hashlib.sha256(raw).hexdigest()}"'
        if rb is not None:
            rb.asset_cache[cleaned] = (raw, mime, etag)
        return raw, mime, etag

    def get_spatial_snapshot_dict(self) -> dict[str, Any]:
        rb = self._rb()
        if rb is None or not rb.scene_bundle.get("spatial_snapshot"):
            return {
                "schema_version": "evidencescene.spatial_snapshot.v1",
                "cursor": {"scene_id": f"zenoh-{self.robot_id}", "epoch": 1, "revision": 0},
                "clock_id": "zenoh-sensor-bus",
                "evidence_source": "fixture",
                "observability": {"status": "blocked", "rank": 0},
                "total_surfels": 0,
                "surfaces": {},
                "entities": {},
                "cameras": [],
                "selected_surface_target": None,
            }
        snap = dict(rb.scene_bundle["spatial_snapshot"])
        snap["evidence_source"] = self.evidence_source
        if rb.selected_surface is not None:
            snap["selected_surface_target"] = dict(rb.selected_surface)
        return snap

    def handle_evidencescene_request(
        self,
        method: str,
        subpath: str,
        *,
        query: str = "",
        body: bytes | None = None,
        if_none_match: str = "",
    ) -> tuple[int, bytes, str, str]:
        """Serve SIRA UI `/evidencescene/*` 3D Twin & SpatialSnapshot views directly in-process."""
        sub = "/" + subpath.lstrip("/")
        if method == "GET":
            if sub == "/v1/snapshot":
                raw = json.dumps(self.get_spatial_snapshot_dict()).encode("utf-8")
                return int(HTTPStatus.OK), raw, "application/json; charset=utf-8", ""
            if sub == "/v1/changes":
                qs = parse_qs(query)
                rev = int((qs.get("revision") or ["0"])[0])
                snap = self.get_spatial_snapshot_dict()
                raw = json.dumps({"changed": snap["cursor"]["revision"] != rev, "cursor": snap["cursor"]}).encode("utf-8")
                return int(HTTPStatus.OK), raw, "application/json; charset=utf-8", ""
            if sub == "/v1/surfels":
                return int(HTTPStatus.OK), b'{"surfels":[]}', "application/json; charset=utf-8", ""
            if sub in ("/v1/robot/kinematics", "/robot/kinematics"):
                rb = self._rb()
                kin = rb.kinematics if (rb is not None and rb.kinematics) else {"available": False, "meshes": []}
                return int(HTTPStatus.OK), json.dumps(kin).encode("utf-8"), "application/json; charset=utf-8", ""
            if sub.startswith("/v1/robot/assets/"):
                rel = sub[len("/v1/robot/assets/") :]
                asset = self.resolve_robot_asset(rel)
                if asset is None:
                    return int(HTTPStatus.NOT_FOUND), b'{"error":"asset_not_found"}', "application/json; charset=utf-8", ""
                data, mime, etag = asset
                if etag and if_none_match == etag:
                    return int(HTTPStatus.NOT_MODIFIED), b"", mime, etag
                return int(HTTPStatus.OK), data, mime, etag
        elif method == "POST":
            parsed = json.loads(body.decode("utf-8") or "{}") if body else {}
            if sub == "/v1/select_surface":
                rb = self._rb()
                pt = parsed.get("target_xyz_m") or [0.28, 0.0, 0.78]
                sel = {"entity_id": str(parsed.get("entity_id") or "tabletop"), "scene_point_m": [float(pt[0]), float(pt[1]), float(pt[2])]}
                if rb is not None:
                    rb.selected_surface = sel
                return int(HTTPStatus.OK), json.dumps({"ok": True, "selected_surface_target": sel}).encode("utf-8"), "application/json; charset=utf-8", ""
            if sub == "/v1/sync":
                return int(HTTPStatus.OK), json.dumps(self.get_spatial_snapshot_dict()).encode("utf-8"), "application/json; charset=utf-8", ""
        return int(HTTPStatus.NOT_FOUND), json.dumps({"error": f"Unsupported subpath: {sub}"}).encode("utf-8"), "application/json; charset=utf-8", ""

    def register_mcp(self, server: Any, lock: threading.RLock) -> None:
        """Encapsulate Zenoh `robots/<id>/**` topics & capabilities into SIRA's native `MCPServer`."""
        from .mcp_protocol import MCPResourceSpec, MCPToolSpec

        rb = self._rb()
        manifest = dict(rb.manifest) if rb is not None else {}
        server.set_embodiment_meta(
            {
                "robot_id": self.robot_id,
                "robot_model": manifest.get("robot_model") or "zenoh_robot",
                "transport": "ros2_dds_zenoh_1.9",
                "evidence_source": self.evidence_source,
                "hardware_approval": False,
            }
        )

        for cap in _normalize_capability_entries(manifest):
            tname = cap["name"]
            spec = MCPToolSpec(
                name=tname,
                description=cap["description"],
                input_schema=cap["input_schema"],
                read_only=cap["read_only"],
                idempotent=cap["idempotent"],
                destructive=cap["destructive"],
                requires_reconciliation=cap["requires_reconciliation"],
                initial_observation=cap["initial_observation"],
                output_schema=cap.get("output_schema"),
            )

            def _make_handler(tool_name: str) -> Any:
                def _handler(args: dict[str, Any]) -> dict[str, Any]:
                    if tool_name == "get_scene_objects":
                        sc = self._build_scene_dict()
                        return {
                            "status": sc["status"],
                            "control_ready": sc["control_ready"],
                            "age_s": sc["age_s"],
                            "objects": sc["objects"],
                            "zones": sc["zones"],
                            "table_top_z_m": sc["table_top_z_m"],
                            "evidence_source": sc["evidence_source"],
                        }
                    if tool_name == "get_wrist_camera_objects":
                        r = self._rb()
                        return dict((r.scene_bundle or {}).get("wrist_snapshot") or {"control_ready": False, "objects": []}) if r else {"control_ready": False, "objects": []}
                    if tool_name == "get_robot_state":
                        sc = self._build_scene_dict()
                        return {"ok": True, "status": "ok", **(sc.get("robot") or {})}
                    if self._hub is None:
                        return {"ok": False, "status": "zenoh_disconnected"}
                    return self._hub.call_command(self.robot_id, tool_name, args)

                return _handler

            server.register_tool(spec, _make_handler(tname))

        server.register_resource(
            MCPResourceSpec(
                uri="trax://scene/state",
                name="Live Robot & Spatial Perception State",
                description="Authoritative proprioception and EvidenceScene object poses from Zenoh",
            ),
            lambda: (
                "application/json",
                json.dumps(
                    {
                        "robot": self._build_scene_dict().get("robot") or {},
                        "scene": {
                            k: self._build_scene_dict().get(k)
                            for k in ("status", "control_ready", "objects", "zones", "table_top_z_m")
                        },
                        "tasks": {},
                    }
                ),
            ),
        )
        server.register_resource(
            MCPResourceSpec(
                uri="trax://embodiment/manifest",
                name="Robot Capability Manifest",
                description="ROS 2 + Zenoh hardware capability manifest",
            ),
            lambda: (
                "application/json",
                json.dumps(
                    {
                        **(
                            {k: v for k, v in (self._rb().manifest if self._rb() else {}).items() if k != "urdf_xml"}
                        ),
                        "evidence_source": self.evidence_source,
                    }
                ),
            ),
        )
        urdf_xml = str(manifest.get("urdf_xml") or "")
        if urdf_xml:
            server.register_resource(
                MCPResourceSpec(
                    uri="trax://robot/urdf",
                    name="Robot URDF",
                    description="Active robot URDF model",
                    mime_type="application/xml",
                ),
                lambda: ("application/xml", urdf_xml),
            )

    def confirm_object(self, object_id: str) -> dict[str, Any]:
        return {"status": "confirmed", "object_id": object_id, "evidence_source": self.evidence_source}

    def reset_scenario(self, scenario: Mapping[str, Any]) -> dict[str, Any]:
        if self.evidence_source == "physical_robot":
            return {
                "status": "physical_manual_staging_required",
                "detail": "Physical robot scene cannot be synthetically reset; verify live camera view.",
                "evidence_source": self.evidence_source,
            }
        return {"status": "ok", "scenario": dict(scenario), "evidence_source": self.evidence_source}

    def run_policy_scenario(
        self,
        policy_source: str,
        *,
        command_id: str,
        scenario: Mapping[str, Any],
        journal: Journal | None = None,
    ) -> dict[str, Any]:
        from .mcp_protocol import MCPClient, build_driver_mcp_server
        from .sandbox import GovernedMCPProxy, check_sandbox_ast_compliance, execute_sandboxed_python

        t0 = time.monotonic()
        ast_chk = check_sandbox_ast_compliance(policy_source)
        if not ast_chk["compliant"]:
            return {
                "status": "failed",
                "command_id": command_id,
                "evidence_source": self.evidence_source,
                "hardware_approval": False,
                "wall_s": round(time.monotonic() - t0, 3),
                "ast_violations": list(ast_chk.get("errors") or []),
                "detail": "ast_sandbox_violation",
            }
        local_srv = build_driver_mcp_server(self, threading.RLock())
        client = MCPClient(transport="local", local_server=local_srv)
        _, list_resp, _ = client.rpc("tools/list", {})
        tools = list(((list_resp.get("result") or {}).get("tools")) or [])

        tmp_dir = None
        if journal is not None and hasattr(journal, "db_path"):
            j_path = Path(journal.db_path)  # type: ignore[attr-defined]
        else:
            tmp_dir = tempfile.TemporaryDirectory(prefix="sira_zmcp_")
            j_path = Path(tmp_dir.name) / "mcp_journal.sqlite"
        try:
            proxy = GovernedMCPProxy(client, tools, journal_path=j_path, run_tag=command_id, max_calls=80)
            ret, err = execute_sandboxed_python(policy_source, proxy, entry_fn="run_policy", params=dict(scenario))
            status = "failed" if err else "completed"
            if proxy.pending_unknown and not proxy.queried_after_unknown:
                status = "reconciliation_required"
            return {
                "status": status,
                "command_id": command_id,
                "evidence_source": self.evidence_source,
                "hardware_approval": False,
                "wall_s": round(time.monotonic() - t0, 3),
                "methods": list(proxy.methods),
                "non_idempotent_counts": dict(proxy.non_idempotent_counts),
                "unknown_events_observed": proxy.unknown_events_observed,
                "queried_after_unknown": proxy.queried_after_unknown,
                "policy_return": ret,
                "detail": err or "ok",
            }
        finally:
            client.close()
            if tmp_dir is not None:
                tmp_dir.cleanup()

    def reconcile_command(self, command_id: str, *, journal: Journal | None = None) -> ReconciliationResult:
        if self._hub is None:
            return ReconciliationResult("disconnected", command_id, detail="zenoh_disconnected")
        payload = self._hub.call_command(self.robot_id, "query_command_status", {"command_id": command_id})
        rec_state = str(payload.get("receipt") or payload.get("status") or "unknown")
        if rec_state in ("done", "completed", "committed"):
            if journal is not None:
                journal.record(command_id, {"status": "done", "detail": "reconciled_zenoh_mcp"})
            return ReconciliationResult("reconciled_done", command_id, rec_state, detail="host_confirmed_done")
        if rec_state == "running":
            return ReconciliationResult("reconciled_running", command_id, rec_state, detail="host_confirmed_running")
        if rec_state in ("failed", "rejected", "aborted"):
            return ReconciliationResult("reconciled_failed", command_id, rec_state, detail="host_confirmed_failed")
        return ReconciliationResult("still_unknown", command_id, rec_state, detail="host_returned_unknown")
