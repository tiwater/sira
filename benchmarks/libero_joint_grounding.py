"""Joint visual grounding of plural transport instructions through native LIBERO and SIRA."""

import argparse
import hashlib
import json
import tempfile
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.libero_rgbd_pilot import LiberoHost
from sira.backends import invoke_backend
from sira.mcp_protocol import MCPClient, MCPToolSpec
from sira.sandbox import (
    GovernedMCPProxy,
    check_mcp_policy_ast,
    execute_sandboxed_python,
)
from sira.visual_binding import StationaryTargetBindings

TRANSPORT_PREFIX = """def run_policy(mcp, params):
    placements = []
    plan = mcp.targets(completed=placements)
    if not plan["ok"]:
        return {"reason":"joint_grounding_unavailable","released":placements}
    count = len(plan["sources"])
    for index in range(count):
        if index:
            plan = mcp.targets(completed=placements)
        if not plan["ok"] or not plan["sources"]:
            return {"reason":"remaining_targets_unresolved","released":placements}
        source = plan["sources"][0]
        point = source["xyz"]
        goal = plan["destination"]
        mcp.grip(value=-1)
        z = max(point[2], goal[2])+0.14
        for target in ([point[0],point[1],z],[point[0],point[1],point[2]-0.018]):
            reached = mcp.move(xyz=target,grip=-1)
            if not reached["ok"]:
                return {"reason":"source_approach_unconfirmed","released":placements}
        closed = mcp.grip(value=1)
        if closed["width"] < 0.004:
            return {"reason":"empty_closure","released":placements}
        for target in ([point[0],point[1],z],[goal[0],goal[1],z]):
            reached = mcp.move(xyz=target,grip=1)
            if not reached["ok"]:
                return {"reason":"transport_unconfirmed","released":placements}
        if mcp.state()["width"] < 0.004:
            return {"reason":"closed_jaws_after_transport","released":placements}
"""

POLICY = (
    TRANSPORT_PREFIX
    + """        mcp.grip(value=-1)
        placements.append(source["label"])
    return {"reason":"releases_commanded","released":placements}
"""
)


def observed_release_policy(*, wait_after_each):
    # Between transports the next live target observation follows measured opening.
    # At episode end the simulator otherwise freezes the released object in motion.
    call = (
        "mcp.release_and_observe()"
        if wait_after_each
        else "mcp.release_and_observe(final=(index + 1 == count))"
    )
    expected = (
        '"settled"'
        if wait_after_each
        else '("settled" if index + 1 == count else "opened")'
    )
    return (
        TRANSPORT_PREFIX
        + f"""        observed = {call}
        if observed["status"] == "terminal":
            return {{"reason":"native_terminal","previously_released":placements}}
        if observed["status"] != {expected}:
            return {{"reason":"release_outcome_unresolved","previously_released":placements}}
        placements.append(source["label"])
    return {{"reason":"release_motion_settled","released":placements}}
"""
    )


OBSERVED_RELEASE_POLICY = observed_release_policy(wait_after_each=True)
FINAL_RELEASE_POLICY = observed_release_policy(wait_after_each=False)


VERIFIED_POLICY = """def run_policy(mcp, params):
    placements = []
    plan = mcp.targets(completed=placements)
    if not plan["ok"]:
        return {"reason":"joint_grounding_unavailable","released":placements}
    count = len(plan["sources"])
    retried = []
    for index in range(count * 2):
        if len(placements) == count:
            break
        if index:
            plan = mcp.targets(completed=placements)
        if not plan["ok"] or not plan["sources"]:
            return {"reason":"remaining_targets_unresolved","released":placements}
        source = plan["sources"][0]
        point = source["xyz"]
        goal = plan["destination"]
        mcp.grip(value=-1)
        z = max(point[2], goal[2])+0.14
        for target in ([point[0],point[1],z],[point[0],point[1],point[2]-0.018]):
            reached = mcp.move(xyz=target,grip=-1)
            if not reached["ok"]:
                return {"reason":"source_approach_unconfirmed","released":placements}
        closed = mcp.grip(value=1)
        if closed["width"] < 0.004:
            return {"reason":"empty_closure","released":placements}
        for target in ([point[0],point[1],z],[goal[0],goal[1],z]):
            reached = mcp.move(xyz=target,grip=1)
            if not reached["ok"]:
                return {"reason":"transport_unconfirmed","released":placements}
        if mcp.state()["width"] < 0.004:
            return {"reason":"closed_jaws_after_transport","released":placements}
        mcp.grip(value=-1)
        verdict = mcp.verify(label=source["label"])
        if verdict["status"] == "terminal":
            return {"reason":"native_terminal","visually_placed":placements}
        if verdict["status"] == "inside":
            placements.append(source["label"])
        elif verdict["status"] == "outside" and verdict["jaws_open"] and source["label"] not in retried:
            retried.append(source["label"])
        else:
            return {"reason":"placement_unconfirmed","visually_placed":placements}
    return {"reason":"visual_checks_finished","visually_placed":placements}
"""


def target_prompt(instruction, completed):
    return (
        "You are the perception owner of a simulated robot. The attached current camera frame is the ONLY scene evidence. "
        "From the public instruction identify the requested source objects and their common receptacle. "
        "Interpret product identity using visible branding, shape and label; packaging type is not provided. "
        "Return original requested object names (avoid adding a packaging type). Assign jointly so two requested "
        "items never use the same visible object. For each remaining target pick one pixel on the actual upper exposed "
        "surface, centered between prospective gripper jaws. For the destination select visible free interior for "
        "a drop away from the rim. Only return observed points. If any required item has no distinct candidate "
        "or the destination is occluded, answer null. Use normalized 0..1000 image coordinates, top left origin. "
        'JSON only as {"sources":[{"label":"...","point":[u,v]}],"destination":[u,v]} or null. '
        "Give no robot actions. "
        + "Instruction: "
        + instruction
        + "\nAlready commanded releases for "
        + json.dumps(completed)
    )


class JointHost(LiberoHost):
    independent = False
    postcheck = False

    @staticmethod
    def perceive(image, prompt, reference=None, wrist=None):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "frame.png"
            image.resize((768, 768), Image.Resampling.NEAREST).save(path)
            inputs = [path]
            if wrist is not None:
                wrist_path = Path(td) / "wrist.png"
                wrist.resize((768, 768), Image.Resampling.NEAREST).save(wrist_path)
                inputs.append(wrist_path)
            if reference is not None:
                inputs.append(reference)
            response = invoke_backend(
                "codex_cli",
                prompt,
                90,
                model="gpt-6.2-astra",
                reasoning_effort="medium",
                images=tuple(inputs),
            )
        raw = (
            response["raw_output"]
            .strip()
            .removeprefix("```json")
            .removesuffix("```")
            .strip()
        )
        return json.loads(raw)

    def separate_targets(self, image, completed):
        instruction = self.obs["instruction"].strip().lower().strip(".")
        if not instruction.startswith("put both ") or " in " not in instruction:
            return None
        objects, destination = instruction[len("put both ") :].rsplit(" in ", 1)
        labels = [
            label.strip().removeprefix("the ") for label in objects.split(" and ")
        ]
        if len(labels) != 2:
            return None

        def point(label, use):
            prompt = (
                "Use only the visible simulator image. Locate "
                + json.dumps(label)
                + " and return "
                + use
                + ". Do not assume packaging or guess hidden positions. "
                "Reply only JSON [u,v] on a normalized 0..1000 coordinate grid, top-left origin, "
                "or null if missing or ambiguous. No actions."
            )
            return self.perceive(image, prompt)

        sources = []
        for label in labels:
            if label in completed:
                continue
            pixel = point(
                label,
                "one pixel on its exposed upper surface, centered between prospective gripper jaws",
            )
            if pixel is None:
                return None
            sources.append({"label": label, "point": pixel})
        goal = point(
            destination.removeprefix("the "),
            "a visible free interior pixel away from the rim",
        )
        return {"sources": sources, "destination": goal} if goal is not None else None

    def ground_packet(self, image, completed):
        if self.independent:
            return self.separate_targets(image, completed)
        return self.perceive(image, target_prompt(self.obs["instruction"], completed))

    def targets(self, completed):
        from services.libero_pro.tools import pixel_to_world

        camera = "agentview"
        image = Image.fromarray(self.obs[camera])
        self.before = image.copy()
        packet = self.ground_packet(image, completed)
        self.detections.append(
            {
                "step": self.sim.step_id,
                "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                **(
                    {
                        "wrist_sha256": hashlib.sha256(
                            self.obs[self.wrist_camera].tobytes()
                        ).hexdigest()
                    }
                    if getattr(self, "wrist_enabled", False)
                    else {}
                ),
                "packet": packet,
            }
        )
        if (
            not packet
            or not isinstance(packet.get("sources"), list)
            or not packet["sources"]
        ):
            return {"ok": False}

        def position(pixel, camera):
            if camera not in self.obs["camera_intrinsics"]:
                return None
            normalized = normalized_point(pixel)
            if normalized is None:
                return None
            height, width = self.obs[camera].shape[:2]
            u, v = normalized * [width - 1, height - 1] / 1000
            pos = pixel_to_world(
                self.obs[camera + "_depth_m"],
                self.obs["camera_intrinsics"][camera],
                self.obs["camera_poses"][camera],
                u,
                v,
            )
            return pos.get("position_m") if pos["valid"] else None

        goal = position(
            packet.get("destination"), packet.get("destination_camera", camera)
        )
        sources = []
        for row in packet["sources"]:
            label = row.get("label")
            if not isinstance(label, str) or not label.strip() or label in completed:
                return {"ok": False}
            xyz = position(row.get("point"), row.get("camera", camera))
            if xyz is None or any(
                np.linalg.norm(np.subtract(a["xyz"], xyz)) < 0.025 for a in sources
            ):
                return {"ok": False}
            sources.append({"label": label, "xyz": xyz})
        return {"ok": goal is not None, "sources": sources, "destination": goal}

    def verify(self, label):
        if self.ended:
            return {"status": "terminal"}
        after = Image.fromarray(self.obs["agentview"])
        before = self.before
        with tempfile.TemporaryDirectory() as td:
            images = []
            for name, frame in (("before", before), ("after", after)):
                img = Path(td) / (name + ".png")
                frame.resize((768, 768), Image.Resampling.NEAREST).save(img)
                images.append(img)
            prompt = (
                "You own visual observations of a simulator. Images are chronological, before transport and after release. "
                "Given the original instruction, verify whether the specified object is now visibly inside the specified "
                "receptacle. Respond inside only for a positively identifiable object supported inside the receptacle. "
                "Respond outside only if you can affirmatively identify it currently outside. If occluded, identification "
                "is uncertain, or depth ordering is ambiguous, return unknown. Ignore command intent. "
                "Reply only JSON with status inside, outside or unknown and one short visible evidence string. "
                "Instruction: " + self.obs["instruction"] + "\nObject: " + str(label)
            )
            res = invoke_backend(
                "codex_cli",
                prompt,
                90,
                model="gpt-6.2-astra",
                reasoning_effort="medium",
                images=tuple(images),
            )
        verdict = json.loads(
            res["raw_output"]
            .strip()
            .removeprefix("```json")
            .removesuffix("```")
            .strip()
        )
        status = verdict["status"]
        if status not in ("inside", "outside", "unknown"):
            raise ValueError("Invalid visual check status")
        self.detections.append(
            {"step": self.sim.step_id, "label": label, "visual_check": verdict}
        )
        return {"status": status, "jaws_open": self.state()["width"] > 0.055}

    def server(self):
        server = super().server()
        schema = {
            "type": "object",
            "properties": {"completed": {"type": "array"}},
            "required": ["completed"],
        }
        server.register_tool(
            MCPToolSpec(
                "targets",
                "Jointly ground the requested visible objects and common destination",
                schema,
                read_only=True,
                idempotent=True,
            ),
            lambda args: self.targets(args["completed"]),
        )
        if self.postcheck:
            spec = MCPToolSpec(
                "verify",
                "Compare the observed object before and after release",
                {
                    "type": "object",
                    "properties": {"label": {"type": "string"}},
                    "required": ["label"],
                },
                read_only=True,
                idempotent=True,
            )
            server.register_tool(spec, lambda args: self.verify(args["label"]))
        return server


def normalized_point(value):
    try:
        a = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if a.shape != (2,) or not np.isfinite(a).all() or (a < 0).any() or (a > 1000).any():
        return None
    return a


def fixed_view_quiet(before, after, camera):
    """Test registered surface observations; quietness does not establish containment."""
    if any(
        before[k][camera] != after[k][camera]
        for k in ("camera_intrinsics", "camera_poses")
    ):
        return None
    rgb0, rgb1 = before[camera], after[camera]
    z0, z1 = before[camera + "_depth_m"], after[camera + "_depth_m"]
    if rgb0.shape != rgb1.shape or z0.shape != z1.shape or z0.shape != rgb0.shape[:2]:
        return None
    valid0, valid1 = np.isfinite(z0) & (z0 > 0), np.isfinite(z1) & (z1 > 0)
    if not valid0.all() or not valid1.all():
        return None
    changed = (np.abs(z1 - z0) > 0.002) | (
        np.max(np.abs(rgb1.astype(int) - rgb0), axis=2) > 2
    )
    return np.count_nonzero(changed) <= 1


class IdentityGroundedHost(JointHost):
    """Bind observed sources and positively reobserve pending targets after actions."""

    wrist_enabled = False
    fixed_camera = "agentview"
    wrist_camera = "robot0_eye_in_hand"

    def __init__(self, sim, grounder, resolution, reference=None):
        super().__init__(sim, grounder, resolution)
        self.bindings = {}
        self.reference = reference
        self.issued = set()
        self.bound_step = None
        self.release_episode = None
        self.open_width = None

    def grip(self, value):
        self.release_episode = None
        state = super().grip(value)
        if value == -1:
            self.open_width = state["width"]
        elif self.open_width is not None and state["width"] < self.open_width - 0.002:
            self.release_episode = self.sim.episode_id
        return state

    def move(self, xyz, grip):
        # Only a measured, successful carry may be followed by a release.
        episode = self.release_episode
        self.release_episode = None
        result = super().move(xyz, grip)
        if grip == 1 and result.get("ok"):
            self.release_episode = episode
        return result

    def release_and_observe(self, final=True):
        if self.ended:
            return {"status": "terminal", "release_sent": False}
        if (
            self.release_episode is None
            or self.release_episode != self.sim.episode_id
            or self.open_width is None
            or self.open_width <= 0
        ):
            return {"status": "unarmed", "release_sent": False}
        # Consume intent before dispatch, including on transport failure.
        self.release_episode = None
        opened = super().grip(-1)
        receipt = {"release_sent": True, "observation_ticks": 0}
        if self.ended:
            return {**receipt, "status": "terminal"}
        if opened["width"] < 0.90 * self.open_width:
            return {**receipt, "status": "opening_unconfirmed"}
        if not final:
            return {**receipt, "status": "opened"}
        stable = 0
        start = self.sim.step_id
        for _ in range(8):
            previous = self.obs
            width = self.state()["width"]
            # Native physics pauses between RPCs. Maintain the existing open setpoint.
            self.step([0.0, 0.0, 0.0], -1, 5)
            receipt["observation_ticks"] = self.sim.step_id - start
            if self.ended:
                return {**receipt, "status": "terminal"}
            if self.state()["width"] < 0.90 * self.open_width:
                return {**receipt, "status": "opening_unconfirmed"}
            quiet = fixed_view_quiet(previous, self.obs, self.fixed_camera)
            if quiet is None:
                return {**receipt, "status": "observation_unavailable"}
            stable = (
                stable + 1
                if quiet and abs(self.state()["width"] - width) <= 0.002
                else 0
            )
            if stable >= 2:
                return {**receipt, "status": "settled"}
        return {**receipt, "status": "settling_unconfirmed"}

    def server(self):
        server = super().server()
        server.register_tool(
            MCPToolSpec(
                "release_and_observe",
                "Open once, measure the jaws and observe motion in the fixed camera during a bounded hold",
                {
                    "type": "object",
                    "properties": {"final": {"type": "boolean"}},
                    "additionalProperties": False,
                },
                read_only=False,
                idempotent=False,
            ),
            lambda args: self.release_and_observe(**args),
        )
        return server

    def observation(self, camera):
        view = (
            self.sim.episode_id,
            camera,
            json.dumps(
                [
                    self.obs["camera_poses"][camera],
                    self.obs["camera_intrinsics"][camera],
                ],
                sort_keys=True,
            ),
        )
        return (
            view,
            self.obs["step_id"],
            self.obs[camera],
            self.obs[camera + "_depth_m"],
        )

    def identify(self, image):
        if self.wrist_enabled:
            prompt = (
                "The first two images are simultaneous calibrated camera observations. Image 1 is agentview "
                "(fixed), image 2 is robot0_eye_in_hand (wrist). Only they show the current scene. "
                "Ground EVERY requested source once across both views. Select a visible upper-surface grasp point "
                "from agentview when identifiable there, otherwise from the wrist. Use the source name from the "
                "instruction. For the destination, choose a currently visible free interior point away from rim and "
                "other objects. Use normalized 0..1000 top-left coordinates in the NAMED image. Never transfer "
                "a pixel between views. If a required source or destination is hidden in both, return null. "
                'JSON only: {"sources":[{"label":"...","camera":"agentview or robot0_eye_in_hand","point":[u,v]}],'
                '"destination_camera":"agentview or robot0_eye_in_hand","destination":[u,v]}. '
            )
            if self.reference:
                prompt += "Image 3 is a labeled training appearance sheet. Use it for identity only. "
            return self.perceive(
                image,
                prompt + self.obs["instruction"],
                self.reference,
                wrist=Image.fromarray(self.obs[self.wrist_camera]),
            )
        prompt = target_prompt(self.obs["instruction"], [])
        if self.reference:
            prompt = prompt.replace(
                "The attached current camera frame is the ONLY scene evidence.",
                "Image 1 is the current camera frame and the only evidence of scene state. "
                "Image 2 contains labeled visual examples from earlier training demonstrations. "
                "Identify the requested objects by matching their observed appearance to the labeled examples. "
                "Coordinates apply only to image 1.",
            )
        return self.perceive(image, prompt, self.reference)

    def bind_packet(self, packet):
        if not isinstance(packet, dict) or not isinstance(packet.get("sources"), list):
            return False
        by_camera = {}
        labels = set()
        allowed = (
            (self.fixed_camera, self.wrist_camera)
            if self.wrist_enabled
            else (self.fixed_camera,)
        )
        for row in packet["sources"]:
            if not isinstance(row, dict):
                return False
            label = row.get("label")
            camera = row.get(
                "camera", None if self.wrist_enabled else self.fixed_camera
            )
            point = normalized_point(row.get("point"))
            if (
                not isinstance(label, str)
                or not label.strip()
                or label in labels
                or camera not in allowed
                or point is None
            ):
                return False
            h, w = self.obs[camera].shape[:2]
            pixel = tuple(np.rint(point * [w - 1, h - 1] / 1000).astype(int))
            by_camera.setdefault(camera, []).append((label, pixel))
            labels.add(label)
        if (
            not labels
            or packet.get(
                "destination_camera", None if self.wrist_enabled else self.fixed_camera
            )
            not in allowed
        ):
            return False
        bindings = {}
        for camera, rows in by_camera.items():
            anchor = StationaryTargetBindings()
            if not anchor.bind(*self.observation(camera), rows):
                return False
            bindings[camera] = anchor
        self.bindings = bindings
        self.bound_step = self.obs["step_id"]
        return True

    def ground_packet(self, image, completed):
        if not self.bindings:
            if completed:
                return None
            packet = self.identify(image)
            if not self.bind_packet(packet):
                self.detections.append(
                    {
                        "step": self.obs["step_id"],
                        "binding": "no_visual_correspondence"
                        if packet is None
                        else "unusable_observation",
                        "proposal": packet,
                    }
                )
                return None
            # Observe the wrist-only target first while its producing camera is still in position.
            if self.wrist_enabled:
                packet["sources"].sort(
                    key=lambda src: src["camera"] != self.wrist_camera
                )
            return packet

        progress = set(completed)
        labels = {
            label for anchor in self.bindings.values() for label in anchor.samples
        }
        if (
            len(progress) != len(completed)
            or not self.issued <= progress <= labels
            or (progress != self.issued and self.obs["step_id"] <= self.bound_step)
        ):
            return None
        self.issued, self.bound_step = progress, self.obs["step_id"]
        sources = []
        for camera, anchor in self.bindings.items():
            if anchor.samples.keys() <= progress:
                continue
            points, reason = anchor.observe(
                *self.observation(camera), list(anchor.samples.keys() & progress)
            )
            self.detections.append(
                {
                    "step": self.bound_step,
                    "camera": camera,
                    "binding": reason or "pending_targets_reobserved",
                    "issued": list(completed),
                }
            )
            if not points:
                return None
            h, w = self.obs[camera].shape[:2]
            for label, pixel in points.items():
                sources.append(
                    {
                        "label": label,
                        "point": (np.asarray(pixel) * 1000 / [w - 1, h - 1]).tolist(),
                        "camera": camera,
                    }
                )
        if not sources:
            return None
        goal = self.perceive(
            image,
            "Use only this current camera frame. From the instruction locate a visibly free interior "
            "point in the common destination receptacle, away from its rim and occupied space. "
            "Return JSON [u,v] in normalized 0..1000 image coordinates, origin top left, "
            "or null if the free interior cannot be seen. Give no robot actions. Instruction: "
            + self.obs["instruction"],
        )
        return {"sources": sources, "destination": goal}


def reference_sheet(directory):
    manifest = json.loads((directory / "references.json").read_text())
    sheet = directory / "references.png"
    if (
        manifest["evidence_source"] != "recorded_training_data"
        or hashlib.sha256(sheet.read_bytes()).hexdigest() != manifest["sheet_sha256"]
    ):
        raise ValueError("Reference sheet does not match the training manifest")
    return sheet


def main(argv=None, *, bound_owner=IdentityGroundedHost, observe_end=None):
    from services.libero_pro.process import LiberoProProcess

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--independent", action="store_true")
    p.add_argument("--replication", action="store_true")
    p.add_argument("--check-panel", choices=("verified", "original"))
    p.add_argument(
        "--wrist-view",
        action="store_true",
        help="Allow grounded points in either calibrated RGB-D view",
    )
    p.add_argument("--layouts", nargs="+", type=int, help="Run a specified swap panel")
    p.add_argument(
        "--tasks", nargs="+", default=["libero_10_0", "libero_10_1", "libero_10_7"]
    )
    p.add_argument(
        "--unbound",
        action="store_true",
        help="Reproduce the historical per-view grounding baseline",
    )
    p.add_argument(
        "--identity-references",
        type=Path,
        help="Optional training exemplars for initial identification",
    )
    p.add_argument(
        "--release",
        choices=("command", "observed", "final"),
        help="Bound owners observe final motion by default. 'observed' waits after every release.",
    )
    a = p.parse_args(argv)
    if (a.identity_references or a.wrist_view) and (a.unbound or a.independent):
        p.error("Training exemplars require the identity-bound perception owner")
    reference = (
        reference_sheet(a.identity_references) if a.identity_references else None
    )
    historical = a.unbound or a.independent or a.check_panel
    release_mode = a.release or ("command" if historical else "final")
    if release_mode != "command" and historical:
        p.error(
            "Observed release requires the bound owner outside the historical check panel"
        )
    policy = {
        "command": VERIFIED_POLICY if a.check_panel == "verified" else POLICY,
        "observed": OBSERVED_RELEASE_POLICY,
        "final": FINAL_RELEASE_POLICY,
    }[release_mode]
    a.out.mkdir(parents=True, exist_ok=False)
    panel = [
        (0, "libero_10_0", (2, 3)),
        (2, "libero_10_0", (8, 9)),
        (2, "libero_10_1", (8, 9)),
    ]
    if a.replication:
        panel = [
            (2, task, range(10, 14))
            for task in ("libero_10_0", "libero_10_1", "libero_10_7")
        ]
    if a.check_panel:
        panel = [
            (2, task, (14, 15))
            for task in ("libero_10_0", "libero_10_1", "libero_10_7")
        ]
    if a.layouts is not None:
        panel = [(2, task, a.layouts) for task in a.tasks]
    for collection, task, layouts in panel:
        if a.independent and collection == 0:
            continue
        for layout in layouts:
            uid = uuid.uuid4().hex
            sim = LiberoProProcess(output_root=a.out / "native")
            row = {
                "task": task,
                "collection": collection,
                "layout": layout,
                "evidence_source": "simulator",
                "grounding": "individual"
                if a.independent
                else ("joint" if a.unbound else "bound"),
                "wrist_view": a.wrist_view,
                "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest()
                if reference
                else None,
                "policy_sha256": hashlib.sha256(policy.encode()).hexdigest(),
            }
            try:
                sim.start(
                    task=task,
                    collection=collection,
                    layout_id=layout,
                    run_id=uid,
                    sim_gpu="0",
                    include_depth=True,
                    episode_timeout_seconds=600,
                )
                if a.unbound or a.independent:
                    host = JointHost(sim, None, 256)
                else:
                    host = bound_owner(sim, None, 256, reference)
                    host.wrist_enabled = a.wrist_view
                host.postcheck = a.check_panel == "verified"
                host.independent = a.independent
                server = host.server()
                specs = server.list_tools_dicts()
                if not check_mcp_policy_ast(
                    policy, allowed_tools=[s["name"] for s in specs]
                )["compliant"]:
                    raise ValueError("Policy preflight failed")
                proxy = GovernedMCPProxy(
                    MCPClient(transport="local", local_server=server),
                    specs,
                    journal_path=a.out / "intents.sqlite3",
                    run_tag=uid,
                )
                result, error = execute_sandboxed_python(
                    policy, proxy, entry_fn="run_policy", params={}
                )
                if observe_end is not None:
                    observe_end(host, task, layout)
                sim.finish("policy_returned")
                row.update(
                    outcome=json.loads(
                        (sim.output_dir / "sim" / "evaluation_outcome.json").read_text()
                    ),
                    result=result,
                    error=error,
                    trace=proxy.trace,
                    detections=host.detections,
                    waypoints=host.waypoints,
                )
            except Exception as error:  # noqa: BLE001 -- retain failed episodes
                row["infrastructure_error"] = repr(error)
            finally:
                sim.stop()
            (a.out / f"{collection}-{task}-{layout}.json").write_text(
                json.dumps(row, indent=2, default=str) + "\n"
            )
            print(
                collection,
                task,
                layout,
                row.get("result"),
                row.get("infrastructure_error"),
                flush=True,
            )


if __name__ == "__main__":
    main()
