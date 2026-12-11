"""Select an unchanged demonstrated skill using an initial head-camera observation.

Development-only perception adapter. The frozen detector proposes image boxes.
TRAX ranks compatible skills; the native EEF host owns actuation and receipts.
No object poses, rewards, layout IDs, or executed trial results enter selection.
"""
from __future__ import annotations

import hashlib
import json
from math import dist, hypot, sqrt
from pathlib import Path

from .eef_replay import WaypointSkill


class LocalDetector:
    def __init__(self, directory, *, threads=4):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        torch.set_num_threads(threads)
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(directory, local_files_only=True).eval()

    def __call__(self, rgb, labels):
        import torch

        text = ". ".join(sorted(set(labels))) + "."
        inputs = self.processor(images=rgb, text=text, return_tensors="pt",
                                size={"shortest_edge": rgb.height, "longest_edge": rgb.width})
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, target_sizes=[rgb.size[::-1]], threshold=.25, text_threshold=.25)[0]
        return [dict(label=label, score=float(score), box=box.tolist())
                for box, label, score in zip(result["boxes"], result["text_labels"], result["scores"])]


def center(box):
    x1, y1, x2, y2 = box
    return [(x1+x2)/2, (y1+y2)/2]


def extent(box):
    x1, y1, x2, y2 = box
    return hypot(x2-x1, y2-y1)


def rank_skills(skills, detections):
    """Prefer the source grasp and destination pair requiring the smallest displacement."""
    ranked = []
    for skill in skills:
        destinations = [d for d in detections if d["label"] == skill["destination_label"]]
        if not destinations:
            continue
        destination = max(destinations, key=lambda d: d["score"])
        destination_shift = dist(center(destination["box"]), skill["destination_pixel"])
        source_extent = extent(skill["source_box"])
        for obj in detections:
            if obj["label"] != skill["object_label"]:
                continue
            if not .5 * source_extent <= extent(obj["box"]) <= 2 * source_extent:
                continue
            grasp_shift = dist(center(obj["box"]), skill["grasp_pixel"])
            rms = sqrt((grasp_shift**2 + destination_shift**2)/2)
            ranked.append(dict(skill=skill["file"], rms_displacement_px=rms, grasp_shift_px=grasp_shift,
                               destination_shift_px=destination_shift, object_detection=obj,
                               destination_detection=destination))
    return sorted(ranked, key=lambda r: (r["rms_displacement_px"], r["skill"]))


class SceneSelectedSkill:
    def __init__(self, manifest_path, detector):
        self.manifest = json.loads(manifest_path.read_bytes())
        self.directory = manifest_path.parent
        self.digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        self.detector = detector
        self.skill = None
        self.selection = None
        self.calls = 0

    def __call__(self, packet, *, previous, head_axes):
        from PIL import Image

        if self.selection is None:
            if previous is not None or packet["step_id"] != 0:
                raise ValueError("Scene retrieval requires a fresh initial observation")
            if (packet["task"], packet["instruction"].strip()) != (
                    self.manifest["task"], self.manifest["instruction"].strip()):
                raise ValueError("Task or instruction does not match the frozen library")
            head, = [item["path"] for item in packet["images"] if item["camera"] == "cam_high"]
            skills = self.manifest["skills"]
            labels = {s[k] for s in skills for k in ("object_label", "destination_label")}
            with Image.open(head) as image:
                if list(image.size) != self.manifest["image_size"]:
                    raise ValueError("Camera image dimensions differ from skill references")
                proposals = self.detector(image.convert("RGB"), labels)
            ranked = rank_skills(skills, proposals)
            self.selection = dict(detections=proposals, candidates=ranked, selected=None)
            if ranked:
                name = ranked[0]["skill"]
                spec, = [s for s in skills if s["file"] == name]
                path = (self.directory / name).resolve()
                if not path.is_relative_to(self.directory.resolve()):
                    raise ValueError("Skill path outside the bank")
                self.skill = WaypointSkill(path)
                if self.skill.digest != spec["sha256"]:
                    raise ValueError("Selected frozen skill digest differs")
                self.selection["selected"] = name
        if self.skill is None:
            return dict(request_id=packet["request_id"], draft=dict(abstain=True,
                        reason="No visual match for the grasp and destination in the frozen library"),
                        response=None, origin="frozen_skill", skill_sha256=self.digest,
                        recovery_calls=0, scene_selection=self.selection)
        result = self.skill(packet, previous=previous, head_axes=head_axes)
        return dict(result, skill_sha256=self.digest, selected_skill_sha256=self.skill.digest,
                    **({"scene_selection": self.selection} if previous is None else {}))
