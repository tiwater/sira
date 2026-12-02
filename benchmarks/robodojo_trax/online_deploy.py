"""Simulator-only client. TRAX chooses a proposal; the native host executes it."""
import hashlib
import io
import json
import os
from pathlib import Path
import time
import uuid
from zipfile import ZipFile

import numpy as np
from PIL import Image

from trax.sandbox import check_sandbox_ast_compliance, execute_sandboxed_python
from trax.visual_planning import CAMERAS, CHANNELS, joint_vector, validate_decision


def request_review(mailbox, obs, current, proposals, step, previous):
    request = mailbox / "request.zip"
    pending = mailbox / "writing.zip"
    with ZipFile(pending, "w") as bundle:
        data = {"instruction": obs["instruction"], "reported_joints": current, "proposals": proposals,
                "previous_packet_sha256": previous, "request_id": uuid.uuid4().hex}
        bundle.writestr("input.json", json.dumps(data, allow_nan=False))
        for camera in CAMERAS:
            frame = np.asarray(obs["vision"][camera]["color"])
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("Expected a native RGB uint8 frame")
            rgb = io.BytesIO()
            Image.fromarray(frame).save(rgb, format="PNG")
            bundle.writestr(camera + ".png", rgb.getvalue())
    digest = hashlib.sha256(pending.read_bytes()).hexdigest()
    pending.replace(request)
    pointer = mailbox / "current.tmp"
    pointer.write_text(digest)
    pointer.replace(mailbox / "current")
    print("TRAX_REVIEW_REQUEST", step, digest, flush=True)
    deadline = time.monotonic() + 300
    path = mailbox / (digest + ".json")
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                reply = json.loads(path.read_bytes())
            except json.JSONDecodeError:
                time.sleep(0.25)
                continue
            if reply["packet_sha256"] != digest:
                raise ValueError("Online decision belongs to a different observation")
            compare_views = reply.get("compare_views", False)
            if compare_views and reply.get("previous_packet_sha256") != previous:
                raise ValueError("Online decision used a different preceding observation")
            return digest, validate_decision(reply["decision"], compare_views=compare_views)
        time.sleep(0.25)
    raise TimeoutError("No planning decision received for the current observation")


def eval_one_episode(TASK_ENV, model_client):
    mailbox = Path(os.environ["TRAX_REVIEW_MAILBOX"])
    mailbox.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("frozen_policy.py").read_text()
    if not check_sandbox_ast_compliance(source)["compliant"]:
        raise ValueError("Invalid joint limiter")
    model_client.call(func_name="reset")
    step = next_review = 0
    decisions = []
    mode = None
    counts = {"fresh": 0, "aggregate": 0}
    differing = 0
    while not TASK_ENV.is_episode_end():
        obs = TASK_ENV.get_obs()
        current = joint_vector({k: np.asarray(obs["state"][k]).tolist() for k in CHANNELS})
        model_client.call(func_name="update_obs", obs=obs)
        proposals = model_client.call(func_name="get_action")
        proposals = {k: joint_vector(proposals[k]) for k in counts}
        if step == next_review and len(decisions) < 12:
            prior = decisions[-1] if decisions else None
            previous = prior["packet_sha256"] if prior else None
            digest, choice = request_review(mailbox, obs, current, proposals, step, previous)
            mode = choice["mode"]
            next_review = step + choice["review_after"]
            if "observed_change" in choice:
                choice.update(previous_packet_sha256=previous, previous_next_check=prior["next_check"] if prior else None)
            decisions.append({"step": step, "packet_sha256": digest, **choice})
        result, error = execute_sandboxed_python(source, None, entry_fn="run_policy",
                                                 params={"measured": current, "proposal": proposals[mode]})
        if error:
            raise ValueError(error)
        checked = joint_vector(result)
        action = {k: np.asarray(v, dtype=np.float32) for k, v in checked.items()}
        TASK_ENV.take_action(action)
        counts[mode] += 1
        differing += int(any(not np.allclose(proposals["fresh"][k], proposals["aggregate"][k], rtol=0, atol=1e-6)
                             for k in CHANNELS))
        step += 1
    record = {"steps": step, "mode_steps": counts, "differing_proposals": differing, "reviews": decisions}
    tmp = mailbox / "finished.tmp"
    tmp.write_text(json.dumps(record) + "\n")
    tmp.replace(mailbox / "finished.json")
    print("TRAX_ONLINE_TRIAL " + json.dumps(record), flush=True)
