"""Freeze training joint targets and rank reset RGB for a VLA-free simulator baseline."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .eef_development import save_new


def descriptor(image):
    return np.asarray(image.convert("RGB").resize((64, 48), Image.Resampling.BOX), dtype=np.float32)


def rank(images, query):
    """Subtract the shared tabletop, then compare visible changes at three scales."""
    if len(images) < 2 or images.shape[1:] != query.shape or not np.isfinite(images).all() or not np.isfinite(query).all():
        raise ValueError("Expected at least two finite RGB references of matching dimensions")
    background = np.median(images, axis=0)
    differences = np.concatenate([images, query[None]]) - background
    scores = np.zeros(len(images))
    for scale in (1,2,4):
        n,h,w,c = differences.shape
        pooled = differences.reshape(n,h//scale,scale,w//scale,scale,c).mean(axis=(2,4))
        norm = np.linalg.norm(pooled.reshape(n,-1),axis=1)
        rows = pooled.reshape(n,-1) / np.maximum(norm[:,None], 1.)
        scores += np.square(rows[:-1] - rows[-1]).sum(axis=1)
    return scores / 3


def freeze(files, task, output):
    import h5py

    output.mkdir(exist_ok=False, parents=True)
    ids, images, rows = set(), [], []
    instruction = None
    for path in files:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in ids:
            continue
        with h5py.File(path) as data:
            text = data["instruction"][()].decode().strip()
            if instruction is not None and text != instruction:
                raise ValueError("Skill bank instructions differ")
            instruction = text
            actions = np.column_stack([data[f"action/{arm}_{field}"][:]
                for arm in ("left","right") for field in ("arm_joint_states","ee_joint_states")]).astype(np.float32)
            if (int(data["additional_info/frequency"][()]) != 25 or actions.shape[1] != 14
                    or len(actions) < 2 or not np.isfinite(actions).all()
                    or not np.all((actions[:,[6,13]]>=0)&(actions[:,[6,13]]<=1))):
                raise ValueError("Unsupported training skill")
            img = Image.open(io.BytesIO(bytes(data["vision/cam_head/colors"][0])))
            images.append(descriptor(img))
        artifact = output/(digest+".npz")
        with artifact.open("xb") as stream:
            np.savez_compressed(stream, actions=actions, task=task, instruction=text,
                                control_dt=.04, source_episode=digest, full_training_episode=True)
        ids.add(digest)
        rows.append(dict(file=artifact.name, training_sha256=digest, source=path.name,
                         artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest()))
    if len(rows) < 2:
        raise ValueError("Skill bank requires distinct training episodes")
    np.save(output/"descriptors.npy", np.stack(images),allow_pickle=False)
    save_new(output/"bank.json",dict(task=task,instruction=instruction,rows=rows,
             descriptors_sha256=hashlib.sha256((output/"descriptors.npy").read_bytes()).hexdigest()))


def select(bank, reset_rgb, mode):
    manifest = json.loads((bank/"bank.json").read_bytes())
    path = bank/"descriptors.npy"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["descriptors_sha256"]:
        raise ValueError("Training image bank digest differs")
    scores = rank(np.load(path, allow_pickle=False),descriptor(reset_rgb))
    if len(scores)!=len(manifest["rows"]) or mode not in ("first","nearest"):
        raise ValueError("Invalid selection mode or bank")
    i = 0 if mode == "first" else int(np.argmin(scores))
    row = manifest["rows"][i]
    path = bank/row["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["artifact_sha256"]:
        raise ValueError("Training policy digest differs")
    return path, dict(mode=mode,index=i,scores=scores.tolist(),training_sha256=row["training_sha256"],
                      bank_sha256=hashlib.sha256((bank/"bank.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("output",type=Path)
    parser.add_argument("files",nargs="+",type=Path)
    args=parser.parse_args()
    freeze(args.files,args.task,args.output)
