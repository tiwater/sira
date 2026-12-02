"""Development-only identity check for competing shape-verified pickup proposals."""

import math

import numpy as np
from PIL import Image


def supported_crops(logits, target):
    """Require a tenfold target odds margin and proximity to the training response."""
    values = np.asarray(logits, dtype=float)
    if (values.ndim != 2 or min(values.shape) < 2 or
            not 0 <= target < values.shape[1] or not np.isfinite(values).all()):
        raise ValueError("Invalid crop comparison")
    target_values = values[:, target]
    others = np.delete(values, target, axis=1).max(axis=1)
    margin = math.log(10)
    if target_values[0] - others[0] < margin:
        return []
    accepted = ((target_values[1:] - others[1:] >= margin) &
                (target_values[1:] >= target_values[0] - margin))
    return np.flatnonzero(accepted).tolist()


def compare(directory, skill, rgb, boxes):
    import torch
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True).eval()
    labels = skill["labels"].tolist()
    source = Image.fromarray(skill["source_bgr"][:, :, ::-1])
    images = [source.crop(tuple(skill["source_box"]))] + [rgb.crop(tuple(b)) for b in boxes]
    inputs = processor(text=[f"a photo of a {label}." for label in labels],
                       images=images, padding="max_length", return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits_per_image.tolist()
    return dict(model=directory.name, boxes=boxes, labels=labels, logits=logits,
                supported=supported_crops(logits, labels.index(str(skill["label"]))))
