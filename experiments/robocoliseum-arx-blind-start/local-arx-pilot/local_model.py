"""Local, offline RGB-conditioned joint proposal baseline for the ARX simulator."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = """Act as a robot policy in simulation. Work toward the given instruction.
The three current images are head, passive left wrist, active right wrist. Only the right arm moves.
There are six numbered right joints in radians. Use the current measured angles, image changes, prior
proposals and reported TCP pose, when available. Aim at the handle, grasp, lift, align, and release when
supported, if the instruction asks for that. You have at most twelve decisions.
Return one JSON object with delta_rad (six signed joint increments, each between -0.30 and +0.30),
opening (absolute fraction, 1 fully open, 0 closed), and intent (a short description).
Choose a purposeful step toward the goal. Output JSON only."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    ).eval()
    (args.episode / "model-loaded").touch()
    history = []
    for turn in range(12):
        step = args.episode / f"turn-{turn:02}"
        while not (step / "ready").is_file():
            if (args.episode / "stop-model").exists():
                return
            time.sleep(0.10)
        current = json.loads((step / "observation.json").read_text())
        images = [Image.open(step / f"{k}.jpg").convert("RGB") for k in ("head", "hand_left", "hand_right")]
        request = PROMPT + "\nCurrent state: " + json.dumps(current) + "\nPast decisions and readbacks: " + json.dumps(history)
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": request}]
        text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        inputs = processor(text=[text], images=images, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        answer = processor.batch_decode(result[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        (step / "model-output.txt").write_text(answer)
        try:
            obj = json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip())
            if not isinstance(obj, dict):
                raise ValueError("expected JSON object")
            history.append({"joint_readback": current["right_arm"], "grip_readback": current["opening"],
                            "proposal": obj})
        except (ValueError, TypeError) as exc:
            obj = {"error": str(exc)}
        temp = step / "proposal.tmp"
        temp.write_text(json.dumps(obj))
        temp.rename(step / "proposal.json")
        if "error" in obj:
            return


if __name__ == "__main__":
    main()
