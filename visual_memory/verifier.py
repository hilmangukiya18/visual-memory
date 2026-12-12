"""Optional visual evidence checks through Ollama. No torch imports or training.

Use raw RGB images, never colored mask overlays. Judgments are fallible model
outputs; a 'same' answer is not proof of physical identity.
"""
import argparse
import base64
import io
import json
import math
import time
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageOps

from .core import asset, read_json, write_json


SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "category": {"type": "string", "enum": ["supported", "rejected", "uncertain"]},
        "identity": {"type": "string", "enum": ["same", "different", "uncertain", "not_assessed"]},
        "evidence": {"type": "string"},
        "unknowns": {"type": "string"},
    },
    "required": ["category", "identity", "evidence", "unknowns"],
}


def parse_judgment(text, needs_identity):
    """Do not trust a model-provided acceptance flag or numeric confidence."""
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != set(SCHEMA["required"]):
        raise ValueError("Unexpected verifier fields")
    for key, rule in SCHEMA["properties"].items():
        if not isinstance(value[key], str) or ("enum" in rule and value[key] not in rule["enum"]):
            raise ValueError(f"Invalid verifier field: {key}")
    if not value["evidence"].strip():
        raise ValueError("Missing visual evidence")
    if value["category"] == "rejected" or (needs_identity and value["identity"] == "different"):
        decision = "reject"
    elif value["category"] == "supported" and (not needs_identity or value["identity"] == "same"):
        decision = "accept"
    else:
        decision = "uncertain"
    return {**value, "decision": decision}


def checked_box(box, image):
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError("Invalid verifier box")
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(image.width, math.ceil(x2)), min(image.height, math.ceil(y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Empty verifier crop")
    return x1, y1, x2, y2


def evidence_row(image, box, title):
    """Full scene + padded crop, preserving RGB and aspect ratio."""
    x1, y1, x2, y2 = checked_box(box, image)
    row = Image.new("RGB", (984, 404), "white")
    draw = ImageDraw.Draw(row)
    draw.text((10, 8), title + " | left: marked scene; right: raw crop", fill="black")
    scene = image.copy()
    outline = ImageDraw.Draw(scene)
    outline.rectangle((x1, y1, x2 - 1, y2 - 1), outline="black", width=4)
    if x2 - x1 > 3 and y2 - y1 > 3:
        outline.rectangle((x1 + 1, y1 + 1, x2 - 2, y2 - 2), outline="white", width=1)
    scene = ImageOps.contain(scene, (640, 360))
    row.paste(scene, (10, 34))
    padding = max(8, round(max(x2 - x1, y2 - y1) * 0.15))
    crop = image.crop((max(0, x1-padding), max(0, y1-padding),
                       min(image.width, x2+padding), min(image.height, y2+padding)))
    crop = ImageOps.contain(crop, (320, 360))
    row.paste(crop, (656, 34))
    return row


class OllamaVerifier:
    def __init__(self, run, *, model="qwen2.5vl:7b", url="http://127.0.0.1:11435",
                 timeout=120, max_calls=128):
        if timeout <= 0 or max_calls < 1:
            raise ValueError("Verifier timeout and call budget must be positive")
        self.run = Path(run).resolve()
        self.model, self.url = model, url.rstrip("/")
        self.timeout, self.max_calls = timeout, max_calls
        self.calls = 0
        self.records = 0

    def check(self, *, frame, image, box, label, stage, reference=None):
        self.records += 1
        base = f"verification/{self.records:06d}"
        result = {"frame_id": frame["frame_id"], "stage": stage, "label": label,
                  "box": list(box), "model": self.model,
                  "reference": reference, "decision": "uncertain", "category": "uncertain",
                  "identity": "uncertain" if reference else "not_assessed",
                  "evidence": "", "unknowns": "", "audit_path": base + ".json"}
        started = time.monotonic()
        try:
            if self.calls >= self.max_calls:
                raise ValueError("Verifier call budget exhausted")
            rows = []
            if reference is not None:
                if reference["frame_id"] > frame["frame_id"]:
                    raise ValueError("A future frame cannot be an identity reference")
                with Image.open(asset(self.run, reference["image_path"])) as source:
                    rows.append(evidence_row(source.convert("RGB"), reference["box"],
                                             f"REFERENCE frame {reference['frame_id']}"))
            rows.append(evidence_row(image, box, f"CANDIDATE frame {frame['frame_id']}"))
            packet = Image.new("RGB", (984, 404 * len(rows)), "white")
            for number, row in enumerate(rows):
                packet.paste(row, (0, number * 404))
            asset(self.run, base + ".jpg").parent.mkdir(parents=True, exist_ok=True)
            packet.save(asset(self.run, base + ".jpg"), quality=95)
            result["evidence_image"] = base + ".jpg"
            buffer = io.BytesIO()
            packet.save(buffer, format="JPEG", quality=95)
            prompt = (
                "Inspect only the marked candidate and its raw crop. The detector proposes the category "
                + json.dumps(label) + ". Treat this as a hypothesis, not a fact. "
                "category=supported requires visible evidence of this object in the candidate region. "
                "Reject clear background, an occluder, printed decoration, or another category. "
                "Use uncertain for tiny, ambiguous, or largely hidden objects. "
                + ("Compare the reference and candidate. identity=same requires distinctive visible agreement, "
                   "not just a shared category or nearby position. Changed color, pattern, or shape may indicate "
                   "different; allow lighting/viewpoint changes, and use uncertain if evidence is insufficient. "
                   if reference else "No reference is provided: identity must be not_assessed. ")
                + "State short visual evidence and what remains unknown. Do not invent hidden actions, "
                "trajectories, causes, or current locations. Return only the requested JSON fields."
            )
            if stage == "new_detection" and reference is None:
                prompt = (
                    f"Does the marked box localize a visible {json.dumps(label)}? "
                    "Use the enlarged crop for appearance and the marked scene for box placement. "
                    "Set category=supported when the box fits the requested object and its visible features "
                    "support the type and any requested attributes. For a solid-colored ball, visible matching "
                    "color and round shape are sufficient even if texture is blurry or the object is small. "
                    "Set category=rejected when the box fits a different object, the background, or an object "
                    "with a clearly wrong requested color. A matching object elsewhere in the scene does not count. "
                    "Set category=uncertain when the box or visible features do not distinguish the requested object "
                    "from a plausible alternative. Set identity=not_assessed. Give one short evidence sentence, "
                    "state relevant unknowns, and return only the requested JSON fields."
                )
            result["prompt"] = prompt
            payload = {"model": self.model, "stream": False, "format": SCHEMA,
                       "messages": [{"role": "user", "content": prompt,
                                     "images": [base64.b64encode(buffer.getvalue()).decode("ascii")]}],
                       "options": {"temperature": 0, "num_predict": 300, "num_ctx": 4096},
                       "keep_alive": "5m"}
            request = Request(self.url + "/api/chat", data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            self.calls += 1
            with urlopen(request, timeout=self.timeout) as response:
                reply = json.load(response)
            raw = reply["message"]["content"]
            result["raw_response"] = raw
            if not reply.get("done") or reply.get("done_reason") == "length":
                raise ValueError("Incomplete verifier response")
            result.update(parse_judgment(raw, reference is not None))
        except (OSError, ValueError, KeyError, TypeError) as error:
            result["error"] = f"{type(error).__name__}: {error}"
            result["unknowns"] = "Verification could not be completed; do not update trusted memory."
        result["latency_seconds"] = round(time.monotonic() - started, 3)
        write_json(asset(self.run, base + ".json"), result)
        return result


def main():
    """Inspect any supplied detection box, including known false positives."""
    parser = argparse.ArgumentParser(description="Audit one proposed object crop using a VLM")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--box", type=float, nargs=4, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", default="qwen2.5vl:7b")
    parser.add_argument("--url", default="http://127.0.0.1:11435")
    args = parser.parse_args()
    run = args.run.resolve()
    frames = read_json(run / "manifest.json")["frames"]
    if not 0 <= args.frame < len(frames):
        parser.error("Frame outside manifest")
    verifier = OllamaVerifier(run, model=args.model, url=args.url)
    # Avoid replacing audits from an earlier processing run or standalone check.
    folder = run / "verification"
    existing = [int(p.stem) for p in folder.glob("*.json") if p.stem.isdigit()]
    verifier.records = max(existing, default=0)
    frame = frames[args.frame]
    with Image.open(asset(run, frame["image_path"])) as source:
        result = verifier.check(frame=frame, image=source.convert("RGB"), box=args.box,
                                label=args.label, stage="standalone_category_audit")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
