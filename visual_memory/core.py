"""Portable, causal retrieval. No model or GPU imports are needed here."""
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def asset(root, relative):
    """Resolve portable result assets without permitting paths outside the run."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Asset path escapes the result directory")
    return path


def iou(a, b):
    if a is None or b is None:
        return 0.0
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


def clip_box(box, width, height):
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("Invalid bounding box")
    x1, y1 = max(0, min(width, box[0])), max(0, min(height, box[1]))
    x2, y2 = max(0, min(width, box[2])), max(0, min(height, box[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def location(box, width, height):
    """Only image-relative descriptions; never infer desks or real-world position."""
    x, y = (box[0] + box[2]) / (2 * width), (box[1] + box[3]) / (2 * height)
    horizontal = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"
    vertical = "upper" if y < 1 / 3 else "lower" if y > 2 / 3 else "middle"
    return f"{vertical} {horizontal} of the image"


def retrieve(memory, label, *, frame_id=None, seconds=None, track_id=None):
    if memory.get("status") != "complete":
        raise ValueError("This processing run is not complete")
    frames = memory["frames"]
    if not frames:
        raise ValueError("No processed frames")
    if frame_id is not None and seconds is not None:
        raise ValueError("Choose a frame or a timestamp, not both")
    if seconds is not None:
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Query time must be finite and nonnegative")
        if frames[-1]["time_seconds"] is None:
            raise ValueError("This image sequence has no verified timestamps; query by frame")
        if seconds > memory["processed_through_seconds"] + 1e-6:
            raise ValueError("Query exceeds the processed video segment")
        eligible = [f for f in frames if f["time_seconds"] <= seconds + 1e-8]
    else:
        cutoff = frames[-1]["frame_id"] if frame_id is None else frame_id
        if cutoff < 0 or cutoff > frames[-1]["frame_id"]:
            raise ValueError("Query frame is outside the processed segment")
        eligible = [f for f in frames if f["frame_id"] <= cutoff]
    label = label.strip().casefold()
    requested = {s.casefold() for s in memory["requested_objects"]}
    base = {"label": label, "query_frame": eligible[-1]["frame_id"] if eligible else None,
            "processed_through_seconds": memory["processed_through_seconds"],
            "scope": "Latest accepted tracked observation; current real-world location is unknown."}
    if label not in requested:
        return {**base, "status": "not_processed", "choices": memory["requested_objects"]}
    cutoff = eligible[-1]["frame_id"] if eligible else -1
    targets = [t for t in memory["targets"] if t["label"].casefold() == label and t["initialized_frame"] <= cutoff]
    if track_id is not None:
        targets = [t for t in targets if str(t["track_id"]) == str(track_id)]
    if not targets:
        return {**base, "status": "not_seen"}
    if len(targets) > 1:
        return {**base, "status": "ambiguous", "choices": [t["track_id"] for t in targets]}
    target = targets[0]
    latest = None
    for frame in eligible:
        for observation in frame["observations"]:
            if observation["track_id"] == target["track_id"] and observation["accepted"]:
                latest = {**observation, "frame_id": frame["frame_id"], "time_seconds": frame["time_seconds"], "image_path": frame["image_path"]}
    if latest is None:
        return {**base, "status": "not_seen", "track_id": target["track_id"]}
    return {**base, "status": "found", "track_id": target["track_id"], "sighting": latest}


def answer(result):
    status = result["status"]
    if status == "not_processed":
        return "That object was not included in this run. Process it with an additional object prompt first."
    if status == "not_seen":
        return "No accepted tracked sighting is available by that point in the video."
    if status == "ambiguous":
        return "Several tracked objects match. Choose a target ID: " + ", ".join(map(str, result["choices"]))
    sighting = result["sighting"]
    time = sighting["time_seconds"]
    when = f"{time:.2f} seconds into the video" if time is not None else f"frame {sighting['frame_id']}"
    return (f"The {result['label']} (target {result['track_id']}) was last tracked at {when}, "
            f"in the {sighting['location']}. This is a past observation; its current location is unknown.")


def render(root, result):
    from PIL import Image, ImageDraw
    if result["status"] != "found":
        raise ValueError("No sighting to render")
    observation = result["sighting"]
    with Image.open(asset(root, observation["image_path"])) as source:
        image = source.convert("RGB")
    with Image.open(asset(root, observation["mask_path"])) as source:
        mask = source.convert("L")
    if mask.size != image.size:
        raise ValueError("Image and mask sizes differ")
    tinted = Image.blend(image, Image.new("RGB", image.size, "cyan"), 0.45)
    image = Image.composite(tinted, image, mask)
    ImageDraw.Draw(image).rectangle(observation["box"], outline="cyan", width=3)
    return image
