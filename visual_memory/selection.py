"""Validate an explicit target seed in prepared-frame coordinates; no GPU needed."""
import math
from PIL import Image, ImageDraw

from .core import asset, read_json, write_json


def validate_selection(frame_id, box=None, normalized_box=None):
    if frame_id is None and box is None and normalized_box is None:
        return False
    if type(frame_id) is not int or frame_id < 0:
        raise ValueError("Manual selection requires --init-frame with a nonnegative prepared frame ID")
    if (box is None) == (normalized_box is None):
        raise ValueError("Provide exactly one of --init-box or --init-box-normalized")
    values = normalized_box if normalized_box is not None else box
    if len(values) != 4 or not all(math.isfinite(x) for x in values):
        raise ValueError("Initialization box needs four finite xyxy coordinates")
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        raise ValueError("Initialization box must satisfy 0 <= x1 < x2 and 0 <= y1 < y2")
    if normalized_box is not None and (x2 > 1 or y2 > 1):
        raise ValueError("Normalized box coordinates must be in [0, 1]")
    return True


def resolve_selection(frames, frame_id, box=None, normalized_box=None):
    if not validate_selection(frame_id, box, normalized_box):
        return None
    if frame_id >= len(frames):
        raise ValueError("Initialization frame is outside the prepared video")
    frame = frames[frame_id]
    width, height = frame["width"], frame["height"]
    if normalized_box is not None:
        x1, y1, x2, y2 = normalized_box
        values = [x1 * width, y1 * height, x2 * width, y2 * height]
    else:
        values = list(box)
    if values[2] > width or values[3] > height:
        raise ValueError(f"Initialization box exceeds prepared frame size {width}x{height}")
    # Round outward; xyxy maximum coordinates are exclusive, as in mask_box.
    resolved = [math.floor(values[0]), math.floor(values[1]),
                math.ceil(values[2]), math.ceil(values[3])]
    return {"frame_id": frame_id, "image_path": frame["image_path"],
            "time_seconds": frame.get("time_seconds"), "box": resolved,
            "width": width, "height": height, "method": "manual_box"}


def preview_selection(run, frame_id, box=None, normalized_box=None):
    run = run.resolve()
    manifest = read_json(run / "manifest.json")
    selection = resolve_selection(manifest["frames"], frame_id, box, normalized_box)
    if selection is None:
        raise ValueError("Provide a manual selection to preview")
    with Image.open(asset(run, selection["image_path"])) as source:
        image = source.convert("RGB")
    if image.size != (selection["width"], selection["height"]):
        raise ValueError("Prepared image size does not match the manifest")
    draw = ImageDraw.Draw(image)
    x1, y1, x2, y2 = selection["box"]
    draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="cyan", width=3)
    folder = run / "selection"
    folder.mkdir(exist_ok=True)
    image.save(folder / "preview.jpg", quality=95)
    write_json(folder / "preview.json", selection)
    return selection
