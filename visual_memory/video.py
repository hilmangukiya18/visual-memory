"""Timestamp-preserving ingestion and explicit frame-only benchmark import."""
import math
from pathlib import Path

from PIL import Image

from .core import write_json


def prepare(video_path, run, *, sample_fps=5.0, max_seconds=60.0, max_side=1280):
    import av
    if not all(math.isfinite(x) and x > 0 for x in (sample_fps, max_seconds, max_side)):
        raise ValueError("Sampling rate, duration, and size must be positive and finite")
    video_path, run = Path(video_path), Path(run)
    if not video_path.is_file():
        raise ValueError("Video file does not exist")
    if run.exists():
        raise ValueError("Choose a new run directory")
    records, origin, previous, next_sample = [], None, None, 0.0
    limited = False
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError("No video stream")
        stream = container.streams.video[0]
        directory = run / "frames"
        directory.mkdir(parents=True)
        rotations = set()
        for source_index, frame in enumerate(container.decode(stream)):
            if frame.time is None or not math.isfinite(float(frame.time)):
                raise ValueError("Missing or invalid presentation timestamp")
            timestamp = float(frame.time)
            if origin is None:
                origin = timestamp
            seconds = timestamp - origin
            if previous is not None and seconds < previous:
                raise ValueError("Nonmonotonic presentation timestamps")
            previous = seconds
            if seconds >= max_seconds:
                limited = True
                break
            if seconds + 1e-8 < next_sample:
                continue
            image = frame.to_image().convert("RGB")
            # PyAV exposes display-matrix rotation on recent versions. Reject
            # unsupported angles rather than silently applying an arbitrary one.
            rotation = getattr(frame, "rotation", None)
            if rotation is None:
                rotation = float(stream.metadata.get("rotate", "0"))
            rotation = float(rotation) % 360
            if rotation not in (0, 90, 180, 270):
                raise ValueError("Non-right-angle display rotation; normalize this video first")
            if rotation:
                image = image.rotate(rotation, expand=True)
            rotations.add(rotation)
            image.thumbnail((int(max_side), int(max_side)), Image.Resampling.LANCZOS)
            index = len(records)
            relative = f"frames/{index:06d}.jpg"
            image.save(run / relative, quality=95, subsampling=0)
            records.append({"frame_id": index, "source_frame_index": source_index,
                            "time_seconds": seconds, "image_path": relative,
                            "width": image.width, "height": image.height})
            next_sample = (math.floor(seconds * sample_fps + 1e-8) + 1) / sample_fps
    if not records:
        raise ValueError("No decoded frames")
    if len({(r['width'], r['height']) for r in records}) != 1:
        raise ValueError("Frame dimensions change within the video")
    manifest = {"schema_version": 1, "time_mode": "video_seconds",
                "source_name": video_path.name, "sample_fps": sample_fps,
                "max_seconds": max_seconds, "duration_limit_reached": limited,
                "timestamp_origin_seconds": origin, "display_rotations_applied": sorted(rotations),
                "processed_through_seconds": records[-1]["time_seconds"], "frames": records}
    write_json(run / "manifest.json", manifest)
    return manifest


def import_frames(sequence, run):
    """Import HOOT or another frame directory without inventing a frame rate."""
    sequence, run = Path(sequence), Path(run)
    images = sorted(sequence.glob("*.png"), key=lambda p: int(p.stem))
    if not images:
        images = sorted(sequence.glob("*.jpg"), key=lambda p: int(p.stem))
    if not images:
        raise ValueError("Expected numeric PNG/JPEG image names directly in the sequence")
    if run.exists():
        raise ValueError("Choose a new run directory")
    (run / "frames").mkdir(parents=True)
    records = []
    for index, path in enumerate(images):
        with Image.open(path) as source:
            image = source.convert("RGB")
        relative = f"frames/{index:06d}.jpg"
        image.save(run / relative, quality=95, subsampling=0)
        records.append({"frame_id": index, "source_frame_index": int(path.stem),
                        "time_seconds": None, "image_path": relative,
                        "width": image.width, "height": image.height})
    if len({(r['width'], r['height']) for r in records}) != 1:
        raise ValueError("Frame dimensions change within the sequence")
    manifest = {"schema_version": 1, "time_mode": "frames_only", "source_name": sequence.name,
                "processed_through_seconds": None, "duration_limit_reached": False, "frames": records}
    write_json(run / "manifest.json", manifest)
    return manifest
