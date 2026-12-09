"""Forward-only detection, tracking, optional recovery, and event memory."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .core import asset, iou, location, read_json, write_json


@dataclass
class Settings:
    detection_stride: int = 1
    detector_threshold: float = 0.25
    association_iou: float = 0.2
    max_targets: int = 6
    max_instances_per_label: int = 1
    min_component_area: int = 1
    recovery: bool = False
    recovery_similarity: float = 0.7
    recovery_margin: float = 0.05
    recovery_confirmations: int = 2
    lost_patience: int = 2

    def validate(self):
        for name in ("detection_stride", "max_targets", "min_component_area", "recovery_confirmations", "lost_patience"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("detector_threshold", "association_iou", "recovery_margin"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not -1 <= self.recovery_similarity <= 1:
            raise ValueError("recovery_similarity must be in [-1, 1]")


def mask_box(mask):
    if not mask.any():
        return None
    y, x = np.where(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def clean_mask(mask, minimum):
    mask = np.asarray(mask, dtype=bool)
    if minimum <= 1 or not mask.any():
        return mask
    import cv2
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]


def run_pipeline(run, labels, *, settings=None, checkpoint=None,
                 detector=None, segmenter=None, appearance=None, progress=print):
    """Adapters are injectable so lifecycle and memory can be tested without a GPU."""
    run = Path(run).resolve()
    settings = settings or Settings()
    settings.validate()
    labels = list(dict.fromkeys(s.strip().casefold().rstrip(".") for s in labels if s.strip().rstrip(".")))
    if not labels or len(labels) > 10:
        raise ValueError("Provide between 1 and 10 distinct object prompts")
    manifest = read_json(run / "manifest.json")
    frames = manifest["frames"]
    if not frames or [f["frame_id"] for f in frames] != list(range(len(frames))):
        raise ValueError("Manifest must contain contiguous frames starting at 0")
    if (run / "memory.json").exists() or (run / "memory.partial.json").exists():
        raise ValueError("Processing outputs already exist; use a fresh run directory")
    if detector is None or segmenter is None:
        import torch
        from .models import Appearance, Detector, Segmenter
        if not torch.cuda.is_available():
            raise RuntimeError("GPU inference requires an active Oscar GPU allocation")
        if checkpoint is None or not Path(checkpoint).is_file():
            raise ValueError("Provide the SAM 2.1 Tiny checkpoint path")
        detector = detector or Detector(settings.detector_threshold)
        segmenter = segmenter or Segmenter(run, checkpoint)
        if settings.recovery:
            appearance = appearance or Appearance()
    if settings.recovery and appearance is None:
        raise ValueError("Recovery requires an appearance adapter")

    memory = {"schema_version": 1, "status": "processing", "requested_objects": labels,
              "settings": asdict(settings), "time_mode": manifest["time_mode"],
              "processed_through_seconds": manifest["processed_through_seconds"],
              "duration_limit_reached": manifest["duration_limit_reached"],
              "source_name": manifest["source_name"], "targets": [], "frames": [],
              "limitations": ["Nonempty masks are predictions, not verified visibility.",
                              "Initial instance selection and recovery can be wrong.",
                              "A lost target suppresses new same-category instances until identity is resolved."]}
    tracks, detection_log = {}, []
    (run / "masks").mkdir()
    write_json(run / "memory.partial.json", memory)
    try:
        for frame in frames:
            index = frame["frame_id"]
            with Image.open(asset(run, frame["image_path"])) as source:
                image = source.convert("RGB")
            masks = segmenter.masks(index) if tracks else {}
            boxes = {}
            for target_id, track in tracks.items():
                mask = clean_mask(masks.get(target_id, np.zeros((image.height, image.width), bool)), settings.min_component_area)
                masks[target_id] = mask
                boxes[target_id] = mask_box(mask)
                track["lost"] = 0 if boxes[target_id] is not None else track["lost"] + 1

            events = []
            if index % settings.detection_stride == 0:
                candidates = detector.detect(image, labels)
                detection_log.append({"frame_id": index, "predictions": candidates})
                used = set()
                # Greedy one-to-one association to currently visible targets.
                pairs = sorted(((iou(boxes[t], c["box"]), t, j)
                                for t in tracks for j, c in enumerate(candidates)
                                if tracks[t]["label"] == c["label"] and boxes[t] is not None), reverse=True)
                matched = set()
                for overlap, target_id, j in pairs:
                    if overlap >= settings.association_iou and target_id not in matched and j not in used:
                        matched.add(target_id)
                        used.add(j)
                # Recovery is opt-in: frozen reference, candidate margin, competing
                # target check, and repeated spatially consistent detections.
                if settings.recovery:
                    features = {}
                    for target_id, track in tracks.items():
                        if boxes[target_id] is not None or track["lost"] < settings.lost_patience:
                            track["pending"] = None
                            continue
                        options = []
                        for j, candidate in enumerate(candidates):
                            if j in used or candidate["label"] != track["label"]:
                                continue
                            if j not in features:
                                features[j] = appearance.feature(image, candidate["box"])
                            options.append((float(np.dot(track["reference"], features[j])), j))
                        options.sort(reverse=True)
                        if not options:
                            track["pending"] = None
                            continue
                        similarity, j = options[0]
                        other_scores = [float(np.dot(t["reference"], features[j])) for tid, t in tracks.items()
                                        if tid != target_id and t["label"] == track["label"]]
                        unambiguous = (len(options) == 1 or similarity - options[1][0] >= settings.recovery_margin)
                        unambiguous &= not other_scores or similarity - max(other_scores) >= settings.recovery_margin
                        events.append({"type": "recovery_candidate", "track_id": target_id,
                                       "score": similarity, "unambiguous": bool(unambiguous)})
                        if similarity < settings.recovery_similarity or not unambiguous:
                            track["pending"] = None
                            continue
                        candidate = candidates[j]
                        pending = track["pending"]
                        consistent = pending is not None and index - pending["frame"] == settings.detection_stride and iou(pending["box"], candidate["box"]) >= settings.association_iou
                        count = pending["count"] + 1 if consistent else 1
                        track["pending"] = {"frame": index, "box": candidate["box"], "count": count}
                        # Reserve this provisional candidate from new-target creation.
                        used.add(j)
                        if count >= settings.recovery_confirmations:
                            prompted = segmenter.prompt(index, target_id, candidate["box"])
                            masks[target_id] = prompted[target_id]
                            boxes[target_id] = mask_box(clean_mask(masks[target_id], settings.min_component_area))
                            track["pending"] = None
                            track["lost"] = 0 if boxes[target_id] else track["lost"]
                            events.append({"type": "reinitialized", "track_id": target_id, "score": similarity})
                # Late appearing objects and additional visible instances get IDs.
                for j, candidate in enumerate(candidates):
                    if j in used or len(tracks) >= settings.max_targets:
                        continue
                    if any(t["label"] == candidate["label"] and boxes.get(tid) is None for tid, t in tracks.items()):
                        events.append({"type": "identity_unresolved", "label": candidate["label"]})
                        continue
                    if any(t["label"] == candidate["label"] and iou(boxes.get(tid), candidate["box"]) >= settings.association_iou for tid, t in tracks.items()):
                        continue
                    same_category_count = sum(
                        track["label"] == candidate["label"]
                        for track in tracks.values()
                    )
                    if same_category_count >= settings.max_instances_per_label:
                        continue
                    target_id = len(tracks) + 1
                    reference = appearance.feature(image, candidate["box"]) if settings.recovery else None
                    tracks[target_id] = {"label": candidate["label"], "lost": 0,
                                         "reference": reference, "pending": None}
                    target = {"track_id": target_id, "label": candidate["label"],
                              "initialized_frame": index, "initial_detection_score": candidate["score"]}
                    memory["targets"].append(target)
                    prompted = segmenter.prompt(index, target_id, candidate["box"])
                    masks[target_id] = prompted[target_id]
                    boxes[target_id] = mask_box(clean_mask(masks[target_id], settings.min_component_area))
                    events.append({"type": "initialized", **target})

            observations = []
            for target_id, track in tracks.items():
                raw = np.asarray(masks.get(target_id, np.zeros((image.height, image.width), bool)), bool)
                mask = clean_mask(raw, settings.min_component_area)
                box = mask_box(mask)
                relative = f"masks/{target_id:03d}/{index:06d}.png"
                asset(run, relative).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype(np.uint8) * 255).save(asset(run, relative))
                observations.append({"track_id": target_id, "label": track["label"],
                                     "accepted": box is not None, "reason": "nonempty_mask_baseline" if box else "no_predicted_mask",
                                     "box": box, "mask_path": relative, "mask_area_pixels": int(mask.sum()),
                                     "raw_mask_area_pixels": int(raw.sum()),
                                     "location": location(box, image.width, image.height) if box else None})
            memory["frames"].append({**frame, "observations": observations, "events": events})
            write_json(run / "memory.partial.json", memory)
            progress(f"Frame {index + 1}/{len(frames)}; initialized targets: {len(tracks)}")
        memory["status"] = "complete"
        write_json(run / "detections.json", detection_log)
        write_json(run / "memory.json", memory)
        (run / "memory.partial.json").unlink()
        return memory
    except Exception as error:
        memory["status"] = "failed"
        memory["error"] = str(error)
        write_json(run / "memory.partial.json", memory)
        raise
