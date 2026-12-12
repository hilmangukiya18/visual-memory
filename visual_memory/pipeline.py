"""Forward-only detection, tracking, optional recovery, and event memory."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .core import asset, iou, location, read_json, write_json
from .selection import resolve_selection, validate_selection
from .color_gate import color_descriptor, compare_color, color_allows_update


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
    verification: str = "off"  # off | shadow | initialize | enforce
    verifier_model: str = "qwen2.5vl:7b"
    verifier_url: str = "http://127.0.0.1:11435"
    verify_every: int = 1
    verifier_max_calls: int = 128
    init_frame: int | None = None
    init_box: list | None = None
    init_box_normalized: list | None = None
    color_gate: str = "off"  # independent off | shadow | enforce gate
    color_conflict_below: float = 0.2
    color_compatible_above: float = 0.6

    def validate(self):
        for name in ("detection_stride", "max_targets", "max_instances_per_label", "min_component_area", "recovery_confirmations", "lost_patience", "verify_every", "verifier_max_calls"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("detector_threshold", "association_iou", "recovery_margin"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not -1 <= self.recovery_similarity <= 1:
            raise ValueError("recovery_similarity must be in [-1, 1]")
        if self.verification not in ("off", "shadow", "initialize", "enforce"):
            raise ValueError("verification must be off, shadow, initialize, or enforce")
        validate_selection(self.init_frame, self.init_box, self.init_box_normalized)
        if self.color_gate not in ("off", "shadow", "enforce"):
            raise ValueError("color_gate must be off, shadow, or enforce")
        if not 0 <= self.color_conflict_below < self.color_compatible_above <= 1:
            raise ValueError("Color thresholds must satisfy 0 <= conflict < compatible <= 1")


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
                 detector=None, segmenter=None, appearance=None, verifier=None, progress=print):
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
    manual = resolve_selection(frames, settings.init_frame, settings.init_box, settings.init_box_normalized)
    if manual is not None and len(labels) != 1:
        raise ValueError("Manual selection currently supports exactly one object label")
    if (run / "memory.json").exists() or (run / "memory.partial.json").exists():
        raise ValueError("Processing outputs already exist; use a fresh run directory")
    needs_detector = manual is None or settings.recovery
    if segmenter is None or (needs_detector and detector is None):
        import torch
        from .models import Appearance, Detector, Segmenter
        if not torch.cuda.is_available():
            raise RuntimeError("GPU inference requires an active Oscar GPU allocation")
        if checkpoint is None or not Path(checkpoint).is_file():
            raise ValueError("Provide the SAM 2.1 Tiny checkpoint path")
        if needs_detector:
            detector = detector or Detector(settings.detector_threshold)
        segmenter = segmenter or Segmenter(run, checkpoint)
        if settings.recovery:
            appearance = appearance or Appearance()
    if settings.recovery and appearance is None:
        raise ValueError("Recovery requires an appearance adapter")
    if settings.verification != "off" and verifier is None:
        from .verifier import OllamaVerifier
        if (run / "verification").exists():
            raise ValueError("Verification outputs already exist; use a fresh run directory")
        verifier = OllamaVerifier(run, model=settings.verifier_model, url=settings.verifier_url,
                                  max_calls=settings.verifier_max_calls)

    def review(frame, image, box, label, stage, reference=None):
        if settings.verification == "off":
            return None
        result = verifier.check(frame=frame, image=image, box=box, label=label,
                                stage=stage, reference=reference)
        return result

    def permitted(verdict):
        return settings.verification not in ("initialize", "enforce") or (verdict is not None and verdict["decision"] == "accept")

    memory = {"schema_version": 1, "status": "processing", "requested_objects": labels,
              "settings": asdict(settings), "time_mode": manifest["time_mode"],
              "processed_through_seconds": manifest["processed_through_seconds"],
              "duration_limit_reached": manifest["duration_limit_reached"],
              "source_name": manifest["source_name"], "targets": [], "frames": [],
              "limitations": ["Nonempty masks are predictions, not verified visibility.",
                              "Initial instance selection and recovery can be wrong.",
                              "A lost target suppresses new same-category instances until identity is resolved."]}
    if manual is not None:
        memory["manual_selection"] = manual
        memory["limitations"].append("This run uses a human-selected target, not automatic object discovery.")
    if settings.color_gate != "off":
        memory["limitations"].append(
            "Color consistency is experimental: matching hue does not prove identity. "
            "Gray, dark, tiny, or poorly segmented objects may remain uncertain. "
            "Thresholds are development defaults, not calibrated identity probabilities.")
    if settings.verification == "initialize":
        memory["limitations"].append("The vision model checks initial detections and explicit recovery candidates. Later SAM observations can drift.")
    elif settings.verification != "off":
        memory["limitations"].append(
            "VLM judgments are experimental and can be wrong. Shadow mode does not gate memory; "
            "enforce mode accepts only reviewed observations. Sparse checks reduce retrieval recency.")
    memory["color_admission_policy"] = "fallback_on_unavailable_v1" if settings.color_gate != "off" else None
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
            if manual is not None and index == manual["frame_id"]:
                # The user selects ONE instance. Never run automatic creation in
                # this mode, including before the selected frame or after loss.
                target_id = 1
                prompted = segmenter.prompt(index, target_id, manual["box"])
                masks[target_id] = clean_mask(prompted[target_id], settings.min_component_area)
                boxes[target_id] = mask_box(masks[target_id])
                if boxes[target_id] is None:
                    raise RuntimeError("SAM returned an empty mask for the manual seed; inspect the frame and box")
                reference = appearance.feature(image, manual["box"]) if settings.recovery else None
                tracks[target_id] = {"label": labels[0], "lost": 0, "pending": None,
                                     "reference": reference,
                                     "visual_reference": {"frame_id": index,
                                                          "image_path": frame["image_path"],
                                                          "box": list(manual["box"])}}
                target = {"track_id": target_id, "label": labels[0], "initialized_frame": index,
                          "initial_detection_score": None, "initialization_method": "manual_box",
                          "initial_box": list(manual["box"])}
                memory["targets"].append(target)
                events.append({"type": "initialized", **target})

            if needs_detector and (manual is None or index > manual["frame_id"]) and index % settings.detection_stride == 0:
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
                            verdict = review(frame, image, candidate["box"], track["label"],
                                             "recovery_before_prompt", track["visual_reference"])
                            if verdict is not None:
                                events.append({"type": "verification", "track_id": target_id, **verdict})
                            color = None
                            if settings.color_gate != "off":
                                color = compare_color(track["color_reference"], color_descriptor(image, box=candidate["box"]),
                                                      conflict_below=settings.color_conflict_below,
                                                      compatible_above=settings.color_compatible_above)
                                events.append({"type": "recovery_color_check", "track_id": target_id, **color})
                            color_allowed = settings.color_gate != "enforce" or color_allows_update(color)
                            if not permitted(verdict) or not color_allowed:
                                track["pending"] = None
                                continue
                            prompted = segmenter.prompt(index, target_id, candidate["box"])
                            masks[target_id] = prompted[target_id]
                            boxes[target_id] = mask_box(clean_mask(masks[target_id], settings.min_component_area))
                            track["pending"] = None
                            track["lost"] = 0 if boxes[target_id] else track["lost"]
                            events.append({"type": "reinitialized", "track_id": target_id, "score": similarity})
                # Late appearing objects and additional visible instances get IDs.
                for j, candidate in (enumerate(candidates) if manual is None else []):
                    if j in used or len(tracks) >= settings.max_targets:
                        continue
                    if any(t["label"] == candidate["label"] and boxes.get(tid) is None for tid, t in tracks.items()):
                        events.append({"type": "identity_unresolved", "label": candidate["label"]})
                        continue
                    if any(t["label"] == candidate["label"] and iou(boxes.get(tid), candidate["box"]) >= settings.association_iou for tid, t in tracks.items()):
                        continue
                    # An unmatched category detection alone is not evidence of
                    # a new physical instance. Default to one target per label.
                    if sum(t["label"] == candidate["label"] for t in tracks.values()) >= settings.max_instances_per_label:
                        events.append({"type": "instance_limit_reached", "label": candidate["label"],
                                       "detection_score": candidate["score"]})
                        continue
                    target_id = len(tracks) + 1
                    verdict = review(frame, image, candidate["box"], candidate["label"], "new_detection")
                    if verdict is not None:
                        events.append({"type": "verification", **verdict})
                    if not permitted(verdict):
                        continue
                    reference = appearance.feature(image, candidate["box"]) if settings.recovery else None
                    tracks[target_id] = {"label": candidate["label"], "lost": 0,
                                         "reference": reference, "pending": None,
                                         "visual_reference": {"frame_id": index,
                                                              "image_path": frame["image_path"],
                                                              "box": list(candidate["box"])}}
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
                color = None
                if settings.color_gate != "off":
                    target = memory["targets"][target_id - 1]
                    if index == target["initialized_frame"]:
                        # Freeze the SAM mask descriptor at initialization. Do
                        # not adapt it toward a wrong object after occlusion.
                        track["color_reference"] = color_descriptor(image, mask=mask)
                        target["color_reference"] = track["color_reference"]
                    if box is not None:
                        color = compare_color(track["color_reference"], color_descriptor(image, mask=mask),
                                              conflict_below=settings.color_conflict_below,
                                              compatible_above=settings.color_compatible_above)
                accepted = box is not None
                reason = "nonempty_mask_baseline" if box else "no_predicted_mask"
                verdict = None
                # Check SAM's own reappearance as well as explicit detector recovery.
                # In enforce mode an unchecked frame NEVER advances memory.
                if box is not None and settings.verification in ("shadow", "enforce"):
                    if index % settings.verify_every == 0 or index == memory["targets"][target_id - 1]["initialized_frame"]:
                        verdict = review(frame, image, box, track["label"], "tracked_observation",
                                         track["visual_reference"])
                        reason = "vlm_" + verdict["decision"] if settings.verification == "enforce" else "shadow_nonempty_mask_baseline"
                    else:
                        reason = "not_verified_this_frame" if settings.verification == "enforce" else "shadow_nonempty_mask_baseline"
                    accepted = permitted(verdict)
                # This gate can only withhold an update, never override a VLM
                # rejection/uncertainty or an empty mask. Shadow leaves it alone.
                if box is not None and settings.color_gate == "enforce" and not color_allows_update(color):
                    accepted = False
                    reason = "color_" + color["status"]
                observations.append({"track_id": target_id, "label": track["label"],
                                     "accepted": accepted, "reason": reason,
                                     "verification": verdict,
                                     "color_check": color,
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
