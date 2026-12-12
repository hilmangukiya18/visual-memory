"""Experimental color consistency. Compatibility never proves object identity.

Uses saturated hue distributions inside an object mask when available. A box
fallback is explicitly labeled in standalone audits and is less reliable.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .core import asset, iou, read_json, write_json


def color_descriptor(image, *, mask=None, box=None):
    hsv = np.asarray(image.convert("HSV"), dtype=np.float64) / 255.0
    if mask is not None:
        region = np.asarray(mask, dtype=bool)
        if region.shape != hsv.shape[:2]:
            raise ValueError("Color mask dimensions differ from the image")
        source = "segmentation_mask"
    elif box is not None:
        if len(box) != 4 or not all(math.isfinite(v) for v in box):
            raise ValueError("Color crop needs four finite coordinates")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError("Color crop is outside the image")
        region = np.zeros(hsv.shape[:2], bool)
        region[math.floor(y1):math.ceil(y2), math.floor(x1):math.ceil(x2)] = True
        source = "box_fallback"
    else:
        raise ValueError("Provide a mask or a box for color comparison")
    # Dark or nearly gray pixels do not provide a reliable hue measurement.
    usable = region & (hsv[:, :, 1] >= 0.25) & (hsv[:, :, 2] >= 0.15)
    count, total = int(usable.sum()), int(region.sum())
    histogram = np.zeros(36, dtype=float)
    if count:
        bins = np.floor(hsv[:, :, 0][usable] * 36).astype(int) % 36
        histogram = np.bincount(bins, weights=hsv[:, :, 1][usable], minlength=36)
        # Circular smoothing tolerates small hue shifts, including red's wrap.
        histogram = 0.25 * np.roll(histogram, 1) + 0.5 * histogram + 0.25 * np.roll(histogram, -1)
        histogram /= histogram.sum()
    fraction = count / total if total else 0.0
    return {"method": "saturated_hue_histogram_v1", "source": source,
            "region_pixels": total, "usable_pixels": count,
            "usable_fraction": fraction, "reliable": count >= 32 and fraction >= 0.2,
            "histogram": histogram.tolist()}


def compare_color(reference, candidate, *, conflict_below=0.2, compatible_above=0.6):
    if not 0 <= conflict_below < compatible_above <= 1:
        raise ValueError("Color thresholds must satisfy 0 <= conflict < compatible <= 1")
    result = {"status": "uncertain", "histogram_overlap": None,
              "conflict_below": conflict_below, "compatible_above": compatible_above,
              "reference_source": reference["source"], "candidate_source": candidate["source"],
              "reference_usable_pixels": reference["usable_pixels"],
              "candidate_usable_pixels": candidate["usable_pixels"],
              "reason": "insufficient_chromatic_evidence"}
    if not reference["reliable"] or not candidate["reliable"]:
        return result
    overlap = float(np.minimum(reference["histogram"], candidate["histogram"]).sum())
    result["histogram_overlap"] = overlap
    if overlap < conflict_below:
        result.update(status="conflict", reason="substantially_different_hue_distributions")
    elif overlap >= compatible_above:
        result.update(status="compatible", reason="similar_hue_distributions_not_identity_proof")
    else:
        result["reason"] = "ambiguous_hue_overlap"
    return result


def color_allows_update(check, *, policy="fallback"):
    """Unavailable color abstains; it provides no identity evidence."""
    if policy not in ("strict", "fallback"):
        raise ValueError("Color policy must be strict or fallback")

    if not check:
        return False

    if check.get("status") == "compatible":
        return True

    return (
        policy == "fallback"
        and check.get("status") == "uncertain"
        and check.get("reason") == "insufficient_chromatic_evidence"
    )


def combine_judgments(vlm_decision, color):
    if color["status"] == "conflict" or vlm_decision == "reject":
        return "reject"

    if color_allows_update(color) and vlm_decision == "accept":
        return "accept"

    return "uncertain"


def descriptor_from_run(run, frame, *, box, mask_path=None):
    with Image.open(asset(run, frame["image_path"])) as source:
        image = source.convert("RGB")
    mask = None
    if mask_path is not None:
        with Image.open(asset(run, mask_path)) as source:
            mask = np.asarray(source) > 0
    return color_descriptor(image, mask=mask, box=box)


def audit_existing(run, audit_paths, *, target_id=1, conflict_below=0.2, compatible_above=0.6):
    """Re-evaluate saved pair checks without GPU, Ollama calls, or memory edits."""
    run = Path(run).resolve()
    memory = read_json(run / "memory.json")
    outputs = []
    for relative in audit_paths:
        audit = read_json(asset(run, relative))
        reference = audit.get("reference")
        if reference is None:
            raise ValueError("Color pair audit requires an earlier identity reference")
        frame_id = audit["frame_id"]
        if not 0 <= reference["frame_id"] <= frame_id < len(memory["frames"]):
            raise ValueError("Invalid frame IDs or a future reference")
        ref_frame = memory["frames"][reference["frame_id"]]
        candidate_frame = memory["frames"][frame_id]
        if reference["image_path"] != ref_frame["image_path"]:
            raise ValueError("Reference image does not match the saved frame")
        ref_obs = next((o for o in ref_frame["observations"]
                        if o["track_id"] == target_id and o["box"] is not None), None)
        if ref_obs is None:
            raise ValueError("No reference mask for the requested target ID")
        manual = memory.get("manual_selection")
        manual_matches = (manual is not None and manual["frame_id"] == reference["frame_id"]
                          and manual["box"] == reference["box"])
        if not manual_matches and iou(ref_obs["box"], reference["box"]) < 0.8:
            raise ValueError("Reference crop does not match the target's reference mask")
        candidate_obs = next((o for o in candidate_frame["observations"]
                              if o["track_id"] == target_id and o["box"] is not None
                              and iou(o["box"], audit["box"]) >= 0.8), None)
        ref_descriptor = descriptor_from_run(run, ref_frame, box=reference["box"], mask_path=ref_obs["mask_path"])
        candidate_descriptor = descriptor_from_run(
            run, candidate_frame, box=audit["box"],
            mask_path=candidate_obs["mask_path"] if candidate_obs else None)
        color = compare_color(ref_descriptor, candidate_descriptor,
                              conflict_below=conflict_below, compatible_above=compatible_above)
        output = {"frame_id": frame_id, "original_audit": str(relative),
                  "reference_frame": reference["frame_id"], "candidate_box": audit["box"],
                  "vlm_decision": audit["decision"], "color": color,
                  "combined_decision": combine_judgments(audit["decision"], color),
                  "evidence_image": audit.get("evidence_image"),
                  "reference_descriptor": ref_descriptor, "candidate_descriptor": candidate_descriptor,
                  "limitations": "Color can veto a mismatch; matching color does not establish identity. "
                                  "A box fallback includes background and is weaker than a segmentation mask."}
        # Preserve original VLM audits and memory; repeated color audits replace only this report.
        path = run / "color_audits" / (Path(relative).stem + ".json")
        write_json(path, output)
        outputs.append({"frame": frame_id, "vlm": audit["decision"],
                        "color_status": color["status"], "overlap": color["histogram_overlap"],
                        "candidate_source": color["candidate_source"],
                        "combined_decision": output["combined_decision"], "report": str(path)})
    return outputs


def main():
    parser = argparse.ArgumentParser(description="CPU color audit of saved VLM identity checks")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audits", nargs="+", required=True, help="Audit JSON paths relative to the run")
    parser.add_argument("--target-id", type=int, default=1)
    parser.add_argument("--conflict-below", type=float, default=0.2)
    parser.add_argument("--compatible-above", type=float, default=0.6)
    args = parser.parse_args()
    try:
        outputs = audit_existing(args.run, args.audits, target_id=args.target_id,
                                 conflict_below=args.conflict_below,
                                 compatible_above=args.compatible_above)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    for output in outputs:
        print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
