import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import test_workflow as fixtures
from test_workflow import Appearance, Detector, Segmenter, detection
from test_verifier import ScriptedVerifier
from visual_memory.color_gate import audit_existing, color_descriptor, combine_judgments, compare_color
from visual_memory.core import read_json, retrieve, write_json
from visual_memory.pipeline import Settings, run_pipeline


def descriptor(color, size=(32, 32)):
    return color_descriptor(Image.new("RGB", size, color), mask=np.ones(size[::-1], bool))


class ColorGateTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.WorkflowTests()
        self.fixture.setUp()
        self.run = self.fixture.manifest()
        self.box = [5, 5, 15, 15]

    def tearDown(self):
        self.fixture.tearDown()

    def paint(self, frame_id, color):
        Image.new("RGB", (64, 64), color).save(self.run / "frames" / f"{frame_id:06d}.jpg")

    def process(self, *, color_mode="enforce", vlm_mode="enforce", decisions=None):
        self.paint(2, (255, 128, 0))
        self.paint(4, (0, 255, 0))
        return run_pipeline(self.run, ["ball"], segmenter=Segmenter({(1, 4): self.box}),
                            settings=Settings(init_frame=2, init_box=self.box, color_gate=color_mode,
                                              verification=vlm_mode),
                            verifier=ScriptedVerifier(decisions or {}), progress=lambda _: None)

    def test_brightness_change_preserves_hue_compatibility(self):
        result = compare_color(descriptor((255, 128, 0)), descriptor((110, 55, 0)))
        self.assertEqual(result["status"], "compatible")

    def test_green_conflicts_with_orange(self):
        result = compare_color(descriptor((255, 128, 0)), descriptor((0, 255, 0)))
        self.assertEqual(result["status"], "conflict")
        self.assertEqual(combine_judgments("accept", result), "reject")

    def test_similar_color_cannot_override_vlm_rejection(self):
        color = compare_color(descriptor("orange"), descriptor("orange"))
        self.assertEqual(combine_judgments("reject", color), "reject")
        self.assertEqual(combine_judgments("uncertain", color), "uncertain")

    def test_gray_dark_tiny_regions_are_uncertain(self):
        for candidate in (descriptor("gray"), descriptor("black"), descriptor("orange", (4, 4))):
            with self.subTest(candidate=candidate["region_pixels"]):
                self.assertEqual(compare_color(descriptor("orange"), candidate)["status"], "uncertain")

    def test_mask_excludes_different_background(self):
        image = Image.new("RGB", (64, 64), "green")
        image.paste(Image.new("RGB", (10, 10), "orange"), (5, 5))
        mask = np.zeros((64, 64), bool)
        mask[5:15, 5:15] = True
        result = compare_color(descriptor("orange"), color_descriptor(image, mask=mask))
        self.assertEqual(result["status"], "compatible")

    def test_red_hue_wrap_does_not_create_strong_conflict(self):
        first = Image.new("HSV", (32, 32), (0, 255, 255)).convert("RGB")
        second = Image.new("HSV", (32, 32), (254, 255, 255)).convert("RGB")
        a = color_descriptor(first, mask=np.ones((32, 32), bool))
        b = color_descriptor(second, mask=np.ones((32, 32), bool))
        self.assertNotEqual(compare_color(a, b)["status"], "conflict")

    def test_histogram_overlap_ambiguity_is_uncertain(self):
        a = descriptor("orange")
        b = dict(a)
        b["histogram"] = (0.4 * np.array(a["histogram"]) + 0.6 * np.array(descriptor("green")["histogram"])).tolist()
        self.assertEqual(compare_color(a, b)["status"], "uncertain")

    def test_color_conflict_blocks_wrong_vlm_acceptance(self):
        memory = self.process()
        observation = memory["frames"][4]["observations"][0]
        self.assertEqual(observation["verification"]["decision"], "accept")
        self.assertEqual(observation["color_check"]["status"], "conflict")
        self.assertFalse(observation["accepted"])
        self.assertEqual(retrieve(memory, "ball", frame_id=4)["sighting"]["frame_id"], 2)
        self.assertEqual(memory["targets"][0]["color_reference"]["source"], "segmentation_mask")

    def test_color_shadow_does_not_change_memory(self):
        memory = self.process(color_mode="shadow")
        self.assertTrue(memory["frames"][4]["observations"][0]["accepted"])
        self.assertEqual(memory["frames"][4]["observations"][0]["color_check"]["status"], "conflict")

    def test_color_gate_operates_without_vlm_and_reference_stays_frozen(self):
        memory = self.process(vlm_mode="off")
        self.assertEqual(retrieve(memory, "ball", frame_id=4)["sighting"]["frame_id"], 2)
        ref = memory["targets"][0]["color_reference"]
        self.assertEqual(compare_color(ref, descriptor((255, 128, 0)))["status"], "compatible")

    def test_color_conflict_blocks_explicit_recovery_before_prompt(self):
        for frame in range(5):
            self.paint(frame, "orange" if frame == 0 else "green")
        segmenter = Segmenter()
        candidates = {0: [detection("ball", self.box)], 1: [detection("ball", self.box)],
                      2: [detection("ball", self.box)], 3: [detection("ball", self.box)]}
        with patch.object(segmenter, "prompt", wraps=segmenter.prompt) as prompt:
            memory = run_pipeline(self.run, ["ball"], detector=Detector(candidates), segmenter=segmenter,
                appearance=Appearance(), settings=Settings(init_frame=0, init_box=self.box,
                recovery=True, lost_patience=1, color_gate="enforce"), progress=lambda _: None)
            self.assertEqual(prompt.call_count, 1)
        self.assertEqual(retrieve(memory, "ball", frame_id=4)["sighting"]["frame_id"], 0)

    def test_audit_reuses_vlm_result_and_preserves_memory(self):
        memory = self.process(color_mode="off")
        original = (self.run / "memory.json").read_bytes()
        reference = {"frame_id": 2, "image_path": "frames/000002.jpg", "box": self.box}
        # Use a frame with no target mask to exercise the declared box fallback.
        self.paint(3, "green")
        write_json(self.run / "verification/pair.json", {"frame_id": 3, "box": self.box,
                   "reference": reference, "decision": "accept"})
        outputs = audit_existing(self.run, ["verification/pair.json"])
        self.assertEqual(outputs[0]["combined_decision"], "reject")
        self.assertEqual(outputs[0]["candidate_source"], "box_fallback")
        self.assertEqual((self.run / "memory.json").read_bytes(), original)
        self.assertEqual(read_json(self.run / "verification/pair.json")["decision"], "accept")

    def test_invalid_thresholds_and_mismatched_masks_raise(self):
        with self.assertRaises(ValueError):
            Settings(color_conflict_below=.8, color_compatible_above=.2).validate()
        with self.assertRaises(ValueError):
            color_descriptor(Image.new("RGB", (32, 32)), mask=np.ones((3, 3), bool))


if __name__ == "__main__":
    unittest.main()
