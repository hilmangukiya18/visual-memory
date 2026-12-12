import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from visual_memory.core import read_json, retrieve
from visual_memory.pipeline import Settings, run_pipeline
from visual_memory.selection import resolve_selection
import test_workflow as fixtures
from test_workflow import Appearance, Detector, Segmenter, detection
from test_verifier import ScriptedVerifier


class ManualSelectionTests(unittest.TestCase):
    def setUp(self):
        # Reuse the existing synthetic fixture without inheriting its test cases.
        self.fixture = fixtures.WorkflowTests()
        self.fixture.setUp()
        self.run = self.fixture.manifest()
        self.box = [5, 5, 15, 15]

    def tearDown(self):
        self.fixture.tearDown()

    def settings(self, **changes):
        return Settings(**({"init_frame": 2, "init_box": self.box} | changes))

    def process(self, settings=None, segmenter=None, verifier=None, detector=None):
        return run_pipeline(self.run, ["ball"], settings=settings or self.settings(),
                            segmenter=segmenter or Segmenter(), detector=detector,
                            appearance=Appearance(), verifier=verifier, progress=lambda _: None)

    def test_no_target_before_seed_and_no_detector_needed(self):
        segmenter = Segmenter()
        with patch.object(segmenter, "prompt", wraps=segmenter.prompt) as prompt:
            memory = self.process(segmenter=segmenter)
        prompt.assert_called_once_with(2, 1, self.box)
        self.assertEqual(memory["frames"][0]["observations"], [])
        self.assertEqual(memory["frames"][1]["observations"], [])
        self.assertEqual(retrieve(memory, "ball", frame_id=1)["status"], "not_seen")
        self.assertEqual(retrieve(memory, "ball", frame_id=4)["sighting"]["frame_id"], 2)
        self.assertEqual(memory["targets"][0]["initial_detection_score"], None)
        self.assertEqual(memory["targets"][0]["initialization_method"], "manual_box")
        self.assertEqual(read_json(self.run / "detections.json"), [])

    def test_manual_mode_never_uses_false_detector_for_initialization(self):
        detector = Detector({0: [detection("ball", [0, 0, 60, 60])]})
        with patch.object(detector, "detect", side_effect=AssertionError("Detector must not run")):
            memory = self.process(detector=detector)
        self.assertEqual(len(memory["targets"]), 1)
        self.assertEqual(memory["targets"][0]["initial_box"], self.box)

    def test_normalized_box_resolves_to_prepared_dimensions(self):
        settings = self.settings(init_box=None, init_box_normalized=[.125, .25, .5, .75])
        memory = self.process(settings)
        self.assertEqual(memory["manual_selection"]["box"], [8, 16, 32, 48])

    def test_bad_selection_fails_before_gpu_and_before_outputs(self):
        frames = read_json(self.run / "manifest.json")["frames"]
        invalid = [(-1, self.box, None), (20, self.box, None), (2, [5, 5, 65, 20], None),
                   (2, [10, 5, 5, 15], None), (2, None, None),
                   (None, self.box, None), (2, None, [0, 0, 1.1, 1]),
                   (2, [0, 0, float("nan"), 15], None),
                   (2, self.box, [.1, .1, .2, .2])]
        for frame_id, box, normalized in invalid:
            with self.subTest(frame=frame_id, box=box, normalized=normalized):
                with self.assertRaises(ValueError):
                    resolve_selection(frames, frame_id, box, normalized)
        with self.assertRaises(ValueError):
            self.process(self.settings(init_box=[5, 5, 65, 20]))
        self.assertFalse((self.run / "memory.partial.json").exists())

    def test_one_manual_target_requires_one_label(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            run_pipeline(self.run, ["ball", "bag"], settings=self.settings())

    def test_empty_manual_mask_fails_without_completed_memory(self):
        segmenter = Segmenter()
        with patch.object(segmenter, "prompt", return_value={1: np.zeros((64, 64), bool)}):
            with self.assertRaisesRegex(RuntimeError, "empty mask"):
                self.process(segmenter=segmenter)
        self.assertFalse((self.run / "memory.json").exists())
        self.assertEqual(read_json(self.run / "memory.partial.json")["status"], "failed")

    def test_rejected_different_object_keeps_manual_sighting(self):
        segmenter = Segmenter({(1, 4): [30, 5, 40, 15]})
        verifier = ScriptedVerifier({("tracked_observation", 4): "reject"})
        memory = self.process(self.settings(verification="enforce"), segmenter, verifier)
        self.assertEqual(retrieve(memory, "ball", frame_id=4)["sighting"]["frame_id"], 2)
        self.assertEqual(verifier.requests[-1]["reference"]["frame_id"], 2)
        self.assertEqual(verifier.requests[-1]["reference"]["box"], self.box)
        self.assertTrue(all(q["frame"]["frame_id"] >= 2 for q in verifier.requests))

    def test_shadow_keeps_baseline_but_records_rejected_reappearance(self):
        verifier = ScriptedVerifier({("tracked_observation", 4): "reject"})
        memory = self.process(self.settings(verification="shadow"),
                              Segmenter({(1, 4): [30, 5, 40, 15]}), verifier)
        self.assertEqual(retrieve(memory, "ball", frame_id=4)["sighting"]["frame_id"], 4)

    def test_optional_recovery_only_prompts_original_id(self):
        detector = Detector({0: [detection("ball", self.box)], 1: [detection("ball", self.box)]})
        segmenter = Segmenter()
        with patch.object(segmenter, "prompt", wraps=segmenter.prompt) as prompt:
            memory = self.process(self.settings(init_frame=0, recovery=True, lost_patience=1), segmenter, detector=detector)
        self.assertEqual(len(memory["targets"]), 1)
        self.assertEqual(prompt.call_count, 2)
        self.assertEqual(prompt.call_args.args[1], 1)

    def test_cli_preview_is_cpu_only_and_does_not_create_memory(self):
        completed = subprocess.run([
            sys.executable, "-m", "visual_memory.cli", "preview-target",
            "--run", str(self.run), "--init-frame", "2",
            "--init-box", "5", "5", "15", "15"], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue((self.run / "selection" / "preview.jpg").is_file())
        self.assertEqual(read_json(self.run / "selection" / "preview.json")["box"], self.box)
        self.assertFalse((self.run / "memory.partial.json").exists())

    def test_cli_process_passes_seed_options(self):
        from visual_memory.cli import main
        args = ["visual-memory", "process", "--run", str(self.run), "--objects", "ball",
                "--checkpoint", "unused.pt", "--init-frame", "2",
                "--init-box-normalized", ".1", ".2", ".3", ".4"]
        with patch.object(sys, "argv", args), patch("visual_memory.pipeline.run_pipeline", return_value={"targets": []}) as process:
            with contextlib.redirect_stdout(io.StringIO()):
                main()
        settings = process.call_args.kwargs["settings"]
        self.assertEqual(settings.init_frame, 2)
        self.assertEqual(settings.init_box_normalized, [.1, .2, .3, .4])


if __name__ == "__main__":
    unittest.main()
