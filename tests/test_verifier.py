import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from visual_memory.core import read_json, retrieve, write_json
from visual_memory.pipeline import Settings, run_pipeline
from visual_memory.verifier import OllamaVerifier, evidence_row, parse_judgment
from test_workflow import Appearance, Detector, Segmenter, detection


def judgment(category="supported", identity="same"):
    return json.dumps({"category": category, "identity": identity,
                       "evidence": "Visible color and shape comparison.", "unknowns": "Hidden actions."})


class ScriptedVerifier:
    def __init__(self, decisions):
        self.decisions = decisions
        self.requests = []

    def check(self, **kwargs):
        self.requests.append(kwargs)
        key = (kwargs["stage"], kwargs["frame"]["frame_id"])
        return {"decision": self.decisions.get(key, "accept"), "evidence": "mock judgment"}


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.run = Path(self.temporary.name)
        (self.run / "frames").mkdir()
        self.frames = []
        for index, color in enumerate(("red", "black", "green", "red")):
            relative = f"frames/{index:06d}.jpg"
            Image.new("RGB", (64, 64), color).save(self.run / relative)
            self.frames.append({"frame_id": index, "image_path": relative,
                                "time_seconds": None, "width": 64, "height": 64})
        write_json(self.run / "manifest.json", {
            "frames": self.frames, "time_mode": "frames_only", "source_name": "mock",
            "processed_through_seconds": None, "duration_limit_reached": False})

    def tearDown(self):
        self.temporary.cleanup()

    def process(self, decisions, mode="enforce", every=1, recovery=False):
        verifier = ScriptedVerifier(decisions)
        # Frame 1 is hidden; frame 2 is a different-color reappearance.
        detector = Detector({0: [detection("ball", [5, 5, 20, 20])],
                             2: [detection("ball", [30, 5, 45, 20])]})
        segmenter = Segmenter({(1, 2): [30, 5, 45, 20], (1, 3): [6, 5, 21, 20]})
        memory = run_pipeline(self.run, ["ball"], detector=detector, segmenter=segmenter,
                              appearance=Appearance(), verifier=verifier,
                              settings=Settings(verification=mode, verify_every=every,
                                                recovery=recovery), progress=lambda _: None)
        return memory, verifier

    def test_rejected_initial_detection_does_not_create_target(self):
        memory, _ = self.process({("new_detection", 0): "reject", ("new_detection", 2): "uncertain"})
        self.assertEqual(memory["targets"], [])
        self.assertEqual(retrieve(memory, "ball")["status"], "not_seen")

    def test_wrong_reappearance_does_not_overwrite_memory(self):
        memory, verifier = self.process({("tracked_observation", 2): "reject"})
        self.assertEqual(retrieve(memory, "ball", frame_id=2)["sighting"]["frame_id"], 0)
        self.assertEqual(retrieve(memory, "ball", frame_id=3)["sighting"]["frame_id"], 3)
        candidate = [q for q in verifier.requests if q["stage"] == "tracked_observation" and q["frame"]["frame_id"] == 2][0]
        self.assertEqual(candidate["reference"]["frame_id"], 0)

    def test_uncertain_reappearance_also_holds_memory(self):
        memory, _ = self.process({("tracked_observation", 2): "uncertain"})
        self.assertFalse(memory["frames"][2]["observations"][0]["accepted"])
        self.assertEqual(retrieve(memory, "ball", frame_id=2)["sighting"]["frame_id"], 0)

    def test_shadow_does_not_change_baseline(self):
        memory, _ = self.process({("new_detection", 0): "reject", ("tracked_observation", 2): "reject"}, "shadow")
        self.assertEqual(retrieve(memory, "ball", frame_id=2)["sighting"]["frame_id"], 2)

    def test_unchecked_frame_cannot_bypass_enforcement(self):
        memory, _ = self.process({("tracked_observation", 2): "reject"}, every=2)
        self.assertEqual(retrieve(memory, "ball", frame_id=3)["sighting"]["frame_id"], 0)
        self.assertEqual(memory["frames"][3]["observations"][0]["reason"], "not_verified_this_frame")

    def test_explicit_recovery_is_checked_before_sam_prompt(self):
        verifier = ScriptedVerifier({("recovery_before_prompt", 3): "reject"})
        segmenter = Segmenter()
        with patch.object(segmenter, "prompt", wraps=segmenter.prompt) as prompt:
            memory = run_pipeline(self.run, ["ball"], detector=Detector({
                0: [detection("ball", [5, 5, 20, 20])],
                2: [detection("ball", [30, 5, 45, 20])],
                3: [detection("ball", [30, 5, 45, 20])]}),
                segmenter=segmenter, appearance=Appearance(), verifier=verifier,
                settings=Settings(verification="enforce", recovery=True), progress=lambda _: None)
            self.assertEqual(prompt.call_count, 1)
        self.assertEqual(retrieve(memory, "ball", frame_id=3)["sighting"]["frame_id"], 0)

    def test_decisions_require_both_category_and_identity(self):
        self.assertEqual(parse_judgment(judgment(identity="different"), True)["decision"], "reject")
        self.assertEqual(parse_judgment(judgment(identity="uncertain"), True)["decision"], "uncertain")
        self.assertEqual(parse_judgment(judgment(identity="not_assessed"), True)["decision"], "uncertain")
        self.assertEqual(parse_judgment(judgment(identity="not_assessed"), False)["decision"], "accept")

    def check_http(self, verifier, reference=None):
        return verifier.check(frame=self.frames[2], image=Image.new("RGB", (64, 64), "green"),
                              box=[5, 5, 20, 20], label="ball", stage="test", reference=reference)

    def test_http_payload_and_json_audit(self):
        reply = io.BytesIO(json.dumps({"done": True, "done_reason": "stop", "message": {"content": judgment()}}).encode())
        verifier = OllamaVerifier(self.run)
        reference = {"frame_id": 0, "image_path": self.frames[0]["image_path"], "box": [5, 5, 20, 20]}
        with patch("visual_memory.verifier.urlopen", return_value=reply) as request:
            result = self.check_http(verifier, reference)
        self.assertEqual(result["decision"], "accept")
        payload = json.loads(request.call_args.args[0].data)
        self.assertEqual(payload["format"]["type"], "object")
        self.assertEqual(len(payload["messages"][0]["images"]), 1)
        self.assertTrue((self.run / result["evidence_image"]).is_file())
        self.assertEqual(read_json(self.run / result["audit_path"])["reference"], reference)

    def test_timeout_and_malformed_json_are_uncertain(self):
        verifier = OllamaVerifier(self.run)
        with patch("visual_memory.verifier.urlopen", side_effect=TimeoutError("timeout")):
            self.assertEqual(self.check_http(verifier)["decision"], "uncertain")
        reply = io.BytesIO(json.dumps({"done": True, "message": {"content": "not json"}}).encode())
        with patch("visual_memory.verifier.urlopen", return_value=reply):
            self.assertEqual(self.check_http(verifier)["decision"], "uncertain")

    def test_truncated_response_and_budget_exhaustion_are_uncertain(self):
        verifier = OllamaVerifier(self.run, max_calls=1)
        reply = io.BytesIO(json.dumps({"done": True, "done_reason": "length", "message": {"content": judgment()}}).encode())
        with patch("visual_memory.verifier.urlopen", return_value=reply) as request:
            self.assertEqual(self.check_http(verifier)["decision"], "uncertain")
            self.assertEqual(self.check_http(verifier)["decision"], "uncertain")
            self.assertEqual(request.call_count, 1)

    def test_future_reference_is_rejected_without_request(self):
        verifier = OllamaVerifier(self.run)
        reference = {"frame_id": 3, "image_path": self.frames[3]["image_path"], "box": [5, 5, 20, 20]}
        with patch("visual_memory.verifier.urlopen") as request:
            self.assertEqual(self.check_http(verifier, reference)["decision"], "uncertain")
            request.assert_not_called()

    def test_packet_preserves_raw_crop_color(self):
        row = evidence_row(Image.new("RGB", (64, 64), "red"), [5, 5, 20, 20], "test")
        self.assertEqual(row.getpixel((660, 40)), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
