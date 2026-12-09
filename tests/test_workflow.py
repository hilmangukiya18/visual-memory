import json
import tempfile
import unittest
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from visual_memory.chat import parse_question
from visual_memory.core import answer, asset, read_json, render, retrieve, write_json
from visual_memory.pipeline import Settings, run_pipeline


def rectangle(box):
    mask = np.zeros((64, 64), bool)
    if box:
        x1, y1, x2, y2 = box
        mask[y1:y2, x1:x2] = True
    return mask


class Detector:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0

    def detect(self, image, labels):
        result = self.frames.get(self.index, [])
        self.index += 1
        return result


class Segmenter:
    def __init__(self, scheduled=None):
        self.ids = set()
        self.scheduled = scheduled or {}

    def masks(self, index):
        return {
            target: rectangle(self.scheduled.get((target, index)))
            for target in self.ids
        }

    def prompt(self, index, target, box):
        self.ids.add(target)
        return {target: rectangle(box)}


class Appearance:
    def feature(self, image, box):
        return np.array([1.0, 0.0])


def detection(label, box):
    return {"label": label, "box": box, "score": 0.8}


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def manifest(self, name="run", count=5, timed=True):
        run = self.root / name
        (run / "frames").mkdir(parents=True)
        frames = []
        for index in range(count):
            image = f"frames/{index:06d}.jpg"
            Image.new("RGB", (64, 64), (index * 20, 50, 50)).save(run / image)
            frames.append(
                {
                    "frame_id": index,
                    "source_frame_index": index,
                    "time_seconds": index * 0.2 if timed else None,
                    "image_path": image,
                    "width": 64,
                    "height": 64,
                }
            )
        write_json(
            run / "manifest.json",
            {
                "time_mode": "video_seconds" if timed else "frames_only",
                "source_name": "synthetic",
                "duration_limit_reached": False,
                "processed_through_seconds": (count - 1) * 0.2 if timed else None,
                "frames": frames,
            },
        )
        return run

    def process(self, run, detections, masks=None, settings=None):
        return run_pipeline(
            run,
            ["phone", "wallet"],
            detector=Detector(detections),
            segmenter=Segmenter(masks),
            appearance=Appearance(),
            settings=settings,
            progress=lambda _: None,
        )

    def test_delayed_start_empty_before_initialization(self):
        run = self.manifest()
        memory = self.process(run, {2: [detection("phone", [5, 5, 15, 15])]})
        self.assertEqual(retrieve(memory, "phone", frame_id=1)["status"], "not_seen")
        self.assertEqual(
            retrieve(memory, "phone", frame_id=2)["sighting"]["frame_id"], 2
        )
        self.assertEqual(retrieve(memory, "phone", seconds=0.39)["status"], "not_seen")
        self.assertEqual(retrieve(memory, "keys")["status"], "not_processed")

    def test_empty_masks_preserve_sighting_and_bundle_is_portable(self):
        run = self.manifest()
        memory = self.process(
            run, {0: [detection("phone", [5, 5, 15, 15])]}, {(1, 1): [6, 5, 16, 15]}
        )
        result = retrieve(memory, "phone", frame_id=3)
        self.assertEqual(result["sighting"]["frame_id"], 1)
        self.assertEqual(render(run, result).size, (64, 64))
        moved = self.root / "moved"
        run.rename(moved)
        self.assertEqual(
            render(moved, retrieve(read_json(moved / "memory.json"), "phone")).size,
            (64, 64),
        )

    def test_multi_instance_ambiguity_does_not_leak_future_targets(self):
        run = self.manifest()
        memory = self.process(
            run,
            {
                0: [detection("phone", [5, 5, 15, 15])],
                1: [detection("phone", [40, 5, 50, 15])],
            },
            {(1, i): [5, 5, 15, 15] for i in range(1, 5)},
            settings=Settings(max_instances_per_label=2),
        )
        self.assertEqual(retrieve(memory, "phone", frame_id=0)["status"], "found")
        self.assertEqual(retrieve(memory, "phone", frame_id=1)["status"], "ambiguous")
        self.assertEqual(
            retrieve(memory, "phone", frame_id=1, track_id=2)["sighting"]["frame_id"],
            1,
        )

    def test_lost_target_does_not_spawn_duplicate_from_category_detection(self):
        run = self.manifest()
        memory = self.process(
            run,
            {
                0: [detection("phone", [5, 5, 15, 15])],
                2: [detection("phone", [40, 5, 50, 15])],
            },
        )
        self.assertEqual(len(memory["targets"]), 1)
        self.assertEqual(
            retrieve(memory, "phone", frame_id=2)["sighting"]["frame_id"], 0
        )
        self.assertEqual(
            memory["frames"][2]["events"][0]["type"], "identity_unresolved"
        )

    def test_recovery_requires_confirmation_and_never_backfills(self):
        run = self.manifest()
        memory = self.process(
            run,
            {
                0: [detection("phone", [5, 5, 15, 15])],
                2: [detection("phone", [30, 5, 40, 15])],
                3: [detection("phone", [31, 5, 41, 15])],
            },
            settings=Settings(recovery=True),
        )
        self.assertEqual(
            retrieve(memory, "phone", frame_id=2)["sighting"]["frame_id"], 0
        )
        self.assertEqual(
            retrieve(memory, "phone", frame_id=3)["sighting"]["frame_id"], 3
        )
        self.assertTrue(
            any(e["type"] == "reinitialized" for e in memory["frames"][3]["events"])
        )

    def test_no_detection_is_a_valid_completed_run(self):
        memory = self.process(self.manifest(), {})
        self.assertEqual(memory["status"], "complete")
        self.assertEqual(retrieve(memory, "phone")["status"], "not_seen")

    def test_time_queries_bounds_and_unknown_fps(self):
        memory = self.process(self.manifest(), {})
        for cutoff in (-1, float("nan"), 100):
            with self.assertRaises(ValueError):
                retrieve(memory, "phone", seconds=cutoff)
        memory = self.process(self.manifest("untimed", timed=False), {})
        with self.assertRaises(ValueError):
            retrieve(memory, "phone", seconds=0)

    def test_failure_is_not_published_as_a_completed_result(self):
        run = self.manifest()

        class Broken(Detector):
            def detect(self, image, labels):
                raise RuntimeError("synthetic inference failure")

        with self.assertRaises(RuntimeError):
            run_pipeline(
                run,
                ["phone"],
                detector=Broken({}),
                segmenter=Segmenter(),
                progress=lambda _: None,
            )
        self.assertFalse((run / "memory.json").exists())
        self.assertEqual(read_json(run / "memory.partial.json")["status"], "failed")

    def test_path_traversal_and_literal_unknown_query(self):
        for name in ("../outside", "/etc/passwd"):
            with self.assertRaises(ValueError):
                asset(self.root, name)
        intent = parse_question(
            "Where was the phone at 0.4 seconds?", ["phone", "wallet"]
        )
        self.assertEqual(intent["seconds"], 0.4)
        intent = parse_question("Where are my keys?", ["phone", "wallet"])
        self.assertEqual(intent["label"], "keys")

        memory = self.process(self.manifest(), {})
        self.assertEqual(
            retrieve(memory, intent["label"])["status"],
            "not_processed",
        )

    def test_two_categories_have_separate_memories(self):
        memory = self.process(
            self.manifest(),
            {
                0: [detection("phone", [5, 5, 15, 15])],
                2: [detection("wallet", [30, 30, 40, 40])],
            },
        )
        self.assertEqual(retrieve(memory, "phone")["sighting"]["frame_id"], 0)
        self.assertEqual(retrieve(memory, "wallet")["sighting"]["frame_id"], 2)
        self.assertIn("current location is unknown", answer(retrieve(memory, "wallet")))

    def test_slm_only_parses_intent_and_preserves_unknown_labels(self):
        import io

        reply = {
            "message": {
                "content": json.dumps(
                    {
                        "label": "keys",
                        "track_id": None,
                        "frame_id": None,
                        "seconds": 0.4,
                    }
                )
            }
        }
        with patch(
            "visual_memory.chat.urlopen",
            return_value=io.BytesIO(json.dumps(reply).encode()),
        ):
            intent = parse_question(
                "Where are my keys?", ["phone"], model="local-model"
            )
        self.assertEqual(intent["label"], "keys")
        memory = self.process(self.manifest(), {})
        self.assertEqual(
            retrieve(memory, intent["label"], seconds=intent["seconds"])["status"],
            "not_processed",
        )

    def test_slm_rejects_invalid_cutoff(self):
        import io

        reply = {
            "message": {
                "content": json.dumps(
                    {
                        "label": "phone",
                        "track_id": None,
                        "frame_id": -2,
                        "seconds": None,
                    }
                )
            }
        }
        with patch(
            "visual_memory.chat.urlopen",
            return_value=io.BytesIO(json.dumps(reply).encode()),
        ):
            with self.assertRaises(ValueError):
                parse_question("phone", ["phone"], model="local-model")

    def test_cli_export_and_query_from_relocated_bundle(self):
        run = self.manifest()
        self.process(run, {0: [detection("phone", [5, 5, 15, 15])]})
        bundle = self.root / "result.zip"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "visual_memory.cli",
                "bundle",
                "--run",
                str(run),
                "--output",
                str(bundle),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        moved = self.root / "imported"
        with zipfile.ZipFile(bundle) as archive:
            archive.extractall(moved)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "visual_memory.cli",
                "query",
                "--run",
                str(moved),
                "--object",
                "phone",
                "--seconds",
                "0.4",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((moved / "retrieval/latest_query.jpg").is_file())
        self.assertIn("0.00 seconds", result.stdout)


class VideoTests(unittest.TestCase):
    def test_real_video_decoding_sampling_and_timestamps(self):
        import av
        from visual_memory.video import prepare

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "sample.mp4"
            with av.open(str(video), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
                for index in range(12):
                    frame = av.VideoFrame.from_image(
                        Image.new("RGB", (64, 64), (index * 10, 0, 0))
                    )
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            result = prepare(video, root / "run", sample_fps=5, max_seconds=0.8)
            self.assertEqual(len(result["frames"]), 4)
            self.assertEqual(
                [round(f["time_seconds"], 2) for f in result["frames"]],
                [0, 0.2, 0.4, 0.6],
            )
            self.assertTrue(result["duration_limit_reached"])

    def test_variable_frame_rate_keeps_presentation_times(self):
        import av
        from fractions import Fraction
        from visual_memory.video import prepare

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "variable.mkv"
            with av.open(str(video), "w") as container:
                stream = container.add_stream("ffv1", rate=1000)
                stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
                stream.time_base = Fraction(1, 1000)
                stream.codec_context.time_base = Fraction(1, 1000)
                for timestamp in [0, 100, 350, 370, 900]:
                    frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), "red"))
                    frame.pts = timestamp
                    frame.time_base = Fraction(1, 1000)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            manifest = prepare(video, root / "run", sample_fps=5, max_seconds=2)
            self.assertEqual(
                [round(f["time_seconds"], 2) for f in manifest["frames"]],
                [0, 0.35, 0.9],
            )

    def test_display_rotation(self):
        import av
        from visual_memory.video import prepare

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "rotated.mp4"
            with av.open(str(video), "w") as container:
                stream = container.add_stream("mpeg4", rate=10)
                if not hasattr(stream, "set_display_rotation"):
                    self.skipTest(
                        "Rotation-encoding helper unavailable in this PyAV version"
                    )
                stream.width, stream.height, stream.pix_fmt = 80, 40, "yuv420p"
                stream.set_display_rotation(90)
                frame = av.VideoFrame.from_image(Image.new("RGB", (80, 40), "red"))
                for packet in stream.encode(frame):
                    container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            manifest = prepare(video, root / "run")
            self.assertEqual(
                (manifest["frames"][0]["width"], manifest["frames"][0]["height"]),
                (40, 80),
            )


if __name__ == "__main__":
    unittest.main()
