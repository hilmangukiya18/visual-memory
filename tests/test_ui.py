import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from visual_memory.core import write_json
from visual_memory.pipeline import run_pipeline
from test_workflow import Detector, Segmenter, detection


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Install the ui extra for interface tests")
class InterfaceTests(unittest.TestCase):
    def test_viewer_and_literal_chat_without_gpu(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "synthetic"
            (run / "frames").mkdir(parents=True)
            frames = []
            for index in range(3):
                path = f"frames/{index:06d}.jpg"
                Image.new("RGB", (64, 64), "gray").save(run / path)
                frames.append({"frame_id": index, "time_seconds": index * 0.2,
                               "image_path": path, "width": 64, "height": 64})
            write_json(run / "manifest.json", {"time_mode": "video_seconds", "frames": frames,
                       "processed_through_seconds": 0.4, "source_name": "synthetic", "duration_limit_reached": False})
            run_pipeline(run, ["phone"], detector=Detector({0: [detection("phone", [5, 5, 20, 20])]}),
                         segmenter=Segmenter(), progress=lambda _: None)
            app_path = Path(__file__).resolve().parents[1] / "app.py"
            with patch.dict(os.environ, {"VISUAL_MEMORY_RUNS": str(root)}):
                app = AppTest.from_file(str(app_path)).run(timeout=30)
                self.assertEqual(len(app.exception), 0)
                app.select_slider[0].set_value(0).run(timeout=30)
                self.assertEqual(len(app.exception), 0)
                app.chat_input[0].set_value("Where was the phone at 0.2 seconds?").run(timeout=30)
                self.assertEqual(len(app.exception), 0)
                texts = [str(item.value) for item in app.markdown]
                self.assertTrue(any("0.00 seconds" in text for text in texts))
