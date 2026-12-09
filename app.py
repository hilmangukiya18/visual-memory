"""Run: python -m streamlit run app.py --server.address 127.0.0.1"""
import json
import os
import tempfile
import uuid
import zipfile
from pathlib import Path

import streamlit as st
from PIL import Image

from visual_memory.chat import parse_question
from visual_memory.core import answer, asset, read_json, render, retrieve

ROOT = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("VISUAL_MEMORY_RUNS", str(ROOT / "runs")))
RUNS.mkdir(parents=True, exist_ok=True)
st.set_page_config(page_title="Visual Memory", layout="wide")
st.title("Where did I leave it?")
st.caption("Retrieve past visual evidence from processed footage.")

with st.sidebar:
    st.header("Add footage or results")
    mode = st.radio("Input", ["Open a result", "Import a result bundle", "Process a video"])
    if mode == "Import a result bundle":
        upload = st.file_uploader("Portable result ZIP", type=["zip"])
        if upload and st.button("Import results"):
            # Validate before extracting. Bound decompressed bytes and forbid traversal/symlinks.
            try:
                with zipfile.ZipFile(upload) as archive:
                    items = archive.infolist()
                    if sum(i.file_size for i in items) > 2 * 1024**3 or len(items) > 10000:
                        raise ValueError("Bundle exceeds the 2 GB / 10,000-file limit")
                    destination = RUNS / ("import_" + uuid.uuid4().hex[:10])
                    for item in items:
                        asset(destination, item.filename)
                        if (item.external_attr >> 16) & 0o170000 == 0o120000:
                            raise ValueError("Symlinks are not supported")
                    if "memory.json" not in archive.namelist():
                        raise ValueError("Bundle lacks memory.json")
                    imported = json.loads(archive.read("memory.json"))
                    if imported.get("status") != "complete":
                        raise ValueError("Run is incomplete")
                    destination.mkdir()
                    archive.extractall(destination)
                st.success("Results imported")
            except Exception as error:
                st.error(str(error))
    elif mode == "Process a video":
        st.caption("GPU processing requires Oscar, or another machine with CUDA and SAM 2 installed.")
        uploaded = st.file_uploader("Video", type=["mp4", "mov", "mkv", "avi", "webm"])
        prompts = st.text_input("Objects, separated by commas", "phone, wallet")
        checkpoint = st.text_input("SAM 2.1 Tiny checkpoint", "../checkpoints/sam2.1_hiera_tiny.pt")
        fps = st.number_input("Sampled frames per second", 1, 15, 5)
        seconds = st.number_input("Maximum processed seconds", 1, 120, 60)
        experimental = st.checkbox("Experimental appearance-based recovery", False)
        if st.button("Process footage", disabled=uploaded is None):
            try:
                import torch
                if not torch.cuda.is_available():
                    raise ValueError("No CUDA GPU here. Process on Oscar using the CLI, then import the result bundle on your Mac.")
                if not Path(checkpoint).is_file():
                    raise ValueError("Checkpoint file not found")
                labels = [s.strip() for s in prompts.split(",") if s.strip()]
                if not labels:
                    raise ValueError("Enter at least one object")
                from visual_memory.pipeline import Settings, run_pipeline
                from visual_memory.video import prepare
                destination = RUNS / ("video_" + uuid.uuid4().hex[:10])
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / ("input" + Path(uploaded.name).suffix)
                    path.write_bytes(uploaded.getbuffer())
                    message = st.empty()
                    with st.spinner("Processing video; keep this session open"):
                        prepare(path, destination, sample_fps=fps, max_seconds=seconds)
                        run_pipeline(destination, labels, checkpoint=Path(checkpoint),
                                     settings=Settings(recovery=experimental), progress=message.write)
                st.success("Processing completed. Choose the new run below.")
            except Exception as error:
                st.error(str(error))

runs = sorted(RUNS.glob("*/memory.json"))
if not runs:
    st.info("Import a processed result bundle, or process footage on a GPU machine.")
    st.stop()
selected = st.selectbox("Recording", runs, format_func=lambda p: p.parent.name)
run = selected.parent
memory = read_json(selected)
if memory.get("status") != "complete":
    st.error("This run is incomplete")
    st.stop()
if memory.get("duration_limit_reached"):
    st.info("Only the configured initial video segment was processed. Queries cover that segment.")
labels = memory["requested_objects"]
label = st.selectbox("Object", labels, key=f"label_{run.name}")
frames = memory["frames"]
ids = [f["frame_id"] for f in frames]
cutoff = st.select_slider("Observations available through frame", options=ids, value=ids[-1], key=f"frame_{run.name}")
known = [t for t in memory["targets"] if t["label"] == label and t["initialized_frame"] <= cutoff]
target = st.selectbox("Target instance", [None] + [t["track_id"] for t in known],
                      format_func=lambda value: "Ask if ambiguous" if value is None else f"Target {value}",
                      key=f"instance_{run.name}_{label}")
try:
    result = retrieve(memory, label, frame_id=cutoff, track_id=target)
    st.write(answer(result))
    left, right = st.columns(2)
    with left:
        current = next(f for f in frames if f["frame_id"] == cutoff)
        with Image.open(asset(run, current["image_path"])) as source:
            st.image(source.copy(), caption=f"Query frame {cutoff}", use_container_width=True)
    with right:
        if result["status"] == "found":
            st.image(render(run, result), caption=f"Stored observation: frame {result['sighting']['frame_id']}", use_container_width=True)
            st.download_button("Download retrieved observation", json.dumps(result, indent=2), "observation.json", "application/json")
    st.caption("Highlights are model predictions. No update does not prove physical absence. Current location is unknown.")
except Exception as error:
    st.error(str(error))

st.subheader("Ask about this recording")
st.caption("Without a language model, use the exact object name, e.g. 'Where was the phone at 5 seconds?'.")
model = st.text_input("Optional local Ollama model name", placeholder="Leave blank for literal object-name search")
question = st.chat_input("Where was the phone last seen?")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            intent = parse_question(question, labels, model=model.strip() or None, default_label=label)
            explicit_cutoff = intent.get("frame_id") is not None or intent.get("seconds") is not None
            response = retrieve(memory, intent["label"],
                                frame_id=intent.get("frame_id") if explicit_cutoff else cutoff,
                                seconds=intent.get("seconds"), track_id=intent.get("track_id"))
            st.write(answer(response))
            if response["status"] == "found":
                st.image(render(run, response), use_container_width=True)
        except Exception as error:
            st.error(str(error))
