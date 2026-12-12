"""Run with python -m streamlit run app.py."""
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import streamlit as st
from PIL import Image, ImageDraw

from visual_memory.chat import describe_frame, parse_question, pixel_position, position_lookup
from visual_memory.core import answer, asset, read_json, render, retrieve, write_json
from visual_memory.selection import resolve_selection

ROOT = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("VISUAL_MEMORY_RUNS", str(ROOT / "runs"))).resolve()
RUNS.mkdir(parents=True, exist_ok=True)
CHECKPOINT = os.environ.get("VISUAL_MEMORY_CHECKPOINT", str(ROOT.parent / "checkpoints/sam2.1_hiera_tiny.pt"))
DETECTION_MODEL = os.environ.get("VISUAL_MEMORY_DETECTION_MODEL", "qwen3-vl:8b-instruct")
DETECTION_URL = os.environ.get("VISUAL_MEMORY_OLLAMA_URL", "http://127.0.0.1:11436").rstrip("/")

st.set_page_config(page_title="Visual Memory", layout="wide")
st.markdown("<style>video { max-height: min(45vh, 360px); object-fit: contain; }</style>", unsafe_allow_html=True)
st.title("Where did I leave it?")

def new_run(prefix):
    return RUNS / f"{prefix}_{uuid.uuid4().hex[:10]}"

def frame_image(run, frame):
    with Image.open(asset(run, frame["image_path"])) as source:
        return source.convert("RGB")

def frame_label(frame):
    seconds = frame.get("time_seconds")
    return f"Frame {frame['frame_id']}" if seconds is None else f"{seconds:.3f} s · Frame {frame['frame_id']}"

def show_preview(image, caption, *, max_height=300):
    preview = image.copy()
    preview.thumbnail((640, max_height), Image.Resampling.LANCZOS)
    st.image(preview, caption=caption, width=preview.width)

def png_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

def open_result(path):
    st.session_state["recording"] = path / "memory.json"

def import_bundle(upload):
    with zipfile.ZipFile(upload) as archive:
        items = archive.infolist()
        if sum(i.file_size for i in items) > 2 * 1024**3 or len(items) > 10000:
            raise ValueError("Bundle exceeds the 2 GB or 10,000-file limit.")
        imported = json.loads(archive.read("memory.json"))
        if imported.get("status") != "complete" or not imported.get("frames"):
            raise ValueError("Choose a completed result bundle.")
        destination = new_run("import")
        for item in items:
            asset(destination, item.filename)
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Symlinks are not supported.")
        destination.mkdir()
        try:
            archive.extractall(destination)
        except Exception:
            shutil.rmtree(destination)
            raise
    return destination

with st.sidebar:
    st.header("Recording")
    mode = st.radio("Source", ["Open a result", "Upload a video", "Import a result bundle"])
    if mode == "Import a result bundle":
        upload = st.file_uploader("Result bundle", type=["zip"])
        if upload and st.button("Import results"):
            try:
                open_result(import_bundle(upload))
            except Exception as error:
                st.error(str(error))
    with st.expander("Chat settings"):
        model = st.text_input("Optional Ollama model", value=os.environ.get("VISUAL_MEMORY_CHAT_MODEL", ""),
                              help="With the field blank, chat uses object names and timestamps directly.")
        if model.strip():
            st.caption("Use a vision model for questions about what is visible in a frame.")

if mode == "Upload a video":
    with st.container():
        st.subheader("Track objects in a video")
        uploaded = st.file_uploader("Video", type=["mp4", "mov", "mkv", "avi", "webm"])
        labels_raw = st.text_input("Objects to track", placeholder="e.g. orange ball, wallet, phone",
                                   help="Separate multiple object names with commas.")
        labels = [part.strip() for part in labels_raw.split(",") if part.strip()]
        with st.expander("Processing settings"):
            cols = st.columns(2)
            fps = cols[0].number_input("Sample frames per second", 1, 30, 10)
            seconds = cols[1].number_input("Maximum seconds to process", 1, 120, 30)
            selection_mode = st.radio("Target selection", ["Automatic detection", "Manual box"], horizontal=True)
            checkpoint = st.text_input("SAM 2.1 Tiny checkpoint", CHECKPOINT)
            experimental = st.checkbox("Experimental appearance-based recovery", False)
        manual = selection_mode == "Manual box"

        def prepare_upload(destination):
            from visual_memory.video import prepare
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / ("input" + Path(uploaded.name).suffix.lower())
                path.write_bytes(uploaded.getbuffer())
                manifest = prepare(path, destination, sample_fps=fps, max_seconds=seconds)
                manifest["source_name"] = Path(uploaded.name).name
                write_json(destination / "manifest.json", manifest)
                shutil.copyfile(path, destination / ("source_video" + path.suffix))
                return manifest

        draft_key = None
        if manual and uploaded is not None:
            draft_key = (uploaded.name, hashlib.sha256(uploaded.getbuffer()).hexdigest(), fps, seconds)
            if st.button("Prepare frames"):
                draft = new_run("draft")
                with st.spinner("Preparing sampled frames"):
                    try:
                        manifest = prepare_upload(draft)
                        st.session_state["draft"] = (draft_key, draft, manifest)
                    except Exception as error:
                        shutil.rmtree(draft, ignore_errors=True)
                        st.error(str(error))
        draft_data = st.session_state.get("draft")
        ready_draft = bool(manual and draft_key and draft_data and draft_data[0] == draft_key)
        seed_options = {}
        valid_box = True
        if ready_draft:
            _, draft, manifest = draft_data
            frames = manifest["frames"]
            ids = list(range(len(frames)))
            frame_id = st.select_slider("Frame to initialize tracking", options=ids,
                                        format_func=lambda i: frame_label(frames[i]),
                                        key=f"seed_frame_{draft.name}") if len(ids) > 1 else 0
            seed_image = frame_image(draft, frames[frame_id])
            st.caption("Adjust the four box edges around the target. The preview updates as you edit.")
            left, right = st.columns(2)
            values = [column.number_input(label, min_value=0, max_value=maximum, value=initial, key=f"{draft.name}_{label}")
                      for column, label, maximum, initial in (
                          (left, "Left (x1)", seed_image.width, seed_image.width // 4),
                          (left, "Top (y1)", seed_image.height, seed_image.height // 4),
                          (right, "Right (x2)", seed_image.width, 3 * seed_image.width // 4),
                          (right, "Bottom (y2)", seed_image.height, 3 * seed_image.height // 4))]
            try:
                seed = resolve_selection(frames, frame_id, box=values)
            except ValueError as error:
                valid_box = False
                st.warning(str(error))
            else:
                ImageDraw.Draw(seed_image).rectangle(seed["box"], outline="cyan", width=3)
                seed_options = {"init_frame": frame_id, "init_box": seed["box"]}
            show_preview(seed_image, "Target selection preview")

        can_process = bool(uploaded and labels and (not manual or (ready_draft and valid_box and len(labels) == 1)))
        if manual and len(labels) > 1:
            st.info("Enter one object label for a manually selected target.")
        if st.button("Track objects", type="primary", disabled=not can_process):
            try:
                import torch
                if not torch.cuda.is_available():
                    raise ValueError("Start this app on an Oscar GPU node to track uploaded videos.")
                if not Path(checkpoint).is_file():
                    raise ValueError("Set the correct SAM 2.1 Tiny checkpoint in Processing settings.")
                if not manual:
                    try:
                        with urlopen(DETECTION_URL + "/api/tags", timeout=5) as response:
                            names = {m["name"] for m in json.load(response)["models"]}
                    except (OSError, ValueError, KeyError) as error:
                        raise ValueError(f"Start Ollama on this GPU node at {DETECTION_URL} to verify automatic detections.") from error
                    if DETECTION_MODEL not in names:
                        raise ValueError(f"Automatic detection needs {DETECTION_MODEL} installed on the Ollama server.")
                from visual_memory.pipeline import Settings, run_pipeline
                destination = new_run("video")
                progress = st.empty()
                with st.spinner("Tracking objects in the recording"):
                    if ready_draft:
                        shutil.copytree(draft, destination)
                    else:
                        prepare_upload(destination)
                    run_pipeline(destination, labels, checkpoint=Path(checkpoint),
                                 settings=Settings(recovery=experimental, **seed_options,
                                                   verification="off" if manual else "initialize",
                                                   verifier_model=DETECTION_MODEL, verifier_url=DETECTION_URL),
                                 progress=progress.caption)
                progress.empty()
                open_result(destination)
                if read_json(destination / "memory.json")["targets"]:
                    st.success("Tracking complete. Your recording is ready to query.")
                else:
                    st.warning("No matching object was confirmed in the processed frames.")
            except Exception as error:
                st.error(str(error))

runs = sorted(RUNS.glob("*/memory.json"), key=lambda p: p.stat().st_mtime, reverse=True)
if not runs:
    st.info("Choose Upload a video in the sidebar to start tracking.")
    st.stop()

def recording_label(path):
    try:
        source = read_json(path.parent / "manifest.json").get("source_name")
    except (OSError, ValueError):
        source = None
    return f"{source} · {path.parent.name}" if source else path.parent.name

selected = st.selectbox("Recording", runs, format_func=recording_label, key="recording")
run = selected.parent
memory = read_json(selected)
if memory.get("status") != "complete" or not memory.get("frames"):
    st.error("This run is incomplete.")
    st.stop()
if memory.get("duration_limit_reached"):
    st.info("Queries cover the processed segment of this recording.")

labels = memory["requested_objects"]
frames = {f["frame_id"]: f for f in memory["frames"]}
ids = list(frames)
object_column, time_column = st.columns([1, 2])
label = object_column.selectbox("Object", labels, key=f"label_{run.name}")
frame_key = f"frame_{run.name}"
cutoff = time_column.select_slider("Look back from", options=ids, value=ids[-1],
                                  format_func=lambda i: frame_label(frames[i]), key=frame_key,
                                  help="Find the last stored sighting at or before this frame.") if len(ids) > 1 else ids[0]
known = [t for t in memory["targets"] if t["label"] == label and t["initialized_frame"] <= cutoff]
target = None
if len(known) > 1:
    target = st.selectbox("Which instance?", [None] + [t["track_id"] for t in known],
                          format_func=lambda value: "Choose a target" if value is None else f"Target {value}",
                          key=f"instance_{run.name}_{label}")

def show_sighting(result):
    if result["status"] == "found":
        sighting = result["sighting"]
        show_preview(render(run, result), frame_label(sighting))

review_tab, chat_tab = st.tabs(["Review recording", "Ask about the video"])
with review_tab:
    result = retrieve(memory, label, frame_id=cutoff, track_id=target)
    left, right = st.columns(2)
    with left:
        st.markdown("**Video at selected time**")
        show_preview(frame_image(run, frames[cutoff]), frame_label(frames[cutoff]))
    with right:
        st.markdown("**Last stored sighting**")
        if result["status"] == "found":
            sighting = result["sighting"]
            evidence = render(run, result)
            show_preview(evidence, frame_label(sighting))
            st.caption(answer(result))
            if cutoff != sighting["frame_id"]:
                st.button("Show this frame on the left", on_click=st.session_state.__setitem__,
                          args=(frame_key, sighting["frame_id"]))
            with st.expander("Download evidence"):
                st.download_button("Full-size highlighted image", png_bytes(evidence),
                                   "sighting.png", "image/png")
                st.download_button("Original frame without highlight", png_bytes(frame_image(run, frames[sighting["frame_id"]])),
                                   "source_frame.png", "image/png")
                st.download_button("Observation data", json.dumps(result, indent=2),
                                   "observation.json", "application/json")
        else:
            st.info(answer(result))
    st.caption("Scrub ‘Look back from’ to see the sampled frames. The cyan highlight is the tracker’s prediction.")
    source_video = next((run / f"source_video{ext}" for ext in (".mp4", ".mov", ".mkv", ".avi", ".webm")
                         if (run / f"source_video{ext}").is_file()), None)
    if source_video is not None:
        with st.expander("Watch original video"):
            st.video(str(asset(run, source_video.name)))

with chat_tab:
    st.subheader("Ask about this recording")
    st.caption(f"Try “Where was the {label} last seen?”, “Show me frame {cutoff}”, or “What’s visible here?”")
    history = st.session_state.setdefault(f"chat_{run.name}", [])
    if history and st.button("Clear chat"):
        history.clear()

    def show_exchange(exchange):
        with st.chat_message("user"):
            st.write(exchange["question"])
        with st.chat_message("assistant"):
            st.write(exchange["reply"])
            if "display_frame" in exchange:
                frame = frames[exchange["display_frame"]]
                show_preview(frame_image(run, frame), frame_label(frame))
            if exchange.get("result"):
                show_sighting(exchange["result"])
            if exchange.get("fallback"):
                st.caption("Ollama was unavailable. Used saved evidence with literal search.")

    for exchange in history:
        show_exchange(exchange)
    question = st.chat_input("Ask about an object or a point in the recording")
    if question:
        exchange = {"question": question}
        prior = next((e["result"] for e in reversed(history) if e.get("result", {}).get("status") == "found"), None)
        recent_frame = next((e["display_frame"] if "display_frame" in e else e["result"]["query_frame"]
                             for e in reversed(history)
                             if "display_frame" in e or e.get("result", {}).get("query_frame") is not None), cutoff)
        prior_sighting = None
        if prior:
            sighting = prior["sighting"]
            prior_sighting = {"label": prior["label"], "track_id": prior["track_id"],
                              **{key: sighting.get(key) for key in ("frame_id", "time_seconds", "location")}}
        frame_request = re.fullmatch(
            r"(?:show(?: me)?|display|open|go to)\s+(?:the\s+)?frame\s+#?(\d+)[?.!]?",
            question.strip(),
            re.I,
        )
        visual_question = re.search(
            r"\b(?:what(?:['’]s| is| are| can (?:you|i) see| do you see)|describe)\b.*"
            r"\b(?:visible|see|shown|here|there|frame|image|scene|left|right|background|foreground|it)\b"
            r"|^\s*(?:what (?:can (?:you|i) see|do you see)|describe this)\s*[?.!]?\s*$"
            r"|^\s*what(?:['’]s| is)\s+(?:in front of|behind|next to)\b"
            r"|^\s*what\s+colou?r\b",
            question, re.I,
        )
        explicit_frame = re.search(r"\bframe\s+#?(\d+)\b", question, re.I)
        if frame_request:
            requested = int(frame_request[1])
            if requested in frames:
                exchange.update(reply=f"Here is frame {requested}.", display_frame=requested)
            else:
                exchange["reply"] = f"Frame {requested} is outside this recording. Choose a frame from {ids[0]} to {ids[-1]}."
        elif visual_question and position_lookup(question) is None:
            asks_about_sighting = re.search(r"\b(?:last (?:saw|seen|sighting)|stored sighting)\b", question, re.I)
            explicit_time = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b", question, re.I)
            requested = int(explicit_frame[1]) if explicit_frame else recent_frame
            time_error = None
            if not explicit_frame and explicit_time:
                seconds = float(explicit_time[1])
                timed = [frame for frame in frames.values() if frame.get("time_seconds") is not None]
                if not timed:
                    time_error = "This recording has no timestamps. Ask about a frame number instead."
                elif seconds < timed[0]["time_seconds"] or seconds > timed[-1]["time_seconds"]:
                    time_error = "That time is outside the processed recording."
                else:
                    requested = next(frame["frame_id"] for frame in reversed(timed) if frame["time_seconds"] <= seconds)
            elif not explicit_frame and asks_about_sighting and prior_sighting:
                requested = prior_sighting["frame_id"]
            if time_error:
                exchange["reply"] = time_error
            elif requested not in frames:
                exchange["reply"] = f"Frame {requested} is outside this recording. Choose a frame from {ids[0]} to {ids[-1]}."
            else:
                frame = frames[requested]
                exchange["display_frame"] = requested
                if model.strip():
                    try:
                        exchange["reply"] = describe_frame(
                            question, frame_image(run, frame), frame_id=requested, seconds=frame.get("time_seconds"),
                            model=model.strip(), history=history, prior_sighting=prior_sighting,
                        )
                    except (OSError, ValueError) as error:
                        exchange["reply"] = f"Here is frame {requested}. The vision model could not answer: {error}"
                else:
                    exchange["reply"] = f"Here is frame {requested}. Set a vision model under Chat settings for a description."
        else:
            default_label = prior["label"] if prior else label
            position_query = position_lookup(question)
            lookup = position_query or question
            if re.fullmatch(r"(?:and |what about )?(?:at )?(?:frame \d+|\d+(?:\.\d+)?\s*(?:seconds?|secs?))\??", question.strip(), re.I):
                lookup = f"Where was the {default_label} at " + re.sub(r"^(?:and |what about )?(?:at )?", "", question.strip(), flags=re.I)
            try:
                try:
                    intent = parse_question(lookup, labels, model=model.strip() or None, default_label=default_label,
                                            context={"query_frame": recent_frame, "last_sighting": prior_sighting})
                except (URLError, TimeoutError):
                    exchange["fallback"] = True
                    intent = parse_question(lookup, labels, default_label=default_label)
                explicit_cutoff = intent["frame_id"] is not None or intent["seconds"] is not None
                track_id = intent["track_id"]
                contextual = ((position_query is None and lookup != question)
                              or bool(re.search(r"\b(?:it|(?:my|the|this|that)\s+(?:object|target))\b", lookup, re.I)))
                if track_id is None and prior and intent["label"] == prior["label"] and contextual:
                    track_id = prior["track_id"]
                if track_id is None and intent["label"] == label:
                    track_id = target
                response = retrieve(memory, intent["label"], frame_id=intent["frame_id"] if explicit_cutoff else (recent_frame if contextual else cutoff),
                                    seconds=intent["seconds"], track_id=track_id)
                reply = answer(response)
                if position_query and response["status"] == "found" and response["sighting"].get("box") is not None:
                    reply += "\n\n" + pixel_position(response["sighting"])
                exchange.update(reply=reply, result=response)
            except (ValueError, OSError) as error:
                exchange["reply"] = str(error)
        history.append(exchange)
        show_exchange(exchange)
