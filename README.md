# Visual Memory: Last-Known Object Location

This package adds a complete *implementation* of video ingestion, requested-object detection,
automatic target initialization, multiple-target forward tracking, event memory, timestamped
retrieval, a Streamlit viewer/uploader, and optional local language-model query parsing.
No model training is required. GPU inference must still be verified on Oscar; synthetic tests
do not establish detection, segmentation, or identity accuracy.

It is a separate package. Keep your existing scripts, HOOT evaluation, and frozen test results.
Do not claim that the old benchmark results measure this new multi-target/recovery implementation.

## 1. Install on Oscar

Extract the ZIP into your existing project directory so this file is at
`/oscar/scratch/hmanguki/visual-memory/visual_memory_complete/README.md`.

In an allocated GPU session:

```bash
module load python/3.11.11-5e66
cd /oscar/scratch/hmanguki/visual-memory
source .venv/bin/activate
export HF_HOME=/oscar/scratch/hmanguki/.cache/huggingface
export UV_CACHE_DIR=/oscar/scratch/hmanguki/.cache/uv
cd visual_memory_complete
uv pip install -e '.[gpu,ui]'
python -c 'import torch; from sam2.build_sam import build_sam2_video_predictor; print(torch.cuda.is_available())'
python -m visual_memory.cli doctor --checkpoint ../checkpoints/sam2.1_hiera_tiny.pt
```

This reuses your installed SAM 2 and CUDA-enabled PyTorch. If working in a new environment,
install PyTorch 2.6.0 and torchvision 0.21.0 from the official CUDA 12.6 wheel index first,
then install the existing SAM 2 repository with `SAM2_BUILD_CUDA=0`.

```bash
interact -q gpu -g 1 -n 4 -m 32g -t 02:00:00
```

Run the environment activation after allocation. A terminated GPU session must be replaced;
it does not require reinstalling your environment. The code defaults to six target IDs and
a 60-second initial segment at five sampled frames/second. Lower the number of targets or
sampling rate if memory/latency is excessive. These are prototype resource limits.

## 2. First integration check: existing lemon frames

Use a new run directory, separate from your original evaluated results:

```bash
python -m visual_memory.cli import-frames \
  --sequence ../data/HOOT/lemon/003 --run runs/lemon_integration

python -m visual_memory.cli process \
  --run runs/lemon_integration --objects lemon \
  --checkpoint ../checkpoints/sam2.1_hiera_tiny.pt

python -m visual_memory.cli query \
  --run runs/lemon_integration --object lemon --frame 29
```

This proves the new model adapters run together only after you run it successfully on Oscar.
Frame-sequence import keeps timestamps unknown: no guessed FPS or invented wall-clock times.
The memory rule is the existing nonempty-mask baseline. Exact prediction agreement with the
old tracker must be checked; multi-target state management and JPEG input are implementation changes.

## 3. New footage, one command per stage

These commands are ready for later use; finishing the implementation does not require recording
a new video immediately. Uploaded footage may contain personal information; this package uses
local inference and does not upload videos to an external model API.

```bash
python -m visual_memory.cli prepare \
  --video /path/to/desk.mp4 --run runs/desk_001 \
  --sample-fps 5 --max-seconds 60

python -m visual_memory.cli process \
  --run runs/desk_001 --objects phone wallet 'water bottle' \
  --checkpoint ../checkpoints/sam2.1_hiera_tiny.pt

python -m visual_memory.cli query \
  --run runs/desk_001 --object phone --seconds 12
```

Quotes preserve multiword prompts. Do not separate prompts with periods in the CLI.
If several phones are tracked, retrieval asks for a target ID. Repeat with `--target-id 2`.
The IDs identify model tracks, not ownership or proven identity.

The manifest records actual decoded frame timestamps relative to the first video frame.
The sampling schedule can miss brief appearances. Boxes refer to the saved/resized image,
not the original full-resolution footage. Only right-angle display rotation is supported;
verify phone-video orientation in the first frame. HDR tone mapping is not implemented.

## 4. Optional appearance-based recovery

Recovery is disabled by default. SAM 2 may recover on its own without detector corrections.
Opt-in recovery uses a frozen DINOv2 crop embedding from initial detection, same-category
candidates, cosine threshold, competing-candidate/target margins, and two consecutive
spatially consistent detector observations. It can still confuse similar objects.

```bash
python -m visual_memory.cli process \
  --run runs/prepared_recovery_experiment --objects phone \
  --checkpoint ../checkpoints/sam2.1_hiera_tiny.pt \
  --recovery --recovery-similarity 0.7
```

The prepared run must be fresh; already processed runs cannot be overwritten.
The defaults 0.7/0.05/two confirmations are experimental engineering choices, not calibrated
thresholds. Tune only on development footage; use new held-out footage to evaluate changes.
Your previously inspected plant sequence is unsuitable as a new untouched test for further tuning.
Recovery confirmations never backfill an earlier memory snapshot.

An unmatched detection with the same category as a lost target is deliberately left unresolved
instead of creating an assumed new instance. This prevents automatic duplicate IDs, but means
a genuinely new same-category object may not initialize until ambiguity is resolved.

Optional `--min-component-area 2` removes isolated pixels. Default 1 preserves raw masks.
Cleanup changes geometry, not evidence of physical presence, and can remove legitimate tiny regions.

## 5. Portable result bundle and Mac interface

On Oscar:

```bash
python -m visual_memory.cli bundle \
  --run runs/lemon_integration --output lemon_integration.zip
```

Copy the ZIP to your Mac. It includes sampled images, predicted masks, manifest, detections,
and memory with relative paths. Original footage and weights are not included.

On your Mac, extract this source package and create a separate viewer environment:

```bash
cd visual_memory_complete
python3 -m venv .viewer-venv
source .viewer-venv/bin/activate
python -m pip install -e '.[ui]'
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://localhost:8501 and choose **Import a result bundle**. Upload the result ZIP.
Choose a recording, object, optional target ID, and query-frame cutoff. The interface shows
the query frame alongside the past highlighted observation.

The same interface supports direct video upload/processing if run on an allocated CUDA machine
with the GPU dependencies and SAM 2 installed. The Mac viewer does not run CUDA inference.
For the simplest Oscar-to-Mac workflow use the CLI and result bundles; no public server is needed.

## 6. Chat and optional small language model

Without a language model, chat supports literal configured labels and explicit cutoffs:
`Where was the phone at 5 seconds?`, `show phone at frame 20`, `phone target 2`.
The selected frame is used when no cutoff is stated. This fallback is not an SLM.

For local SLM use, install Ollama on the machine serving the viewer, pull a compatible small
instruction model, and enter its installed model name in the interface. No model is bundled
or automatically downloaded by this package. Model choice depends on your Mac's RAM and OS.
Ollama's local service must be available at http://127.0.0.1:11434.

One small example is `qwen2.5:1.5b` (about a 986 MB model download; runtime memory is higher).
If Ollama is already installed and running, download it with:

```bash
ollama pull qwen2.5:1.5b
```

Then enter `qwen2.5:1.5b` in the model field. Current Ollama macOS releases require macOS 14
or newer; Apple M-series Macs use CPU/GPU acceleration, and Intel Macs use CPU inference.
Check your own OS and memory before installation. See https://docs.ollama.com/macos and
https://ollama.com/library/qwen2.5:1.5b. This example is not bundled or benchmarked here.

The SLM parses structured intent only: label, target ID, and optional timestamp/frame.
The application validates the intent and runs retrieval. Final factual wording is deterministic
from memory; the model never invents a timestamp, frame path, location, or sighting.
Unknown objects return a 'not processed' response. Unsupported or ambiguous language may require
rephrasing. This is single-turn querying, not an unrestricted conversational assistant.

## 7. Tests and honest completion criteria

```bash
python -m unittest discover -s tests -v
```

Tests cover delayed initialization, no detection, multiple instances, ambiguity, empty-mask memory,
identity-unresolved detection handling, recovery confirmation, no future leakage, portable paths,
failed-run handling, query bounds, and real video decoding/timestamp sampling with synthetic footage.
They use fake detector/SAM adapters. They do not download weights or validate actual GPU inference.

Before declaring the final project complete:

1. Run the lemon integration check on Oscar; inspect masks and initialization.
2. Import its result ZIP on the Mac; test frame selection and literal chat.
3. Verify two target IDs on footage containing multiple requested objects.
4. Verify a real video's timestamps, orientation, missing-target behavior, and exported retrieval.
5. If enabling recovery or an SLM, test them separately and report their limitations.

`memory.partial.json` is a progress/failure record, never a completed result. No resume is
implemented: after an interrupted model run, prepare a fresh run rather than manually deleting
the failure marker. All existing research data stays outside these new run directories.

## Source map

* `visual_memory/video.py`: video preparation and frame-only import.
* `visual_memory/models.py`: Grounding DINO, SAM 2, and DINOv2 adapters.
* `visual_memory/pipeline.py`: target lifecycle, optional recovery, observation logging.
* `visual_memory/core.py`: causal queries, ambiguity, portable assets, evidence rendering.
* `visual_memory/chat.py`: literal query parsing and optional Ollama structured intent.
* `visual_memory/cli.py`: prepare/import/process/query/export commands.
* `app.py`: upload, local viewer, retrieval, and chat interface.

## Upstream references

* Grounding DINO: https://huggingface.co/docs/transformers/v4.56.2/en/model_doc/grounding-dino
* SAM 2: https://github.com/facebookresearch/sam2
* DINOv2: https://huggingface.co/facebook/dinov2-small
* PyAV: https://pyav.org/docs/stable/api/time.html
* Ollama structured outputs: https://docs.ollama.com/capabilities/structured-outputs

Keep upstream model and dataset citations/licenses in your final project report.

## Downloadable review example

[Download the processed lemon example](https://github.com/hilmangukiya18/visual-memory/releases/download/review-demo-v1/lemon_fixed_v2.zip).

Run the local viewer and import this ZIP. Query frame 29 should retrieve
the sighting at frame 23. No GPU is required to view this example.

The example contains frames from HOOT, sequence lemon/003:
https://www.hootbenchmark.org/

Dataset license: Creative Commons Attribution-NonCommercial-ShareAlike 4.0:
https://creativecommons.org/licenses/by-nc-sa/4.0/

Reference: Gozde Sahin and Laurent Itti, “HOOT: Heavy Occlusions in
Object Tracking Benchmark,” WACV 2023.
