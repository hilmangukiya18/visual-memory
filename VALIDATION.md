# Validation receipt

Command: `python3 -m unittest discover -s tests -v`

Result: **17 tests passed** in the development environment (Python 3.12, PyAV 19.0.2,
Streamlit 1.45.1). No skipped tests in this run.

Covered:

- Delayed target initialization and empty memory before first observation.
- Empty predicted masks preserve earlier sightings.
- Multiple categories and multiple-instance ambiguity without leaking future IDs.
- Category detections cannot silently create duplicate IDs while a same-category target is lost.
- Experimental recovery requires repeated confirmation and never backfills earlier memory.
- No-detection runs complete with explicit no-sighting results.
- Failed processing runs do not produce completed memory files.
- Frame/time boundaries, unknown frame rates, and portable asset paths.
- CLI bundle export and retrieval after moving the result to another location.
- Optional SLM output parsing, unknown objects, and invalid model-generated cutoffs (mock service).
- Actual synthetic video encoding/decoding, sampled presentation timestamps, variable frame rate,
  and 90-degree display-matrix rotation.
- Streamlit startup, frame selection, rendered retrieval, and literal chat with synthetic observations.

Not validated here:

- Actual Grounding DINO, SAM 2, or DINOv2 inference. This machine has no installed GPU stack.
- Multi-object SAM 2 state integration on Oscar.
- Accuracy or calibration of instance association/recovery thresholds.
- Live Ollama inference or performance on the user's Mac.
- Performance on a real new recording, challenging codecs, HDR, or unusual orientation metadata.

The original three-sequence HOOT results came from earlier scripts and must not be represented
as validation of this new multi-target implementation. Follow README section 2 for the first
Oscar integration check, then evaluate changed behavior separately.
