# Start here

The ZIP contains editable source, not model weights or data. Extract it alongside your existing
scripts. It does not replace your original evaluated implementation.

## On Oscar, inside an active GPU allocation

```bash
module load python/3.11.11-5e66
cd /oscar/scratch/hmanguki/visual-memory
source .venv/bin/activate
export HF_HOME=/oscar/scratch/hmanguki/.cache/huggingface
export UV_CACHE_DIR=/oscar/scratch/hmanguki/.cache/uv

# Extract the source ZIP here first, then:
cd visual_memory_complete
uv pip install -e '.[gpu,ui]'
python -m visual_memory.cli doctor --checkpoint ../checkpoints/sam2.1_hiera_tiny.pt
```

If CUDA is unavailable, request a session with
`interact -q gpu -g 1 -n 4 -m 32g -t 02:00:00`, then repeat module loading and activation.

## First check, using your existing lemon dataset

```bash
python -m visual_memory.cli import-frames \
  --sequence ../data/HOOT/lemon/003 --run runs/lemon_integration

python -m visual_memory.cli process \
  --run runs/lemon_integration --objects lemon \
  --checkpoint ../checkpoints/sam2.1_hiera_tiny.pt

python -m visual_memory.cli query \
  --run runs/lemon_integration --object lemon --frame 29
```

Run these before trying new footage. Actual GPU integration has not been tested in the source
authoring environment. If it fails, keep the traceback and the original run for diagnosis.

Read README.md for video upload, multiple objects, optional recovery, result bundles, Mac viewer,
and local small-language-model setup. Read VALIDATION.md for what was actually tested.
