# Visual Memory · Where Did I Leave It?

Upload a short video, name an object such as a phone or purse, and ask where it was last seen. The app returns the most recent accepted sighting at or before the time you choose, with a timestamp or frame number and a highlighted image you can compare against the recording.

## How it works

1. **Sample the video.** PyAV extracts frames and preserves their video timestamps.
2. **Find the target.** Grounding DINO proposes boxes for the object name. In automatic mode, Qwen3-VL checks candidate boxes before the app starts a track. You can also choose a box manually on a sampled frame.
3. **Track forward and store sightings.** SAM 2.1 propagates the mask through the sequence. The app records accepted observations and looks back to the latest one at or before the query point. An empty mask contributes no new sighting.
4. **Review the evidence.** Scrub the recording, compare the selected frame with the stored sighting, or ask the chat where an object was last seen. The chat uses the stored observations for location answers. With Qwen3-VL enabled, it can also describe a video frame.

Our project work includes the rules for accepting and retrieving observations, the checks for confusing initial detections and reappearances, and the UI for inspecting that evidence. The detector, tracker, and vision-language model use pretrained weights.

## Run the Streamlit demo on Oscar

Use an **NVIDIA GPU allocation** to process new uploads. The Streamlit app and Ollama run on the compute node. Open the app from your laptop through an SSH tunnel.

### 1. Get the code and a GPU

Run on the Oscar login node using your own account.

```bash
cd "$HOME/scratch"
git clone https://github.com/hilmangukiya18/visual-memory.git
cd visual-memory
interact -q gpu -g 1 -n 4 -m 32g -t 02:00:00
```

If you’re testing changes from an open pull request, check out its branch before installing.

### 2. Set up the environment once

Run on the GPU node from the repository root. If you already have a working project environment, activate it and reuse the installed dependencies. Set the checkpoint path and run the final environment check.

```bash
module load python/3.11.11-5e66
cd "$HOME/scratch/visual-memory"
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[gpu,ui]'
SAM2_BUILD_CUDA=0 python -m pip install 'git+https://github.com/facebookresearch/sam2.git'

mkdir -p checkpoints
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt \
  -o checkpoints/sam2.1_hiera_tiny.pt
export VISUAL_MEMORY_CHECKPOINT="$PWD/checkpoints/sam2.1_hiera_tiny.pt"
python -m visual_memory.cli doctor --checkpoint "$VISUAL_MEMORY_CHECKPOINT"
```

Check that the last command reports CUDA available, SAM 2 available, and the checkpoint found. Grounding DINO downloads its pretrained weights on the first automatic run.

### 3. Start Ollama and Streamlit

With the same environment active on the GPU node, run:

```bash
module load ollama
export OLLAMA_HOST=127.0.0.1:11436
export OLLAMA_MODELS="$HOME/scratch/visual-memory-models/ollama"
export VISUAL_MEMORY_OLLAMA_URL="http://$OLLAMA_HOST"
export VISUAL_MEMORY_DETECTION_MODEL=qwen3-vl:8b-instruct
export VISUAL_MEMORY_CHAT_MODEL=qwen3-vl:8b-instruct

mkdir -p "$OLLAMA_MODELS"
ollama serve > ollama.log 2>&1 &
```

Wait a few seconds. Check the server and the model before starting the app. The first pull is approximately 6 GB. If `ollama list` already shows the exact tag, skip the pull.

```bash
curl -fsS "$VISUAL_MEMORY_OLLAMA_URL/api/version"
ollama list
ollama pull qwen3-vl:8b-instruct
hostname -I
python -m streamlit run app.py --server.address 127.0.0.1 \
  --server.port 8502 --server.fileWatcherType none
```

Leave this terminal open. Copy the compute node’s current `172.20…` address from `hostname -I`.

### 4. Open the app from your laptop

In a separate **laptop** terminal, replace `YOUR_NETID` in both places and `GPU_IP` with the address printed by the GPU node.

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -J YOUR_NETID@ssh.ccv.brown.edu \
  -L 127.0.0.1:8502:127.0.0.1:8502 YOUR_NETID@GPU_IP
```

Keep the tunnel open and visit [http://127.0.0.1:8502](http://127.0.0.1:8502). If your allocation expires, request a new one, restart both services there, and tunnel to the new node address.

## Try one recording

1. Select **Upload a video** and choose a short MP4. A 2–5 second clip is a good first test.
2. Enter an object name, such as `cell phone`. In **Processing settings**, choose **Automatic detection** and start at **5 sampled frames per second**. Set **Maximum seconds to process** to cover your clip.
3. Click **Track objects**. When the run finishes, open **Review recording** and move **Look back from** to a moment when the object is hidden. Compare the selected frame with the highlighted last stored sighting.
4. In **Ask about the video**, try “Where was the cell phone last seen?” or “Show me frame 3.” With the Ollama model selected, try “What’s visible here?” If needed, use **Download evidence** to inspect the saved image and observation data.

If automatic detection struggles, choose **Manual box**, prepare frames, and mark the object on a frame where it is clearly visible. That path bypasses automatic candidate verification.

### View an existing result without a GPU

If a teammate has shared a completed result ZIP, you can run the viewer on your laptop from this package folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[ui]'
python -m streamlit run app.py --server.port 8502 --server.fileWatcherType none
```

Open [http://127.0.0.1:8502](http://127.0.0.1:8502) and choose **Import a result bundle**. Viewing and literal object queries work without Ollama. You can create a portable ZIP from a completed run with `python -m visual_memory.cli bundle --run runs/RUN_NAME --output result.zip`.

## What to check during testing

- Does the first highlighted region cover the intended object?
- While it’s hidden, does the returned sighting still point to the last visible portion of the clip?
- When it returns, does the sighting update to the same object? Watch for switches to nearby objects that look alike.

A sighting is evidence from a past frame. A missed detection, a brief appearance between sampled frames, or tracking drift can affect the result. Appearance-based recovery is experimental and starts disabled. For a bug report, share the object prompt, sample rate, query time or frame, expected result, and a screenshot if the footage is okay to share.

Keep model weights, environments, raw videos, datasets, logs, checkpoints, and generated runs out of Git. Share result bundles or sample media separately when you have permission.

## References

- [Brown CCV Oscar GPU guide](https://docs.ccv.brown.edu/oscar/gpu-computing/gpus)
- [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) and [SAM 2.1](https://github.com/facebookresearch/sam2)
- [Qwen3-VL on Ollama](https://ollama.com/library/qwen3-vl:8b-instruct)
- [HOOT benchmark](https://www.hootbenchmark.org/) for annotated occlusion examples
