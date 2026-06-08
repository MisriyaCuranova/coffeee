# Barista Order Verification — Complete Project Guide

> Auto-detects coffee drinks from barista video footage using a Vision Language Model (VLM).  
> No paid APIs. No credit card. Runs fully on your machine.

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [How It Works — Pipeline](#2-how-it-works--pipeline)
3. [Project Structure](#3-project-structure)
4. [Module Reference](#4-module-reference)
5. [Setup & Installation](#5-setup--installation)
6. [Running the App](#6-running-the-app)
7. [VLM Provider Options](#7-vlm-provider-options)
8. [Supported Drinks & Events](#8-supported-drinks--events)
9. [Configuration Reference](#9-configuration-reference)
10. [CLI Usage](#10-cli-usage)
11. [Sharing / Deploying](#11-sharing--deploying)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. What This Project Does

Upload a barista video → the system automatically:

- Extracts frames at a set interval (e.g. every 1–5 seconds)
- Runs a Vision Language Model on each frame to detect what's happening
- Builds a timestamped event timeline
- Segments the video into individual orders (split by `cup_handoff` events)
- Predicts which drink was made for each order
- Shows results live as the video is analyzed

**No expected drink is needed — it figures it out from the footage.**

Example output for a 30-second clip:

```
Order #1 — Americano       (Confidence: High)   00:00 → 00:08
Order #2 — Cappuccino      (Confidence: High)   00:09 → 00:28
```

---

## 2. How It Works — Pipeline

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI (app.py)                 │
│  Upload video  ──►  Select provider  ──►  Click Analyze  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              Frame Extraction (video_processor.py)       │
│  OpenCV seeks directly to target frames (fast seek)      │
│  → saves frame_0000.jpg, frame_0001.jpg …                │
│  → timestamps from frame_index / fps  (never from VLM)  │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              VLM Event Detection (vlm_analyzer.py)       │
│  Sends each frame + prompt to the chosen VLM provider    │
│  VLM returns JSON:  {"events": ["espresso_extraction"]}  │
│  Parsed → list of event strings per frame                │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              Timeline & Segmentation (rules.py)          │
│  collapse()        → deduplicate events, keep earliest   │
│  segment_orders()  → split on cup_handoff boundaries     │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              Drink Prediction (rules.py)                 │
│  predict_drink()   → scores every drink workflow         │
│  Score = matched required events / total required        │
│  Disqualified if any disqualifying event is present      │
│  Returns (drink_name, confidence)                        │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              Results (app.py + workflow.py)              │
│  Live cards per order  ·  Timeline  ·  Frame gallery     │
│  Download JSON  ·  Saved to results/                     │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Project Structure

```
barista_demo/
│
├── app.py                  Streamlit UI — live analysis frontend
├── workflow.py             Orchestration logic + CLI entry point
├── video_processor.py      Fast frame extraction with direct seeking
├── vlm_analyzer.py         VLM dispatch layer (mock/hf_local/hf_api/gemini)
├── rules.py                Drink workflows, events, prediction engine
├── config.py               All settings loaded from .env
├── yolo_hybrid.py          Optional YOLO-World zone detection layer
│
├── .env                    Your local secrets (never commit this)
├── .env.example            Template — copy to .env to get started
├── requirements.txt        All Python dependencies
│
├── docs/
│   └── PROJECT_GUIDE.md    This file
│
├── data/
│   ├── americano/          Place test clips here for CLI testing
│   ├── cappuccino/
│   └── latte/
│
├── uploads/                Videos saved here when uploaded via UI
├── frames/                 Extracted frames (overwritten each run)
└── results/                JSON result files saved per video
```

---

## 4. Module Reference

### `config.py`
Loads `.env` with `python-dotenv` and exposes every setting as a Python constant.  
All other modules import from here — change `.env` to reconfigure without touching code.

---

### `rules.py`
The knowledge base and logic engine. Contains:

| Symbol | Purpose |
|--------|---------|
| `ALL_EVENTS` | List of 15 detectable preparation event IDs |
| `EVENT_METADATA` | Visual description, icon, duration for each event |
| `DRINK_METADATA` | Category, temperature, shots, milk, cup size for each drink |
| `WORKFLOWS` | Per-drink required + disqualifying event sets (19 drinks) |
| `compare()` | Verify observed events against an expected drink |
| `predict_drink()` | Auto-predict drink from observed events via scoring |
| `segment_orders()` | Split timeline into per-order segments on `cup_handoff` |

**Prediction scoring:**
```
score = matched_required_events / total_required_events
```
- Score 1.0 → High confidence
- Score ≥ 0.5 → Medium confidence
- Score < 0.5 → Low confidence
- Any disqualifying event present → drink is excluded from candidates

---

### `video_processor.py`
Extracts frames by **seeking directly** to the target position using  
`cap.set(cv2.CAP_PROP_POS_FRAMES, idx)` — does **not** decode every frame in between.

For a 30 fps video with a 5-second interval this is ~150× faster than a sequential read loop.

---

### `vlm_analyzer.py`
Dispatches each frame to one of four providers. Provider is read from  
`os.environ["VLM_PROVIDER"]` on **every call** (live, not cached at import).

| Provider | How it works |
|----------|-------------|
| `hf_local` | Loads `SmolVLM-256M-Instruct` locally via `transformers`. Model downloads once (~500 MB), no key needed, no rate limits. |
| `hf_api` | Calls HuggingFace serverless Inference API. Needs a free read token. Rate-limited on free tier. Exponential backoff on 429s. |
| `gemini` | Calls Google Gemini via `google-generativeai`. Needs a free AI Studio key. |
| `mock` | Returns hardcoded events based on frame index. **Ignores the video.** Only for UI testing. |

The prompt sent to every VLM is built from `EVENT_METADATA` visual cues so the model  
knows exactly what to look for in each frame.

---

### `workflow.py`
Ties everything together. `analyze_order()` runs the full pipeline and returns a dict:

```json
{
  "order_id": "123",
  "expected_drink": "Cappuccino",
  "timeline": [{"time_sec": 0, "event": "espresso_extraction"}],
  "observed_events": ["espresso_extraction", "milk_steaming", "milk_pouring"],
  "status": "Match",
  "reason": "All expected steps observed, no disqualifying steps",
  "confidence": "High"
}
```

Also exposes a `__main__` entry point for CLI usage.

---

### `app.py`
Streamlit frontend. Key flow:

1. Sidebar: select provider, frame interval, API keys
2. Upload video → preview shown immediately
3. Click **▶ Start Live Analysis**
4. Frame-by-frame live display: current frame image + detected events badge
5. Live timeline builds on the right as events accumulate
6. Final order cards with drink metadata
7. Download result JSON

---

### `yolo_hybrid.py` *(optional)*
Uses Ultralytics YOLO-World to detect equipment zones in each frame.  
Call `should_run_vlm(frame)` → only run the VLM when a barista is near equipment.  
Reduces VLM calls on long videos with idle periods.

Equipment classes detected:  
espresso machine, portafilter, steam wand, milk pitcher, coffee cup, glass, blender,  
ice scoop, ice bucket, syrup bottle, cold brew tap, whipped cream dispenser, sauces, powder container, tamper.

---

## 5. Setup & Installation

### Prerequisites
- Python 3.10 or later
- `pip` (comes with Python)
- ~1 GB free disk (for the SmolVLM model, downloaded once)

### Step 1 — Clone or copy the project

```bash
# If using git
git clone <your-repo-url>
cd barista_demo

# Or just copy the folder to your machine
```

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> First install takes 3–5 minutes. `torch` alone is ~2 GB.

### Step 4 — Create your `.env` file

```bash
# Windows
copy .env.example .env

# Mac / Linux
cp .env.example .env
```

The default `.env` sets `VLM_PROVIDER=hf_local`. No keys needed for this mode.

---

## 6. Running the App

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

1. The sidebar defaults to **hf_local** — this reads your actual video
2. Upload a `.mp4`, `.mov`, or `.avi` barista clip
3. Adjust **Frame interval** (3–5 s is a good balance of speed vs accuracy)
4. Click **▶ Start Live Analysis**
5. Watch frames process live — each card shows the predicted drink

> **First run:** SmolVLM-256M (~500 MB) downloads automatically from HuggingFace.  
> This takes 1–3 minutes. Subsequent runs use the local cache instantly.

---

## 7. VLM Provider Options

| Provider | Key needed | Internet | Speed | Accuracy |
|----------|-----------|----------|-------|----------|
| `hf_local` | No | No (after first download) | ~3–10 s/frame on CPU | Good (256M model) |
| `hf_api` | Free HF token | Yes | ~1–3 s/frame | Better (7B model) |
| `gemini` | Free AI Studio key | Yes | ~1–2 s/frame | Best |
| `mock` | No | No | Instant | Fake — ignores video |

### Getting a free HuggingFace token (for `hf_api`)

1. Go to [huggingface.co](https://huggingface.co) → Sign up (free)
2. Settings → Access Tokens → New token → **Read** scope
3. Copy the token (starts with `hf_`)
4. Add to `.env`:  `HF_TOKEN=hf_xxxxxxxxxx`
5. In sidebar: select **hf_api**

### Getting a free Gemini key (for `gemini`)

1. Go to [aistudio.google.com](https://aistudio.google.com/apikey)
2. Create API key → copy it
3. Add to `.env`: `GEMINI_API_KEY=AIzaxxxxxxxx`
4. In sidebar: select **gemini**

### Upgrading the local model

Edit `.env` and set `HF_LOCAL_MODEL` to a larger model for better accuracy:

```
# More accurate, needs more RAM:
HF_LOCAL_MODEL=HuggingFaceTB/SmolVLM-500M-Instruct   # ~2 GB RAM
HF_LOCAL_MODEL=HuggingFaceTB/SmolVLM-Instruct        # ~4 GB RAM (2B params)
HF_LOCAL_MODEL=Qwen/Qwen2.5-VL-3B-Instruct           # ~6 GB RAM, needs GPU
```

---

## 8. Supported Drinks & Events

### Detectable Events (15)

| Event ID | What the VLM looks for |
|----------|----------------------|
| `espresso_extraction` | Single portafilter stream, dark crema |
| `double_shot_extraction` | Two streams / double portafilter |
| `milk_steaming` | Steam wand submerged, velvety swirl |
| `milk_frothing` | Steam wand at surface, large bubbles, foam doubling |
| `milk_pouring` | Pitcher tilted, milk flowing into cup |
| `water_adding` | Clear/hot liquid from tap or kettle |
| `ice_adding` | Ice cubes/crushed ice into cup |
| `syrup_adding` | Pump dispenser, thick coloured liquid |
| `whipped_cream_adding` | Pressurised canister, white swirl on top |
| `chocolate_drizzle` | Dark brown sauce zigzag over foam |
| `caramel_drizzle` | Amber sauce lattice over foam |
| `blending` | Blender running, icy vortex visible |
| `cold_brew_pouring` | Cold, dark coffee from jar/tap (no machine) |
| `powder_adding` | Green/brown/beige powder being spooned in |
| `cup_handoff` | Completed cup placed/handed to customer |

### Supported Drinks (19)

| Drink | Required Events | Disqualifying Events |
|-------|----------------|---------------------|
| Espresso | espresso_extraction | milk_steaming, milk_frothing, milk_pouring, water_adding, ice_adding |
| Double Espresso | double_shot_extraction | milk_steaming, milk_frothing, milk_pouring, water_adding, ice_adding |
| Americano | espresso_extraction, water_adding | milk_steaming, milk_frothing, milk_pouring, ice_adding |
| Long Black | espresso_extraction, water_adding | milk_steaming, milk_frothing, milk_pouring, ice_adding |
| Cappuccino | espresso_extraction, milk_steaming, milk_frothing, milk_pouring | ice_adding, cold_brew_pouring |
| Latte | espresso_extraction, milk_steaming, milk_pouring | milk_frothing, ice_adding |
| Flat White | double_shot_extraction, milk_steaming, milk_pouring | milk_frothing, ice_adding |
| Macchiato | espresso_extraction, milk_frothing | milk_pouring, water_adding, ice_adding |
| Cortado | double_shot_extraction, milk_steaming, milk_pouring | milk_frothing, whipped_cream_adding, ice_adding |
| Mocha | espresso_extraction, milk_steaming, milk_pouring, chocolate_drizzle | ice_adding |
| Caramel Macchiato | espresso_extraction, milk_steaming, milk_pouring, caramel_drizzle | ice_adding |
| Vanilla Latte | espresso_extraction, milk_steaming, milk_pouring, syrup_adding | ice_adding, milk_frothing |
| Iced Latte | espresso_extraction, milk_pouring, ice_adding | milk_steaming, milk_frothing |
| Iced Americano | espresso_extraction, water_adding, ice_adding | milk_steaming, milk_frothing, milk_pouring |
| Cold Brew | cold_brew_pouring | espresso_extraction, double_shot_extraction, milk_steaming |
| Frappuccino | espresso_extraction, ice_adding, blending, whipped_cream_adding | milk_steaming, milk_frothing |
| Matcha Latte | powder_adding, milk_steaming, milk_pouring | espresso_extraction, chocolate_drizzle |
| Hot Chocolate | powder_adding, milk_steaming, milk_pouring, chocolate_drizzle | espresso_extraction |
| Chai Latte | powder_adding, milk_steaming, milk_pouring | espresso_extraction, chocolate_drizzle |

---

## 9. Configuration Reference

All settings live in `.env`. Copy `.env.example` and edit.

```env
# Which VLM provider to use
VLM_PROVIDER=hf_local

# Local model (hf_local only) — downloaded once, no key needed
HF_LOCAL_MODEL=HuggingFaceTB/SmolVLM-256M-Instruct

# HuggingFace token (hf_api only) — free read token from huggingface.co
HF_TOKEN=

# Gemini API key (gemini only) — free key from aistudio.google.com
GEMINI_API_KEY=

# Gemini model name (gemini only)
GEMINI_MODEL=gemini-2.0-flash

# Extract one frame every N seconds (higher = faster but less accurate)
FRAME_INTERVAL_SECONDS=1

# Resize frames so the long edge is this many pixels before sending to VLM
FRAME_LONG_SIDE=768
```

### Recommended settings by use case

| Use case | `VLM_PROVIDER` | `FRAME_INTERVAL_SECONDS` |
|----------|---------------|--------------------------|
| Quick test, no setup | `mock` | 1 |
| Real analysis, offline | `hf_local` | 3–5 |
| Real analysis, best accuracy | `gemini` or `hf_api` | 2–3 |
| Long video (>5 min) | any | 5–10 |

---

## 10. CLI Usage

Analyze a single clip from the terminal without opening the browser:

```bash
python workflow.py <video_path> <order_id> <drink>

# Example
python workflow.py data/americano/clip.mp4 101 Americano
```

Output (JSON printed to stdout, also saved to `results/`):

```json
{
  "order_id": "101",
  "expected_drink": "Americano",
  "timeline": [
    {"time_sec": 0, "event": "espresso_extraction"},
    {"time_sec": 5, "event": "water_adding"}
  ],
  "observed_events": ["espresso_extraction", "water_adding"],
  "status": "Match",
  "reason": "All expected steps observed, no disqualifying steps",
  "confidence": "High"
}
```

---

## 11. Sharing / Deploying

### Share with another developer (same machine type)

1. Zip the entire `barista_demo/` folder  
2. **Exclude** before zipping:
   - `.env` (contains secrets)
   - `uploads/`, `frames/`, `results/` contents (runtime data)
   - `__pycache__/` folders
   - The HuggingFace model cache (`~/.cache/huggingface/`) — it re-downloads automatically
3. Recipient follows **Section 5** (Setup & Installation)

### `.gitignore` — if using Git

Create `barista_demo/.gitignore`:

```
.env
uploads/*
frames/*
results/*
__pycache__/
*.pyc
video/
```

### Deploy on a server / cloud VM

```bash
# Install system dependencies (Ubuntu/Debian)
sudo apt update && sudo apt install -y python3-pip python3-venv libgl1

# Then follow the normal setup steps
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env as needed

# Run (accessible on port 8501)
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

> For GPU servers: install the CUDA version of PyTorch first.  
> The model auto-detects CUDA and runs on GPU if available.

---

## 12. Troubleshooting

### Every result shows "Americano"
**Cause:** The sidebar was set to `mock` provider.  
**Fix:** In the sidebar, change **VLM Provider** to `hf_local`. If Analyze is clicked while on `mock`, the app now blocks with a warning.

### Analysis crashes with `IndexError: seg[0]`
**Cause:** Old code — fixed in current version.  
**Fix:** Pull the latest code. `segment_orders()` now never produces empty segments.

### Frame extraction is slow
**Cause:** Old code read every frame sequentially.  
**Fix:** Current `video_processor.py` uses `cap.set(cv2.CAP_PROP_POS_FRAMES)` to seek directly. Also increase **Frame interval** in the sidebar (3–5 s is fast enough for most drinks).

### Model download is slow / fails
The first download of SmolVLM-256M is ~500 MB from HuggingFace.  
- Check your internet connection
- On Windows, enable Developer Mode for symlink support (speeds up caching)
- Or set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` in `.env` to suppress the warning

### `torch_dtype` deprecation warning
**Fixed** in current version — uses `dtype=` parameter instead.

### Model loads but detects wrong events
SmolVLM-256M is a small model (256M parameters). For better accuracy:
- Increase `HF_LOCAL_MODEL` to `SmolVLM-500M-Instruct` or `SmolVLM-Instruct`
- Use `hf_api` with Qwen2.5-VL-7B (free serverless, 7B parameters)
- Use `gemini` provider (best accuracy, free tier)

### Port 8501 already in use
```bash
# Find and kill the process using the port
# Windows
netstat -ano | findstr :8501
taskkill /PID <pid> /F

# Mac / Linux
lsof -i :8501 | kill -9 <pid>
```

### `cv2` not found
```bash
pip install opencv-python
```

### `streamlit` not found
```bash
pip install streamlit
```

---

## Dependencies

```
streamlit>=1.30        Web UI framework
opencv-python>=4.8     Frame extraction and video handling
python-dotenv>=1.0     .env configuration loading
transformers>=4.45     HuggingFace model loading (hf_local)
torch>=2.2             PyTorch backend for transformers
accelerate>=0.30       Efficient model loading on CPU/GPU
pillow>=10.0           Image handling
huggingface_hub>=0.25  HuggingFace serverless API client (hf_api)
ultralytics>=8.2       YOLO-World zone detection (optional)
google-generativeai>=0.5  Gemini API client (optional)
```

---

*Built with Streamlit · HuggingFace Transformers · OpenCV · Python 3.13*
