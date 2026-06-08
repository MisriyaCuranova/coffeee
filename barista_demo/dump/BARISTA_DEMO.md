# Barista Order Verification — Full Project Reference

**Auto-detects coffee drinks from barista video using a Vision Language Model.**  
No paid APIs · No credit card · Fully local or free cloud · Python 3.10+

---

## Table of Contents

- [Overview](#overview)
- [Pipeline Architecture](#pipeline-architecture)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the App](#running-the-app)
- [VLM Providers](#vlm-providers)
- [All Supported Drinks](#all-supported-drinks)
- [All Detectable Events](#all-detectable-events)
- [Module Breakdown](#module-breakdown)
- [Configuration `.env`](#configuration-env)
- [CLI Usage](#cli-usage)
- [How Drink Prediction Works](#how-drink-prediction-works)
- [YOLO Hybrid Layer](#yolo-hybrid-layer)
- [Sharing the Project](#sharing-the-project)
- [Troubleshooting](#troubleshooting)
- [Dependencies](#dependencies)

---

## Overview

Upload a barista video — the system:

1. Extracts frames by **seeking directly** (fast, no decoding waste)
2. Sends each frame to a **Vision Language Model** with a structured prompt
3. VLM returns JSON `{"events": ["espresso_extraction", "milk_steaming"]}`
4. Builds a **timestamped event timeline**
5. **Segments** into individual orders on `cup_handoff` events
6. **Scores** every drink workflow → predicts the drink with confidence
7. Shows everything **live** in the browser as it processes

No expected drink required — fully automatic.

**Sample output for a 30-second video:**
```
Order #1 — Americano       High confidence    00:00 → 00:08
Order #2 — Cappuccino      High confidence    00:09 → 00:28
```

---

## Pipeline Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         Streamlit UI  (app.py)                   │
│   Upload video  →  Choose provider  →  Click ▶ Start Analysis    │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                  Frame Extraction  (video_processor.py)           │
│                                                                  │
│  cap.set(CAP_PROP_POS_FRAMES, idx)  ← seeks directly             │
│  Only decodes the frames we need — NOT every frame in between    │
│                                                                  │
│  Output: frame_0000.jpg, frame_0001.jpg …                        │
│  Timestamp = frame_index / fps  (never from VLM)                 │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                 VLM Event Detection  (vlm_analyzer.py)            │
│                                                                  │
│  Provider selected live from os.environ["VLM_PROVIDER"]          │
│                                                                  │
│  hf_local  →  SmolVLM-256M on your CPU (no key, no cost)         │
│  hf_api    →  HF Inference API (free token)                      │
│  gemini    →  Google Gemini free tier (free key)                 │
│  mock      →  Canned events, ignores video (testing only)        │
│                                                                  │
│  Prompt built from EVENT_METADATA visual cues                    │
│  VLM returns: {"events": ["espresso_extraction"]}                │
│  _parse() strips fences, validates against ALL_EVENTS            │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│               Timeline & Segmentation  (rules.py)                │
│                                                                  │
│  collapse()         deduplicate events, keep earliest timestamp  │
│  segment_orders()   split on cup_handoff → one list per order    │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                 Drink Prediction  (rules.py)                      │
│                                                                  │
│  predict_drink(observed_events)                                   │
│    score = matched_required / total_required                     │
│    disqualified if any disqualifying event present               │
│    returns (drink_name, confidence)                              │
└─────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                     Results  (app.py)                             │
│                                                                  │
│  Live order cards  ·  Timestamped timeline  ·  Frame gallery     │
│  Download JSON  ·  Auto-saved to results/<video>_result.json     │
└──────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
barista_demo/
│
├── app.py                ← Streamlit UI, live frame-by-frame display
├── config.py             ← All settings, loaded from .env
├── rules.py              ← Events, drinks, workflows, prediction engine
├── video_processor.py    ← Fast frame extraction using direct seeking
├── vlm_analyzer.py       ← VLM dispatch: mock / hf_local / hf_api / gemini
├── workflow.py           ← Full pipeline orchestration + CLI entry point
├── yolo_hybrid.py        ← Optional YOLO-World zone detection layer
│
├── .env                  ← Your secrets (never share/commit this)
├── .env.example          ← Template — copy to .env
├── .gitignore            ← Excludes .env, uploads, frames, results, venv
├── requirements.txt      ← All Python dependencies
│
├── docs/
│   └── PROJECT_GUIDE.md  ← Detailed developer guide
│
├── dump/
│   └── BARISTA_DEMO.md   ← This file
│
├── data/
│   ├── americano/        ← Drop test clips here for CLI testing
│   ├── cappuccino/
│   └── latte/
│
├── uploads/              ← Videos saved here on upload (runtime)
├── frames/               ← Extracted frames, overwritten each run
└── results/              ← JSON result files, one per video
```

---

## Setup & Installation

### Requirements
- Python 3.10 or later  
- pip  
- ~1 GB disk for model cache (downloaded once on first run)

---

### Step 1 — Get the project

```bash
# via git
git clone <repo-url>
cd barista_demo

# or just copy/unzip the folder
```

---

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python -m venv venv
source venv/bin/activate
```

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> Takes 3–5 minutes on first install. PyTorch is ~2 GB.

---

### Step 4 — Create `.env`

```bash
# Windows
copy .env.example .env

# Mac / Linux
cp .env.example .env
```

The default `.env` sets `VLM_PROVIDER=hf_local`. No API key needed for this.

---

## Running the App

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

| Step | What to do |
|------|-----------|
| 1 | Sidebar defaults to **hf_local** — leave it |
| 2 | Upload `.mp4`, `.mov`, or `.avi` |
| 3 | Set **Frame interval** to 3–5 s for a good speed/accuracy balance |
| 4 | Click **▶ Start Live Analysis** |
| 5 | Watch frames process live — results appear as each frame is analyzed |
| 6 | Download result JSON at the bottom |

> **First run only:** SmolVLM-256M (~500 MB) auto-downloads from HuggingFace.  
> Takes 1–3 minutes. Cached after that — instant on next run.

---

## VLM Providers

| Provider | Key needed | Internet needed | Speed (CPU) | Accuracy |
|----------|-----------|-----------------|-------------|----------|
| `hf_local` | No | No (after download) | 3–10 s/frame | Good |
| `hf_api` | Free HF token | Yes | 1–3 s/frame | Better |
| `gemini` | Free AI Studio key | Yes | 1–2 s/frame | Best |
| `mock` | No | No | Instant | **Fake — ignores video** |

> **Never use `mock` for real analysis.** It returns hardcoded canned events based on  
> frame index and will always show the same drinks regardless of your video.  
> The app blocks analysis and shows a warning if `mock` is selected.

### Getting a free HuggingFace token (hf_api)

1. [huggingface.co](https://huggingface.co) → Sign up → Settings → Access Tokens
2. New token → **Read** scope → Copy it (`hf_...`)
3. Add to `.env`: `HF_TOKEN=hf_xxxxxxxxxx`
4. Select **hf_api** in sidebar

### Getting a free Gemini key (gemini)

1. [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
2. Create API key → copy
3. Add to `.env`: `GEMINI_API_KEY=AIzaxxxxxxxxxx`
4. Select **gemini** in sidebar

### Upgrading the local model (hf_local)

Edit `.env`:
```
HF_LOCAL_MODEL=HuggingFaceTB/SmolVLM-500M-Instruct    # ~2 GB RAM
HF_LOCAL_MODEL=HuggingFaceTB/SmolVLM-Instruct         # ~4 GB RAM (2B)
HF_LOCAL_MODEL=Qwen/Qwen2.5-VL-3B-Instruct            # ~6 GB RAM, GPU recommended
```

---

## All Supported Drinks

| # | Drink | Category | Temp | Shots | Milk |
|---|-------|----------|------|-------|------|
| 1 | Espresso | Espresso | Hot | 1 | None |
| 2 | Double Espresso | Espresso | Hot | 2 | None |
| 3 | Americano | Espresso + Water | Hot | 1 | None |
| 4 | Long Black | Espresso + Water | Hot | 2 | None |
| 5 | Cappuccino | Espresso + Milk | Hot | 1 | Whole milk ~67% |
| 6 | Latte | Espresso + Milk | Hot | 1 | Whole milk ~75% |
| 7 | Flat White | Espresso + Milk | Hot | 2 | Whole milk ~67% |
| 8 | Macchiato | Espresso + Foam | Hot | 1 | Foam only ~10% |
| 9 | Cortado | Espresso + Milk | Hot | 2 | Whole milk ~50% |
| 10 | Mocha | Espresso + Milk + Chocolate | Hot | 1 | Whole milk ~60% |
| 11 | Caramel Macchiato | Espresso + Milk + Syrup | Hot | 1 | Whole milk ~60% |
| 12 | Vanilla Latte | Espresso + Milk + Syrup | Hot | 1 | Whole milk ~70% |
| 13 | Iced Latte | Espresso + Milk (Iced) | Iced | 1 | Whole/oat milk ~70% |
| 14 | Iced Americano | Espresso + Water (Iced) | Iced | 1 | None |
| 15 | Cold Brew | Cold Brew | Iced | 0 | Optional |
| 16 | Frappuccino | Blended | Frozen | 1 | Whole milk ~40% |
| 17 | Matcha Latte | Non-Espresso | Hot/Iced | 0 | Oat/whole milk ~80% |
| 18 | Hot Chocolate | Non-Espresso | Hot | 0 | Whole milk ~80% |
| 19 | Chai Latte | Non-Espresso | Hot/Iced | 0 | Oat/whole milk ~75% |

### Drink workflows (required → disqualifying)

```
Espresso           required: espresso_extraction
                   disqualifying: milk_steaming, milk_frothing, milk_pouring, water_adding, ice_adding

Double Espresso    required: double_shot_extraction
                   disqualifying: milk_steaming, milk_frothing, milk_pouring, water_adding, ice_adding

Americano          required: espresso_extraction, water_adding
                   disqualifying: milk_steaming, milk_frothing, milk_pouring, ice_adding

Long Black         required: espresso_extraction, water_adding
                   disqualifying: milk_steaming, milk_frothing, milk_pouring, ice_adding

Cappuccino         required: espresso_extraction, milk_steaming, milk_frothing, milk_pouring
                   disqualifying: ice_adding, cold_brew_pouring

Latte              required: espresso_extraction, milk_steaming, milk_pouring
                   disqualifying: milk_frothing, ice_adding, cold_brew_pouring

Flat White         required: double_shot_extraction, milk_steaming, milk_pouring
                   disqualifying: milk_frothing, ice_adding

Macchiato          required: espresso_extraction, milk_frothing
                   disqualifying: milk_pouring, water_adding, ice_adding

Cortado            required: double_shot_extraction, milk_steaming, milk_pouring
                   disqualifying: milk_frothing, whipped_cream_adding, ice_adding

Mocha              required: espresso_extraction, milk_steaming, milk_pouring, chocolate_drizzle
                   disqualifying: ice_adding, cold_brew_pouring

Caramel Macchiato  required: espresso_extraction, milk_steaming, milk_pouring, caramel_drizzle
                   disqualifying: ice_adding

Vanilla Latte      required: espresso_extraction, milk_steaming, milk_pouring, syrup_adding
                   disqualifying: ice_adding, milk_frothing

Iced Latte         required: espresso_extraction, milk_pouring, ice_adding
                   disqualifying: milk_steaming, milk_frothing

Iced Americano     required: espresso_extraction, water_adding, ice_adding
                   disqualifying: milk_steaming, milk_frothing, milk_pouring

Cold Brew          required: cold_brew_pouring
                   disqualifying: espresso_extraction, double_shot_extraction, milk_steaming

Frappuccino        required: espresso_extraction, ice_adding, blending, whipped_cream_adding
                   disqualifying: milk_steaming, milk_frothing

Matcha Latte       required: powder_adding, milk_steaming, milk_pouring
                   disqualifying: espresso_extraction, double_shot_extraction, chocolate_drizzle

Hot Chocolate      required: powder_adding, milk_steaming, milk_pouring, chocolate_drizzle
                   disqualifying: espresso_extraction, double_shot_extraction

Chai Latte         required: powder_adding, milk_steaming, milk_pouring
                   disqualifying: espresso_extraction, double_shot_extraction, chocolate_drizzle
```

---

## All Detectable Events

| Event ID | Label | What the VLM looks for | Typical duration |
|----------|-------|----------------------|-----------------|
| `espresso_extraction` | Espresso Extraction | Single portafilter stream, dark crema into demitasse | 20–30 s |
| `double_shot_extraction` | Double Shot Extraction | Two side-by-side streams or wide double-spout portafilter | 25–35 s |
| `milk_steaming` | Milk Steaming | Steam wand submerged, milk swirling, velvety microfoam, no large bubbles | 20–40 s |
| `milk_frothing` | Milk Frothing | Steam wand at surface, loud hissing, large bubbles, foam volume doubling | 15–30 s |
| `milk_pouring` | Milk Pouring | Pitcher tilted, steady stream into cup, latte art may appear | 5–10 s |
| `water_adding` | Water Adding | Clear/hot liquid from machine tap, kettle or urn — no milk, steam rising | 5–15 s |
| `ice_adding` | Ice Adding | Ice cubes/crushed ice scooped into a cup — clinking sound | 3–8 s |
| `syrup_adding` | Syrup Adding | Pump dispenser pressed, thick coloured syrup into cup before other ingredients | 3–6 s |
| `whipped_cream_adding` | Whipped Cream | Pressurised canister, white cream swirl mounding above rim | 3–6 s |
| `chocolate_drizzle` | Chocolate Drizzle | Dark brown sauce zigzag/spiral over foam or cream | 2–5 s |
| `caramel_drizzle` | Caramel Drizzle | Golden-amber sauce lattice/crosshatch over foam or cream | 2–5 s |
| `blending` | Blending | Blender running, icy vortex visible through jar, loud motor | 10–20 s |
| `cold_brew_pouring` | Cold Brew Pouring | Room-temp dark coffee from mason jar/toddy container/tap — no machine | 5–10 s |
| `powder_adding` | Powder Adding | Green (matcha), brown (cocoa/chai), beige (turmeric) powder spooned in | 5–10 s |
| `cup_handoff` | Cup Handoff | Completed cup placed on counter or handed to customer with lid/saucer | 2–4 s |

---

## Module Breakdown

### `app.py` — Streamlit Frontend

- **Sidebar:** provider selector (hf_local first/default), frame interval slider, API key inputs
- **Upload:** video preview shown immediately after upload
- **Analysis flow:**
  1. Blocks if `mock` is selected — shows warning
  2. Shows active provider banner (`Running analysis with: hf_local`)
  3. Extracts frames (progress shown)
  4. Pre-loads VLM model with spinner
  5. Per-frame loop: shows frame image, event badge, live timeline, live prediction
  6. Final order cards with full drink metadata (category, temp, shots, milk, cup size, description)
  7. Per-order expandable detail tables
  8. Frame thumbnail gallery (up to 10 evenly-spaced)
  9. Download JSON button

---

### `config.py` — Settings

Calls `load_dotenv()` at import. Exposes every setting as a Python constant. All modules import from here.

Key constants: `VLM_PROVIDER`, `HF_LOCAL_MODEL`, `HF_API_MODEL`, `HF_TOKEN`, `DEVICE`, `GEMINI_MODEL`, `GEMINI_API_KEY`, `FRAME_INTERVAL_SECONDS`, `FRAME_LONG_SIDE`, `UPLOADS_DIR`, `FRAMES_DIR`, `RESULTS_DIR`

---

### `rules.py` — Knowledge Base & Logic

| Symbol | Type | Purpose |
|--------|------|---------|
| `ALL_EVENTS` | `list[str]` | 15 detectable event IDs |
| `EVENT_METADATA` | `dict` | Visual cue, icon, duration per event |
| `DRINK_METADATA` | `dict` | Category, temp, shots, milk, cup_ml, description per drink |
| `WORKFLOWS` | `dict` | required + disqualifying event sets per drink |
| `compare(drink, events)` | `func` | Verify events against expected drink → (status, reason, confidence) |
| `predict_drink(events)` | `func` | Auto-score all workflows → (best_drink, confidence) |
| `segment_orders(timeline)` | `func` | Split timeline on cup_handoff → list of per-order event lists |

---

### `video_processor.py` — Frame Extraction

```python
extract_frames(video_path, output_dir, every_n_seconds) -> list[{"time_sec", "frame_path"}]
```

Uses `cap.set(cv2.CAP_PROP_POS_FRAMES, idx)` to **seek directly** to each target frame.  
Only decodes the frames it keeps — not every frame in between.  
Speed improvement vs sequential read: **10–30× faster** on real compressed video.

Also resizes frames so the long edge = `FRAME_LONG_SIDE` (default 768 px) before saving as JPEG quality 85.

---

### `vlm_analyzer.py` — VLM Dispatch

```python
detect_events_in_frame(frame_path) -> list[str]
build_timeline(frames) -> list[{"time_sec", "event"}]
```

`VLM_PROVIDER` is read from `os.environ` on **every call** — never cached at import. This means the sidebar provider change takes effect immediately without restarting.

**Prompt** is built dynamically from `EVENT_METADATA` visual cues — each event gets a precise camera-observable description so the VLM knows exactly what to look for.

**Mock scenarios** (19 total, one per drink):  
`multi` (default), `espresso`, `americano`, `cappuccino`, `latte`, `flat_white`, `macchiato`, `mocha`, `caramel_macchiato`, `vanilla_latte`, `iced_latte`, `iced_americano`, `cold_brew`, `frappuccino`, `matcha_latte`, `hot_chocolate`, `chai_latte`, `double_espresso`, `cortado`

---

### `workflow.py` — Orchestration

```python
analyze_order(video_path, order_id, expected_drink) -> dict
```

Returns:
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

Also exposes a `__main__` CLI: `python workflow.py <video> <order_id> <drink>`

---

### `yolo_hybrid.py` — Optional YOLO Zone Detection

Uses `YOLOWorld` from Ultralytics to detect 17 equipment classes per frame.  
Returns zone events (`barista_at_espresso_machine`) when a person overlaps equipment.  
Use `should_run_vlm(frame)` to gate expensive VLM calls — only run VLM when triggered.

Equipment classes: espresso machine, portafilter, steam wand, milk pitcher, coffee cup, glass, blender, ice scoop, ice bucket, syrup bottle, cold brew tap, whipped cream dispenser, chocolate sauce bottle, caramel sauce bottle, powder container, tamper.

---

## Configuration `.env`

```env
# ── VLM Provider ─────────────────────────────────────────────────────────────
VLM_PROVIDER=hf_local
# Options: hf_local | hf_api | gemini | mock

# ── hf_local (no key needed, model downloads once) ───────────────────────────
HF_LOCAL_MODEL=HuggingFaceTB/SmolVLM-256M-Instruct
# Larger models (better accuracy, need more RAM):
# HuggingFaceTB/SmolVLM-500M-Instruct   ~2 GB
# HuggingFaceTB/SmolVLM-Instruct        ~4 GB (2B params)
# Qwen/Qwen2.5-VL-3B-Instruct           ~6 GB, GPU recommended

# ── hf_api (free read token from huggingface.co) ─────────────────────────────
HF_TOKEN=

# ── hf_api model (verify it is served on the free Inference API) ─────────────
HF_API_MODEL=Qwen/Qwen2.5-VL-7B-Instruct

# ── gemini (free key from aistudio.google.com) ───────────────────────────────
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.0-flash

# ── Frame extraction ─────────────────────────────────────────────────────────
FRAME_INTERVAL_SECONDS=1
# Recommended: 3–5 for real videos (faster, still accurate)

FRAME_LONG_SIDE=768
# Frames are resized so their long edge = this many pixels before VLM analysis
```

---

## CLI Usage

```bash
# Verify a single video from the terminal
python workflow.py <video_path> <order_id> <expected_drink>

# Example
python workflow.py data/cappuccino/clip.mp4 42 Cappuccino
```

Output printed as JSON and saved to `results/order_42.json`:

```json
{
  "order_id": "42",
  "expected_drink": "Cappuccino",
  "timeline": [
    {"time_sec": 0, "event": "espresso_extraction"},
    {"time_sec": 5, "event": "milk_steaming"},
    {"time_sec": 12, "event": "milk_pouring"}
  ],
  "observed_events": ["espresso_extraction", "milk_steaming", "milk_pouring"],
  "status": "Match",
  "reason": "All expected steps observed, no disqualifying steps",
  "confidence": "High"
}
```

---

## How Drink Prediction Works

```python
predict_drink(observed_events) -> (drink_name, confidence)
```

For each drink in `WORKFLOWS`:

1. **Disqualify** — if any disqualifying event is in `observed_events`, skip this drink
2. **Score** — `score = len(observed ∩ required) / len(required)`
3. **Pick best** — highest score wins; ties broken by most-specific (longest required list)
4. **Confidence** — `High` (score=1.0) · `Medium` (≥0.5) · `Low` (<0.5)

Example — observed `["espresso_extraction", "milk_steaming", "milk_pouring"]`:

| Drink | Disqualified? | Matched | Required | Score |
|-------|--------------|---------|----------|-------|
| Espresso | Yes (milk_steaming) | — | — | — |
| Americano | Yes (milk_steaming) | — | — | — |
| Cappuccino | No | 3 | 4 | 0.75 |
| Latte | No | 3 | 3 | **1.0** ← wins |
| Flat White | No | 2 | 3 | 0.67 |

Result: **Latte / High**

---

## YOLO Hybrid Layer

`yolo_hybrid.py` adds an optional pre-filter before VLM calls.

```python
from yolo_hybrid import should_run_vlm
import cv2

cap = cv2.VideoCapture("video.mp4")
ret, frame = cap.read()

if should_run_vlm(frame):           # True if barista is near equipment
    events = detect_events_in_frame("frame_0000.jpg")
```

Use this on long videos where much of the footage is idle (no barista activity).  
Only calls the VLM when equipment interaction is detected — saves time and API quota.

---

## Sharing the Project

### Zip and share (no git)

Files to **include:**
```
app.py  config.py  rules.py  video_processor.py
vlm_analyzer.py  workflow.py  yolo_hybrid.py
requirements.txt  .env.example  docs/  dump/
data/  uploads/.gitkeep  frames/.gitkeep  results/.gitkeep
```

Files to **exclude:**
```
.env                   ← contains your API keys
uploads/*.mp4          ← your videos
frames/*.jpg           ← runtime data
results/*.json         ← your results
__pycache__/           ← compiled bytecode
venv/                  ← Python environment (recipient reinstalls)
~/.cache/huggingface/  ← model cache (re-downloads automatically)
```

### Via Git

A `.gitignore` is included that excludes `.env`, `uploads/`, `frames/`, `results/`, `venv/`, and `__pycache__/`.

```bash
git init
git add .
git commit -m "initial commit"
git remote add origin <your-repo-url>
git push -u origin main
```

### On a server / cloud VM

```bash
# Ubuntu/Debian — install system deps
sudo apt update && sudo apt install -y python3-pip python3-venv libgl1

# Setup
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env

# Run (accessible externally)
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

---

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| Always shows Americano | Mock provider was active | Set **VLM Provider = hf_local** in sidebar. App now blocks analysis if mock is selected. |
| `IndexError: seg[0]` | Empty segment from no events detected | Fixed — `segment_orders` never returns empty segments; app also filters them. |
| Frame extraction slow | Old code decoded every frame | Fixed — now uses `cap.set(POS_FRAMES)` direct seeking. Also increase frame interval to 3–5 s. |
| `torch_dtype` warning | Deprecated kwarg | Fixed — uses `dtype=` for transformers 5.x. |
| Model download fails | Network / disk issue | Check internet connection. On Windows, enable Developer Mode for HF symlink support. |
| Wrong drink predicted | Small model (256M) inaccuracy | Switch to `SmolVLM-500M-Instruct` or use `hf_api`/`gemini` for better accuracy. |
| Port 8501 in use | Another Streamlit instance running | `taskkill /F /IM streamlit.exe` (Windows) or `pkill streamlit` (Mac/Linux) |
| `cv2` not found | OpenCV not installed | `pip install opencv-python` |
| `streamlit` not found | Not installed | `pip install streamlit` |

---

## Dependencies

```
streamlit>=1.30         Web UI
opencv-python>=4.8      Frame extraction
python-dotenv>=1.0      .env loading
transformers>=4.45      HuggingFace local model (hf_local)
torch>=2.2              PyTorch backend
accelerate>=0.30        Efficient CPU/GPU model loading
pillow>=10.0            Image handling
huggingface_hub>=0.25   Serverless Inference API (hf_api)
ultralytics>=8.2        YOLO-World zone detection (optional)
google-generativeai>=0.5  Gemini API (optional)
```

All dependencies are **free and open-source**. No paid services required.

---

*Python 3.13 · Streamlit 1.53 · transformers 5.2 · PyTorch 2.11 · OpenCV 4.x*
