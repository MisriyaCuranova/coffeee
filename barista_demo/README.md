# Barista Order Verification Demo

Verifies whether the drink a barista prepared matches a customer's order,
using a Vision Language Model (VLM) as the intelligence layer.

## Architecture

```
Streamlit UI
     │  upload video + order
     ▼
OpenCV frame extraction       (timestamps from frame index + fps)
     │
     ▼
VLM event detection           (mock / hf_local / hf_api / gemini)
     │
     ▼
Event timeline (timestamped)
     │
     ▼
Rule engine                   (required vs disqualifying events)
     │
     ▼
Verdict + confidence + video evidence
```

## Setup & Run

### 1. Install dependencies

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` to select your VLM provider (default is `mock` — needs nothing).

### 3. Quick UI test — zero config (mock mode)

```bash
streamlit run app.py
```

Upload any short `.mp4` clip, choose a drink, click Analyze. The mock provider
returns deterministic canned events based on frame index with no model needed.

### 4. Free local VLM (recommended — no limits, no key)

1. Set `VLM_PROVIDER=hf_local` in `.env`.
2. On first run `transformers` auto-downloads the model from Hugging Face Hub.
   - Low-RAM / CPU-only → `moondream2` (default, tiny, fast).
   - GPU with more VRAM → try `Qwen/Qwen2.5-VL-7B-Instruct` for better accuracy.
3. `streamlit run app.py`

### 5. Free cloud VLM via Hugging Face Inference API

1. Create a free account at huggingface.co.
2. Go to Settings → Access Tokens → New token (read scope, no credit card).
3. Set `VLM_PROVIDER=hf_api` and `HF_TOKEN=hf_...` in `.env`.
4. `streamlit run app.py`

Free tier is rate-limited; exponential backoff is built in.

### 6. Google Gemini free tier

1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey) (no credit card).
2. Set `VLM_PROVIDER=gemini` and `GEMINI_API_KEY=...` in `.env`.
3. `streamlit run app.py`

### 7. CLI inspection of a single clip

```bash
python workflow.py data/americano/clip.mp4 123 Americano
```

Prints valid JSON with keys: `order_id, expected_drink, timeline, observed_events, status, reason, confidence`.

## Drink rules

| Drink      | Required steps                                      | Disqualifying steps            |
|------------|-----------------------------------------------------|-------------------------------|
| Americano  | espresso_extraction                                 | milk_steaming, milk_pouring   |
| Cappuccino | espresso_extraction, milk_steaming, milk_pouring   | —                             |
| Latte      | espresso_extraction, milk_steaming, milk_pouring   | —                             |

## Optional: YOLO-World hybrid layer

`yolo_hybrid.py` uses free Ultralytics YOLO-World for zone detection.
Call `detect_zone_events(frame)` to get zone events (`barista_at_espresso_machine`, etc.)
and only invoke the VLM when a barista is near equipment, reducing unnecessary calls.

```python
from yolo_hybrid import should_run_vlm
if should_run_vlm(frame):
    events = detect_events_in_frame(frame_path)
```

## Free-tier notes

- **hf_local** is the most robustly free path: fully local, offline, no token, no limits.
- **hf_api** needs a free read token; rate/credit limited per month — enough for a demo.
- Some models are gated on the Hub — request access and accept the license before use,
  or pick an ungated model (`moondream2`, `SmolVLM-Instruct`) to avoid friction.
- YOLO weights download automatically on first use.
