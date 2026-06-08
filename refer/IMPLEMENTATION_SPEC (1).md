# Build Specification — Barista Order Verification Demo

**Hand this file to a coding assistant (e.g. Claude Code) to build the entire project.**

You are implementing a working demo that verifies whether the drink a barista
prepared matches a customer's order, using a Vision Language Model (VLM) as the
intelligence layer. Build every file described below so the project runs end to end.

---

## 0. Hard constraints (read first)

**Everything must be free. No paid services, no credit card, no paid API keys.**

- **VLM:** use only free options built on **Hugging Face**:
  - `hf_local` — run an open vision model locally with `transformers` (no key, no cost, no rate limit; you only need your own CPU/GPU). **Default for unlimited free use.**
  - `hf_api` — Hugging Face's **serverless Inference API** free tier (free account, free read token, no credit card; rate/credit limited — fine for a demo).
  - `mock` — canned events, needs nothing. For first-run UI testing.
  - (Optional) `gemini` — Google Gemini free tier (also free, no card) if you want a second cloud option.
- **YOLO (optional hybrid):** Ultralytics open-source YOLO / YOLO-World with pretrained weights — free. Free GPU available via Google Colab if ever needed.
- **All other libraries** (OpenCV, Streamlit, transformers, torch, pillow, python-dotenv) are open-source and free.
- Do **not** add any dependency or service that requires payment.

If a free tool's exact model ID or limit may have changed, leave a clear `# verify current ID` comment rather than hardcoding silently.

---

## 1. What to build

A pipeline that detects discrete **events** in barista footage and compares them
against the ordered drink with a rule engine. It never classifies the drink
directly — that keeps detection reliable and the verdict explainable.

**Input**

```
Order #123, Expected Drink: Americano, Video: prep.mp4
```

**Output**

```
Detected timeline:
  00:00  Espresso Extraction
  00:05  Milk Steaming
  00:09  Milk Pouring
Result:     Potential Mismatch
Reason:     milk steaming detected — not part of an Americano
Confidence: High
```

---

## 2. Free tech stack

| Layer | Tool | Free? |
|-------|------|-------|
| UI | Streamlit | Yes (open source) |
| Frame extraction | OpenCV (`opencv-python`) | Yes |
| VLM — default local | Hugging Face `transformers` + an open vision model (SmolVLM, moondream2, Qwen2.5-VL, LLaVA) | Yes, runs locally, no key |
| VLM — cloud option | Hugging Face serverless Inference API via `huggingface_hub` | Yes, free token, no card |
| VLM — testing | Mock provider (canned events) | Yes, nothing required |
| Object detection (optional) | Ultralytics YOLO / YOLO-World | Yes (open source) |
| Config / secrets | python-dotenv | Yes |

---

## 3. Architecture

```
        Streamlit UI
             │  upload video + order
             ▼
      OpenCV frame extraction       (each frame keeps its real timestamp)
             │
             ▼
      VLM event detection           (hf_local / hf_api / mock)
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

---

## 4. Repository layout

```
barista_demo/
├── config.py            # provider switch, model IDs, frame settings
├── rules.py             # workflows + comparison logic
├── video_processor.py   # frame extraction with timestamps
├── vlm_analyzer.py      # frame -> events (hf_local / hf_api / mock)
├── workflow.py          # orchestration -> verdict (CLI entry point)
├── app.py               # Streamlit UI
├── yolo_hybrid.py       # OPTIONAL free YOLO-World zone detection
├── requirements.txt
├── .env.example
├── README.md
├── data/{americano,cappuccino,latte}/   # test clips
├── uploads/  frames/  results/          # runtime folders (keep with .gitkeep)
```

---

## 5. Module specifications

Implement each module to these contracts. Keep functions small and importable.

### 5.1 `config.py`
Load `.env` with python-dotenv. Expose:
- `VLM_PROVIDER` from env, default `"mock"`. One of `mock` / `hf_local` / `hf_api` / `gemini`.
- `HF_LOCAL_MODEL` default `"vikhyatk/moondream2"`  `# tiny, CPU-friendly; verify current ID. Alternatives: HuggingFaceTB/SmolVLM-Instruct, Qwen/Qwen2.5-VL-7B-Instruct, llava-hf/llava-1.5-7b-hf`
- `HF_API_MODEL` default `"Qwen/Qwen2.5-VL-7B-Instruct"`  `# verify it is served on the free Inference API`
- `HF_TOKEN` from env (only needed for `hf_api`; a free read token)
- `DEVICE` default auto: `"cuda"` if available else `"cpu"`
- `GEMINI_MODEL` default a current free Flash model, e.g. `"gemini-2.0-flash"`  `# verify current free model in AI Studio` (only if using gemini)
- `FRAME_INTERVAL_SECONDS = 1`, `FRAME_LONG_SIDE = 768`
- Folder constants: `UPLOADS_DIR`, `FRAMES_DIR`, `RESULTS_DIR`

### 5.2 `rules.py`
- `WORKFLOWS`: dict mapping each drink to `{"required": [...], "disqualifying": [...]}`.
  - Americano → required `["espresso_extraction"]`, disqualifying `["milk_steaming","milk_pouring"]`
  - Cappuccino & Latte → required `["espresso_extraction","milk_steaming","milk_pouring"]`, disqualifying `[]`
- `ALL_EVENTS = ["espresso_extraction","milk_steaming","milk_pouring","cup_handoff"]`
- `compare(expected_drink, observed_events) -> (status, reason, confidence)`:
  1. If any **disqualifying** event observed → `("Potential Mismatch", reason, "High")`.
  2. Else if any **required** event missing → `("Potential Mismatch", reason, "Medium")`.
  3. Else → `("Match", "All expected steps observed, no disqualifying steps", "High")`.
  - Use correct "a"/"an" article in the reason string.

### 5.3 `video_processor.py`
- `extract_frames(video_path, output_dir, every_n_seconds=FRAME_INTERVAL_SECONDS) -> [{"time_sec": int, "frame_path": str}]`
- Compute `time_sec` from frame index and fps — **never** ask the VLM for timestamps.
- Downscale long edge to `FRAME_LONG_SIDE` before saving.
- Clear old `.jpg` files in `output_dir` at the start. Save as `frame_0000.jpg`, etc.

### 5.4 `vlm_analyzer.py` (the free-VLM core)
- A shared `PROMPT` instructing the model to return JSON only: `{"events": [...]}`,
  choosing from the four `ALL_EVENTS`, or `[]` if none is clearly happening.
- `_parse(text)`: strip code fences, `json.loads`, keep only events in `ALL_EVENTS`,
  return `[]` on any parse error.
- Providers selected by `VLM_PROVIDER`:

  **mock** — deterministic canned events keyed off the frame index in the filename
  (indices 0–4 → espresso, 5–8 → milk_steaming, 9–11 → milk_pouring, else none),
  so the whole UI runs with no model.

  **hf_local** (default free, local, no key) — load once at module level with
  `transformers`, then run per frame. Follow the chosen model's model card; example
  using the small CPU-friendly moondream2:
  ```python
  from transformers import AutoModelForCausalLM, AutoProcessor
  from PIL import Image
  _model = AutoModelForCausalLM.from_pretrained(
      HF_LOCAL_MODEL, trust_remote_code=True
  ).to(DEVICE)
  _proc = AutoProcessor.from_pretrained(HF_LOCAL_MODEL, trust_remote_code=True)

  def _detect_hf_local(frame_path):
      image = Image.open(frame_path).convert("RGB")
      # Use the model card's documented call. moondream2 example:
      enc = _model.encode_image(image)
      answer = _model.answer_question(enc, PROMPT, _proc)
      return _parse(answer)
  ```
  For SmolVLM / Qwen2.5-VL / LLaVA, use `AutoProcessor.apply_chat_template` with an
  image+text message and `model.generate`, per that model's card. Load the model
  ONCE (module-level), not per frame.

  **hf_api** (free serverless, cloud) — uniform OpenAI-style call via `huggingface_hub`:
  ```python
  import base64, os
  from huggingface_hub import InferenceClient
  _client = InferenceClient(token=os.environ["HF_TOKEN"])

  def _detect_hf_api(frame_path):
      b64 = base64.b64encode(open(frame_path, "rb").read()).decode()
      resp = _client.chat.completions.create(
          model=HF_API_MODEL,
          messages=[{"role": "user", "content": [
              {"type": "text", "text": PROMPT},
              {"type": "image_url",
               "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
          ]}],
          max_tokens=100,
      )
      return _parse(resp.choices[0].message.content)
  ```
  Add exponential-backoff retry on rate-limit / 429 errors (the free tier is limited).

  (Optional) **gemini** — `google-generativeai` with a free key, as a second cloud path.

- `detect_events_in_frame(frame_path) -> [str]` dispatches to the selected provider.
- `build_timeline(frames) -> [{"time_sec", "event"}]`: run detection per frame and
  attach each frame's known `time_sec`.

### 5.5 `workflow.py`
- `collapse(timeline)`: merge duplicate events, keep earliest time each first appears, sort chronologically.
- `analyze_order(video_path, order_id, expected_drink) -> dict` with keys:
  `order_id, expected_drink, timeline, observed_events, status, reason, confidence`.
- Add a `__main__` CLI: `python workflow.py <video> <order_id> <drink>` printing the JSON.

### 5.6 `app.py` (Streamlit)
- Title, plus a caption showing the active `VLM_PROVIDER`.
- File uploader (mp4/mov/avi), Order ID text input, drink selectbox from `WORKFLOWS`.
- On "Analyze": save upload, call `analyze_order`, then show:
  - Verdict (green for Match, red for mismatch), reason, confidence.
  - Timestamped timeline (`MM:SS — Event Name`).
  - Expected-vs-observed events.
  - `st.video()` of the uploaded clip as evidence.
  - Persist the result JSON to `results/order_<id>.json`.
- No `st.form` HTML; use widgets + a button.

### 5.7 `yolo_hybrid.py` (OPTIONAL, free — implement only if asked)
Zero-training real-time layer using open-vocabulary YOLO-World (free, Ultralytics):
```python
from ultralytics import YOLOWorld
model = YOLOWorld("yolov8s-world.pt")   # verify current name in Ultralytics docs
model.set_classes(["person", "espresso machine", "milk pitcher", "coffee cup"])
```
Provide `detect_zone_events(frame) -> [str]` returning `barista_at_<equipment>` when a
`person` box overlaps an equipment box. A zone event is the trigger to call
`detect_events_in_frame` on that frame, so the VLM runs only on triggers.

---

## 6. Dependencies (`requirements.txt`)

```
streamlit>=1.30
opencv-python>=4.8
python-dotenv>=1.0
transformers>=4.45        # free local VLM
torch>=2.2                # backend for transformers
accelerate>=0.30          # efficient local model loading
pillow>=10.0              # image handling
huggingface_hub>=0.25     # free serverless Inference API client
ultralytics>=8.2          # optional free YOLO / YOLO-World
google-generativeai>=0.5  # optional second free cloud path (gemini)
```

`.env.example`:
```
VLM_PROVIDER=mock         # mock | hf_local | hf_api | gemini
HF_TOKEN=                 # only if VLM_PROVIDER=hf_api (free read token from huggingface.co)
GEMINI_API_KEY=           # only if VLM_PROVIDER=gemini
```

---

## 7. Setup & run (put this in README.md)

1. `python -m venv venv && source venv/bin/activate`
2. `pip install -r requirements.txt`
3. **Test the UI free, with nothing else:** `cp .env.example .env` (provider stays `mock`), then `streamlit run app.py`. Upload any short clip, choose Americano, Analyze.
4. **Free local VLM (recommended, no limits):**
   - Keep everything local. Set `VLM_PROVIDER=hf_local` in `.env`.
   - On first run, `transformers` auto-downloads the model from the Hub (no key for ungated models like `vikhyatk/moondream2` or `HuggingFaceTB/SmolVLM-Instruct`).
   - Low-RAM / CPU-only machines: use `moondream2`. With a GPU: try `Qwen/Qwen2.5-VL-7B-Instruct` for better accuracy.
5. **Free cloud VLM (no local hardware):**
   - Create a free account at huggingface.co and a free **read** access token (Settings → Access Tokens). No credit card.
   - Set `VLM_PROVIDER=hf_api` and `HF_TOKEN=...` in `.env`. Mind the free-tier rate/credit limits; backoff is built in.
6. Inspect a single clip from the CLI: `python workflow.py data/americano/clip.mp4 123 Americano`.

---

## 8. Acceptance criteria

The build is complete when:
- [ ] `streamlit run app.py` works in `mock` mode with no token and no model downloaded.
- [ ] An Americano order whose footage contains milk steaming → **Potential Mismatch / High**.
- [ ] A Cappuccino order with espresso + milk steaming + milk pouring → **Match / High**.
- [ ] Switching `VLM_PROVIDER` to `hf_local` (with a model downloaded) runs without code changes.
- [ ] Switching to `hf_api` (with a free `HF_TOKEN`) runs without code changes.
- [ ] Timeline timestamps come from frame extraction, not the VLM.
- [ ] `python workflow.py ...` prints valid JSON with all required keys.
- [ ] No paid service or dependency is required at any step.

---

## 9. Coding guidelines for the assistant

- Keep modules small and independently importable; match the function contracts exactly so files interoperate.
- Load any local model ONCE at module import, never per frame.
- Wrap all VLM/network calls in try/except; on failure return `[]` events rather than crashing the UI.
- Round any displayed numbers; format times as `MM:SS`.
- Do not hardcode secrets; read tokens from environment.
- Add a one-line `# verify current ID` comment wherever a model identifier might have changed.
- After building, run the two mock scenarios in section 8 and confirm the verdicts before finishing.

---

## 10. Free-tier notes & gotchas

- **hf_local (transformers)** is the most robustly free path: fully local, offline, no token, no limits — only your own compute. `moondream2` and `SmolVLM` run on CPU or modest GPUs; larger models (Qwen2.5-VL) need more VRAM but are more accurate.
- **hf_api (serverless Inference API)** needs only a free account and a free read token (no credit card), but is rate- and credit-limited per month — enough for a demo. Not every model is served; verify the chosen model is available on the free API, and add 429 backoff.
- Some strong vision models (e.g. Llama 3.2 Vision) are **gated** on the Hub — request access and accept the license before use, or pick an ungated model to avoid friction.
- **YOLO / YOLO-World** (Ultralytics) are open source and free; weights download automatically. Use Colab's free GPU if you ever train later.
- For best free accuracy, name your actual equipment in the `PROMPT` (e.g. "espresso machine on the left, steam wand in the center").
