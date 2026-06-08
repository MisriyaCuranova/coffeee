"""VLM event detection — dispatches to mock / hf_local / hf_api / gemini."""

import json
import os
import re
import time

from config import DEVICE, HF_API_MODEL
# VLM_PROVIDER, HF_LOCAL_MODEL, HF_TOKEN, GEMINI_* are read dynamically from
# os.environ on every call so sidebar changes take effect without restarting.
from rules import ALL_EVENTS, EVENT_METADATA

# ── Prompt — built from crisp visual cues in EVENT_METADATA ──────────────────
def _build_prompt() -> str:
    lines = []
    for key in ALL_EVENTS:
        meta = EVENT_METADATA[key]
        lines.append(f'  {key:<28s} – {meta["visual_cue"][:120]}')
    event_block = "\n".join(lines)
    return f"""You are a coffee-preparation event detector analyzing a single video frame from a barista camera.

Identify ONLY the events that are CLEARLY and VISIBLY happening RIGHT NOW in this frame.
Return a JSON object with one key "events" whose value is a list chosen exclusively from the following event IDs:

{event_block}

Rules:
- Only report events you can directly SEE happening in this exact frame.
- Do NOT infer, guess, or carry over from previous frames.
- espresso_extraction vs double_shot_extraction: look for one stream vs two side-by-side streams.
- milk_steaming vs milk_frothing: steaming = wand submerged, velvety swirl; frothing = wand at surface, large bubbles, foam doubling.
- powder_adding alone does NOT mean espresso — check for portafilter/machine to distinguish matcha/chai/cocoa from espresso.
- Return raw JSON only — no markdown fences, no explanation.

Example: {{"events": ["espresso_extraction"]}}
If nothing clear is visible: {{"events": []}}"""

PROMPT = _build_prompt()

# ── Shared helpers ────────────────────────────────────────────────────────────

def _parse(text: str) -> list[str]:
    """Strip code fences, parse JSON, keep only valid ALL_EVENTS entries."""
    try:
        clean = re.sub(r"```[a-z]*", "", text).strip().strip("`").strip()
        # Some models wrap in extra text; find the first {...}
        m = re.search(r"\{.*\}", clean, re.DOTALL)
        if m:
            clean = m.group(0)
        data = json.loads(clean)
        events = data.get("events", [])
        return [e for e in events if e in ALL_EVENTS]
    except Exception:
        return []


# ── Mock provider ─────────────────────────────────────────────────────────────
# Deterministic multi-scenario canned events.
# Set MOCK_SCENARIO env var to select a scenario (default: "multi").
#
# Scenario index map: each entry is (start_frame, end_frame, [events])
# A cup_handoff row marks the end of one order.

_MOCK_SCENARIOS: dict[str, list[tuple[int, int, list[str]]]] = {
    # Two back-to-back orders: Americano then Cappuccino
    "multi": [
        (0,  3,  ["espresso_extraction"]),
        (4,  4,  ["water_adding"]),
        (5,  5,  ["cup_handoff"]),
        (6,  9,  ["espresso_extraction"]),
        (10, 13, ["milk_steaming"]),
        (14, 16, ["milk_frothing"]),
        (17, 19, ["milk_pouring"]),
        (20, 20, ["cup_handoff"]),
    ],
    # Single Espresso
    "espresso": [
        (0,  4,  ["espresso_extraction"]),
        (5,  5,  ["cup_handoff"]),
    ],
    # Double Espresso
    "double_espresso": [
        (0,  4,  ["double_shot_extraction"]),
        (5,  5,  ["cup_handoff"]),
    ],
    # Americano
    "americano": [
        (0,  3,  ["espresso_extraction"]),
        (4,  6,  ["water_adding"]),
        (7,  7,  ["cup_handoff"]),
    ],
    # Cappuccino
    "cappuccino": [
        (0,  3,  ["espresso_extraction"]),
        (4,  7,  ["milk_steaming"]),
        (8,  10, ["milk_frothing"]),
        (11, 13, ["milk_pouring"]),
        (14, 14, ["cup_handoff"]),
    ],
    # Latte
    "latte": [
        (0,  3,  ["espresso_extraction"]),
        (4,  8,  ["milk_steaming"]),
        (9,  12, ["milk_pouring"]),
        (13, 13, ["cup_handoff"]),
    ],
    # Flat White
    "flat_white": [
        (0,  4,  ["double_shot_extraction"]),
        (5,  9,  ["milk_steaming"]),
        (10, 12, ["milk_pouring"]),
        (13, 13, ["cup_handoff"]),
    ],
    # Macchiato
    "macchiato": [
        (0,  3,  ["espresso_extraction"]),
        (4,  6,  ["milk_frothing"]),
        (7,  7,  ["cup_handoff"]),
    ],
    # Mocha
    "mocha": [
        (0,  3,  ["espresso_extraction"]),
        (4,  7,  ["milk_steaming"]),
        (8,  10, ["milk_pouring"]),
        (11, 12, ["chocolate_drizzle"]),
        (13, 13, ["cup_handoff"]),
    ],
    # Caramel Macchiato
    "caramel_macchiato": [
        (0,  3,  ["espresso_extraction"]),
        (4,  7,  ["milk_steaming"]),
        (8,  10, ["milk_pouring"]),
        (11, 12, ["caramel_drizzle"]),
        (13, 13, ["cup_handoff"]),
    ],
    # Vanilla Latte
    "vanilla_latte": [
        (0,  3,  ["espresso_extraction"]),
        (4,  5,  ["syrup_adding"]),
        (6,  9,  ["milk_steaming"]),
        (10, 12, ["milk_pouring"]),
        (13, 13, ["cup_handoff"]),
    ],
    # Iced Latte
    "iced_latte": [
        (0,  3,  ["espresso_extraction"]),
        (4,  6,  ["ice_adding"]),
        (7,  9,  ["milk_pouring"]),
        (10, 10, ["cup_handoff"]),
    ],
    # Iced Americano
    "iced_americano": [
        (0,  3,  ["espresso_extraction"]),
        (4,  6,  ["ice_adding"]),
        (7,  9,  ["water_adding"]),
        (10, 10, ["cup_handoff"]),
    ],
    # Cold Brew
    "cold_brew": [
        (0,  4,  ["cold_brew_pouring"]),
        (5,  6,  ["ice_adding"]),
        (7,  7,  ["cup_handoff"]),
    ],
    # Frappuccino
    "frappuccino": [
        (0,  3,  ["espresso_extraction"]),
        (4,  6,  ["ice_adding"]),
        (7,  10, ["blending"]),
        (11, 13, ["whipped_cream_adding"]),
        (14, 15, ["caramel_drizzle"]),
        (16, 16, ["cup_handoff"]),
    ],
    # Matcha Latte
    "matcha_latte": [
        (0,  3,  ["powder_adding"]),
        (4,  7,  ["milk_steaming"]),
        (8,  10, ["milk_pouring"]),
        (11, 11, ["cup_handoff"]),
    ],
    # Hot Chocolate
    "hot_chocolate": [
        (0,  3,  ["powder_adding"]),
        (4,  7,  ["milk_steaming"]),
        (8,  10, ["milk_pouring"]),
        (11, 12, ["chocolate_drizzle"]),
        (13, 14, ["whipped_cream_adding"]),
        (15, 15, ["cup_handoff"]),
    ],
    # Chai Latte
    "chai_latte": [
        (0,  3,  ["powder_adding"]),
        (4,  7,  ["milk_steaming"]),
        (8,  10, ["milk_pouring"]),
        (11, 11, ["cup_handoff"]),
    ],
}


def _detect_mock(frame_path: str) -> list[str]:
    """Return canned events for the active MOCK_SCENARIO."""
    name = os.path.basename(frame_path)
    m = re.search(r"(\d+)", name)
    idx = int(m.group(1)) if m else 0

    scenario_key = os.environ.get("MOCK_SCENARIO", "multi")
    scenario = _MOCK_SCENARIOS.get(scenario_key, _MOCK_SCENARIOS["multi"])

    for start, end, events in scenario:
        if start <= idx <= end:
            return events
    return []


# ── hf_local — SmolVLM-256M (default) or any Vision2Seq / CausalLM model ─────
# Model is loaded ONCE at first call and reused for every frame.

_hf_local_model = None
_hf_local_proc  = None
_hf_local_type  = None   # "vision2seq" | "causal"


def _load_hf_local():
    global _hf_local_model, _hf_local_proc, _hf_local_type
    if _hf_local_model is not None:
        return

    model_id = os.environ.get("HF_LOCAL_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct")
    import torch
    from transformers import AutoProcessor

    dtype = torch.float16 if DEVICE == "cuda" else torch.float32

    # Try ImageTextToText first — transformers 5.x name for vision2seq (SmolVLM, Idefics3 …)
    # Falls back to the older Vision2Seq name for transformers <5.x compatibility.
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        try:
            import transformers as _tf
            ModelCls = getattr(_tf, cls_name)
            _hf_local_model = ModelCls.from_pretrained(
                model_id,                       # verify current ID
                dtype=dtype,                    # transformers 5.x uses `dtype` not `torch_dtype`
                _attn_implementation="eager",   # no flash-attn needed on CPU
                trust_remote_code=True,
            ).to(DEVICE)
            _hf_local_proc = AutoProcessor.from_pretrained(
                model_id, trust_remote_code=True  # verify current ID
            )
            _hf_local_type = "vision2seq"
            return
        except (AttributeError, Exception):
            continue

    # Fallback: CausalLM (moondream2, LLaVA, Qwen2-VL …)
    from transformers import AutoModelForCausalLM
    _hf_local_model = AutoModelForCausalLM.from_pretrained(
        HF_LOCAL_MODEL, trust_remote_code=True, dtype=dtype  # verify current ID
    ).to(DEVICE)
    _hf_local_proc = AutoProcessor.from_pretrained(
        HF_LOCAL_MODEL, trust_remote_code=True  # verify current ID
    )
    _hf_local_type = "causal"


def _detect_hf_local(frame_path: str) -> list[str]:
    try:
        _load_hf_local()
        import torch
        from PIL import Image

        image = Image.open(frame_path).convert("RGB")

        if _hf_local_type == "vision2seq":
            # SmolVLM / Idefics3 / PaliGemma — standard chat-template path
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": PROMPT},
            ]}]
            prompt_text = _hf_local_proc.apply_chat_template(
                messages, add_generation_prompt=True
            )
            inputs = _hf_local_proc(
                text=prompt_text,
                images=[image],
                return_tensors="pt",
            ).to(DEVICE)
            with torch.no_grad():
                out = _hf_local_model.generate(**inputs, max_new_tokens=150)
            # Decode only the newly generated tokens
            new_tokens = out[0][inputs["input_ids"].shape[-1]:]
            answer = _hf_local_proc.decode(new_tokens, skip_special_tokens=True)

        else:
            # CausalLM fallback (moondream2 etc.)
            if hasattr(_hf_local_model, "answer_question"):
                enc = _hf_local_model.encode_image(image)
                answer = _hf_local_model.answer_question(enc, PROMPT, _hf_local_proc)
            else:
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text":  PROMPT},
                ]}]
                inputs = _hf_local_proc.apply_chat_template(
                    messages, add_generation_prompt=True,
                    tokenize=True, return_tensors="pt",
                ).to(DEVICE)
                with torch.no_grad():
                    out = _hf_local_model.generate(**inputs, max_new_tokens=150)
                answer = _hf_local_proc.decode(out[0], skip_special_tokens=True)

        return _parse(answer)
    except Exception:
        return []


# ── hf_api — Hugging Face serverless Inference API ───────────────────────────

_hf_client = None


def _get_hf_client():
    global _hf_client
    if _hf_client is None:
        from huggingface_hub import InferenceClient
        token = os.environ.get("HF_TOKEN") or None
        _hf_client = InferenceClient(token=token)
    return _hf_client


def _detect_hf_api(frame_path: str) -> list[str]:
    import base64
    b64 = base64.b64encode(open(frame_path, "rb").read()).decode()
    client = _get_hf_client()
    retries, delay = 4, 2.0
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=HF_API_MODEL,  # verify current ID — must be served on free Inference API
                messages=[{"role": "user", "content": [
                    {"type": "text",      "text": PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ]}],
                max_tokens=150,
            )
            return _parse(resp.choices[0].message.content)
        except Exception as exc:
            msg = str(exc).lower()
            if ("429" in msg or "rate" in msg or "credit" in msg) and attempt < retries - 1:
                time.sleep(delay)
                delay *= 2
            else:
                return []
    return []


# ── gemini — Google Gemini free tier ─────────────────────────────────────────

_gemini_model = None


def _load_gemini():
    global _gemini_model
    if _gemini_model is not None:
        return
    import google.generativeai as genai
    api_key = os.environ.get("GEMINI_API_KEY", "")
    model_id = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")  # verify current free model in AI Studio
    genai.configure(api_key=api_key)
    _gemini_model = genai.GenerativeModel(model_id)


def _detect_gemini(frame_path: str) -> list[str]:
    try:
        _load_gemini()
        from PIL import Image
        image = Image.open(frame_path).convert("RGB")
        response = _gemini_model.generate_content([PROMPT, image])
        return _parse(response.text)
    except Exception:
        return []


# ── Public API ────────────────────────────────────────────────────────────────

_DISPATCH = {
    "mock":     _detect_mock,
    "hf_local": _detect_hf_local,
    "hf_api":   _detect_hf_api,
    "gemini":   _detect_gemini,
}


def detect_events_in_frame(frame_path: str) -> list[str]:
    """Dispatch to the active VLM provider (read live from env). Returns [] on failure."""
    provider = os.environ.get("VLM_PROVIDER", "mock")
    fn = _DISPATCH.get(provider, _detect_mock)
    try:
        return fn(frame_path)
    except Exception:
        return []


def build_timeline(frames: list[dict]) -> list[dict]:
    """Run detection on each frame, attach timestamps from frame extraction."""
    timeline = []
    for frame in frames:
        for event in detect_events_in_frame(frame["frame_path"]):
            timeline.append({"time_sec": frame["time_sec"], "event": event})
    return timeline
