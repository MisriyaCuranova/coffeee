import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# VLM provider: mock | hf_local | hf_api | gemini
VLM_PROVIDER = os.getenv("VLM_PROVIDER", "mock")

# Local HF model — SmolVLM-256M is the smallest CPU-friendly vision model, no key needed
HF_LOCAL_MODEL = os.getenv("HF_LOCAL_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct")  # verify current ID
# Upgrade options (more accurate, need more RAM):
#   HuggingFaceTB/SmolVLM-500M-Instruct  ~2 GB RAM
#   HuggingFaceTB/SmolVLM-Instruct       ~4 GB RAM (2B params)
#   Qwen/Qwen2.5-VL-3B-Instruct          ~6 GB RAM (needs GPU for speed)

# Serverless Inference API model — verify it is served on the free Inference API
HF_API_MODEL = os.getenv("HF_API_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")  # verify current ID

# Free read token from huggingface.co — only needed for hf_api
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Auto-select device
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

# Google Gemini free flash model — only if VLM_PROVIDER=gemini
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")  # verify current free model in AI Studio
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Frame extraction settings
FRAME_INTERVAL_SECONDS = int(os.getenv("FRAME_INTERVAL_SECONDS", "1"))
FRAME_LONG_SIDE = int(os.getenv("FRAME_LONG_SIDE", "768"))

# Runtime folders
BASE_DIR = Path(__file__).parent
UPLOADS_DIR = BASE_DIR / "uploads"
FRAMES_DIR = BASE_DIR / "frames"
RESULTS_DIR = BASE_DIR / "results"

for _d in (UPLOADS_DIR, FRAMES_DIR, RESULTS_DIR):
    _d.mkdir(exist_ok=True)
