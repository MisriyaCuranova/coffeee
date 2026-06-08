"""Orchestration: video → frames → VLM timeline → verdict."""

import json
import sys
from pathlib import Path

from config import FRAMES_DIR, RESULTS_DIR
from rules import compare
from video_processor import extract_frames
from vlm_analyzer import build_timeline


def collapse(timeline: list[dict]) -> list[dict]:
    """Merge duplicates: keep earliest time each event first appears, sort chronologically."""
    seen = {}
    for entry in timeline:
        event = entry["event"]
        if event not in seen:
            seen[event] = entry["time_sec"]
    return sorted(
        [{"time_sec": t, "event": e} for e, t in seen.items()],
        key=lambda x: x["time_sec"],
    )


def analyze_order(video_path: str, order_id: str, expected_drink: str) -> dict:
    """Full pipeline: extract frames → detect events → compare → verdict.

    Returns dict with keys:
        order_id, expected_drink, timeline, observed_events,
        status, reason, confidence
    """
    frames = extract_frames(video_path, output_dir=str(FRAMES_DIR))
    raw_timeline = build_timeline(frames)
    timeline = collapse(raw_timeline)
    observed_events = [entry["event"] for entry in timeline]
    status, reason, confidence = compare(expected_drink, observed_events)

    return {
        "order_id": order_id,
        "expected_drink": expected_drink,
        "timeline": timeline,
        "observed_events": observed_events,
        "status": status,
        "reason": reason,
        "confidence": confidence,
    }


def _save_result(result: dict) -> Path:
    path = RESULTS_DIR / f"order_{result['order_id']}.json"
    path.write_text(json.dumps(result, indent=2))
    return path


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python workflow.py <video_path> <order_id> <drink>")
        sys.exit(1)

    video, oid, drink = sys.argv[1], sys.argv[2], sys.argv[3]
    result = analyze_order(video, oid, drink)
    _save_result(result)
    print(json.dumps(result, indent=2))
