import os
from pathlib import Path

import cv2

from config import FRAME_INTERVAL_SECONDS, FRAME_LONG_SIDE, FRAMES_DIR


def _resize(frame, long_side: int):
    h, w = frame.shape[:2]
    if max(h, w) <= long_side:
        return frame
    scale = long_side / max(h, w)
    return cv2.resize(frame, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def extract_frames(
    video_path: str,
    output_dir: str | None = None,
    every_n_seconds: int = FRAME_INTERVAL_SECONDS,
) -> list[dict]:
    """Extract one frame every N seconds by seeking directly — does NOT decode
    every intermediate frame, so extraction is fast regardless of video length.

    Returns list of {"time_sec": int, "frame_path": str}.
    Timestamps come from frame index / fps — never from the VLM.
    """
    out_dir = Path(output_dir) if output_dir else FRAMES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remove old frames
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps         = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total       = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step        = max(1, int(round(fps * every_n_seconds)))
    target_idxs = range(0, total, step)

    frames = []
    for saved_idx, frame_idx in enumerate(target_idxs):
        # Seek directly — skips decoding all frames in between
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        time_sec = int(frame_idx / fps)
        resized  = _resize(frame, FRAME_LONG_SIDE)
        path     = out_dir / f"frame_{saved_idx:04d}.jpg"
        cv2.imwrite(str(path), resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frames.append({"time_sec": time_sec, "frame_path": str(path)})

    cap.release()
    return frames
