"""Optional YOLO-World hybrid layer — free, open-source Ultralytics.

Provides zone-based triggering: only call the VLM when a barista is
detected near equipment, reducing unnecessary VLM calls.
"""

from __future__ import annotations

import numpy as np

# verify current model name in Ultralytics docs
_YOLO_MODEL_NAME = "yolov8s-worldv2.pt"  # verify current ID

_model = None

# Equipment classes visible in a coffee bar — used for zone-based VLM triggering
_CLASSES = [
    "person",
    "espresso machine",
    "portafilter",
    "steam wand",
    "milk pitcher",
    "coffee cup",
    "glass",
    "blender",
    "ice scoop",
    "ice bucket",
    "syrup bottle",
    "cold brew tap",
    "whipped cream dispenser",
    "chocolate sauce bottle",
    "caramel sauce bottle",
    "powder container",
    "tamper",
]


def _load_model():
    global _model
    if _model is not None:
        return
    from ultralytics import YOLOWorld  # noqa: F401
    _model = YOLOWorld(_YOLO_MODEL_NAME)
    _model.set_classes(_CLASSES)


def _iou_or_overlap(box_a: list[float], box_b: list[float]) -> float:
    """Return intersection area / min-area (overlap ratio) of two [x1,y1,x2,y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / max(min(area_a, area_b), 1e-6)


def detect_zone_events(frame: np.ndarray) -> list[str]:
    """Run YOLO-World on a single BGR frame.

    Returns a list of zone-event strings like "barista_at_espresso_machine"
    when a person box significantly overlaps an equipment box.

    These zone events act as triggers: call vlm_analyzer.detect_events_in_frame
    only when this function returns a non-empty list.
    """
    try:
        _load_model()
        results = _model.predict(frame, verbose=False)
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        coords = boxes.xyxy.cpu().numpy().tolist()
        class_ids = boxes.cls.cpu().numpy().astype(int).tolist()
        labels = [_CLASSES[i] if i < len(_CLASSES) else "" for i in class_ids]

        person_boxes = [c for c, l in zip(coords, labels) if l == "person"]
        equipment_boxes = {
            l: c
            for c, l in zip(coords, labels)
            if l in ("espresso machine", "milk pitcher", "coffee cup")
        }

        zone_events = []
        for pbox in person_boxes:
            for equip_label, ebox in equipment_boxes.items():
                if _iou_or_overlap(pbox, ebox) > 0.1:
                    slug = equip_label.replace(" ", "_")
                    event = f"barista_at_{slug}"
                    if event not in zone_events:
                        zone_events.append(event)

        return zone_events
    except Exception:
        return []


def should_run_vlm(frame: np.ndarray) -> bool:
    """Convenience helper — returns True when the VLM should be triggered."""
    return len(detect_zone_events(frame)) > 0
