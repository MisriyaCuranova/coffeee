"""Streamlit UI — Barista Live Order Detection Demo."""

import json
import os
import time
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Barista Live Detection",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/coffee.png", width=64)
    st.title("Settings")

    # hf_local is first so it is always the default — mock is for dev testing only
    provider_options = ["hf_local", "hf_api", "gemini", "mock"]
    raw_provider = os.environ.get("VLM_PROVIDER", "hf_local").strip()
    default_idx = provider_options.index(raw_provider) if raw_provider in provider_options else 0

    selected_provider = st.selectbox(
        "VLM Provider",
        provider_options,
        index=default_idx,
        help=(
            "**hf_local** – open vision model on your CPU/GPU (downloads once, no key). "
            "Reads your actual video.\n\n"
            "**hf_api** – Hugging Face serverless API (free read token required).\n\n"
            "**gemini** – Google Gemini free tier (AI Studio key required).\n\n"
            "**mock** – canned fake events for UI testing only — does NOT read your video."
        ),
    )
    os.environ["VLM_PROVIDER"] = selected_provider

    if selected_provider == "mock":
        st.warning("Mock mode: results are FAKE and ignore your video.", icon="⚠️")

    frame_interval = st.slider(
        "Frame interval (s)",
        min_value=1, max_value=10, value=1,
        help="Analyze one frame every N seconds of video.",
    )
    os.environ["FRAME_INTERVAL_SECONDS"] = str(frame_interval)

    if selected_provider == "hf_api":
        hf_token = st.text_input("HF Token", type="password",
                                  value=os.environ.get("HF_TOKEN", ""))
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token

    if selected_provider == "gemini":
        gkey = st.text_input("Gemini API Key", type="password",
                              value=os.environ.get("GEMINI_API_KEY", ""))
        if gkey:
            os.environ["GEMINI_API_KEY"] = gkey

    if selected_provider == "mock":
        from vlm_analyzer import _MOCK_SCENARIOS
        scenario_options = list(_MOCK_SCENARIOS.keys())
        current_scenario = os.environ.get("MOCK_SCENARIO", "multi")
        try:
            sc_idx = scenario_options.index(current_scenario)
        except ValueError:
            sc_idx = 0
        selected_scenario = st.selectbox(
            "Mock scenario",
            scenario_options,
            index=sc_idx,
            help="Simulates a specific drink preparation — no real video events needed.",
        )
        os.environ["MOCK_SCENARIO"] = selected_scenario

    st.divider()
    st.caption("All providers are free. No credit card needed.")

# ── Reload config after env mutation ─────────────────────────────────────────
import importlib
import config as _cfg
importlib.reload(_cfg)

from config import UPLOADS_DIR, FRAMES_DIR, RESULTS_DIR
from video_processor import extract_frames
from vlm_analyzer import detect_events_in_frame
from workflow import collapse, _save_result
from rules import predict_drink, segment_orders, DRINK_METADATA, EVENT_METADATA

# ── Header ────────────────────────────────────────────────────────────────────
st.title("☕ Barista Live Order Detection")
st.caption(
    f"Provider: **{selected_provider}** · "
    "Upload a barista video — the system auto-detects every drink prepared."
)

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Drop a barista video clip (.mp4 / .mov / .avi)",
    type=["mp4", "mov", "avi"],
)

if uploaded_file:
    st.video(uploaded_file)

analyze_btn = st.button(
    "▶ Start Live Analysis",
    type="primary",
    disabled=not uploaded_file,
)

# ── Live Analysis ─────────────────────────────────────────────────────────────
if analyze_btn and uploaded_file:
    # Show which provider is ACTUALLY running — prevents silent mock confusion
    active_provider = os.environ.get("VLM_PROVIDER", "hf_local").strip()
    if active_provider == "mock":
        st.error("Running in MOCK mode — results are fake and ignore your video. "
                 "Change provider to **hf_local** in the sidebar.", icon="⚠️")
        st.stop()

    st.info(f"Running analysis with provider: **{active_provider}**", icon="🤖")

    video_path = UPLOADS_DIR / uploaded_file.name
    video_path.write_bytes(uploaded_file.getbuffer())

    # Extract frames
    with st.spinner("Extracting frames from video…"):
        frames = extract_frames(
            str(video_path),
            output_dir=str(FRAMES_DIR),
            every_n_seconds=frame_interval,
        )
    n_frames = len(frames)

    # Pre-load the model so the spinner shows before frame-by-frame loop
    if selected_provider == "hf_local":
        with st.spinner(
            f"Loading **{os.environ.get('HF_LOCAL_MODEL','SmolVLM-256M-Instruct')}** "
            "— first run downloads the model (~500 MB), this takes a minute…"
        ):
            from vlm_analyzer import _load_hf_local
            try:
                _load_hf_local()
            except Exception as e:
                st.error(f"Model failed to load: {e}")
                st.stop()

    if n_frames == 0:
        st.error("No frames could be extracted. Is this a valid video file?")
        st.stop()

    st.success(f"Extracted **{n_frames} frames** — starting live analysis…")
    st.divider()

    # ── Live display layout ───────────────────────────────────────────────────
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### 🎞 Current frame")
        frame_img   = st.empty()
        frame_label = st.empty()
        detected_badge = st.empty()

    with right:
        st.markdown("### 📋 Live event stream")
        timeline_box = st.empty()
        st.markdown("### 🔮 Predicted drink (so far)")
        prediction_box = st.empty()

    progress_bar = st.progress(0, text="Analyzing frame 1 / …")

    # ── Process frames ────────────────────────────────────────────────────────
    raw_timeline: list[dict] = []

    for i, frame in enumerate(frames):
        t = frame["time_sec"]
        mm, ss = divmod(t, 60)
        pct = int(100 * (i + 1) / n_frames)

        # Show current frame
        frame_img.image(frame["frame_path"], use_container_width=True)
        frame_label.caption(f"Frame {i + 1} / {n_frames}  ·  timestamp {mm:02d}:{ss:02d}")
        progress_bar.progress(pct, text=f"Analyzing frame {i + 1} / {n_frames}…")

        # VLM detection
        events = detect_events_in_frame(frame["frame_path"])

        if events:
            labels = " · ".join(
                f"{EVENT_METADATA[e]['icon']} {EVENT_METADATA[e]['label']}"
                for e in events if e in EVENT_METADATA
            )
            detected_badge.success(f"Detected: **{labels}**")
            for ev in events:
                raw_timeline.append({"time_sec": t, "event": ev})
        else:
            detected_badge.info("No event detected in this frame")

        # Update live timeline
        collapsed = collapse(raw_timeline)
        if collapsed:
            lines = "\n".join(
                f"- `{e['time_sec'] // 60:02d}:{e['time_sec'] % 60:02d}` "
                f"{EVENT_METADATA.get(e['event'], {}).get('icon', '')} "
                f"**{EVENT_METADATA.get(e['event'], {}).get('label', e['event'])}**"
                for e in collapsed
            )
            timeline_box.markdown(lines)
        else:
            timeline_box.markdown("_No events yet…_")

        # Update running prediction
        obs_so_far = [e["event"] for e in collapsed]
        drink_so_far, conf_so_far = predict_drink(obs_so_far)
        prediction_box.metric("Predicted drink", drink_so_far, conf_so_far)

        # Small delay for visual effect when using mock (instant) provider
        if selected_provider == "mock":
            time.sleep(0.15)

    progress_bar.progress(100, text="Analysis complete ✓")

    # ── Final segmented results ───────────────────────────────────────────────
    st.divider()
    st.markdown("## 📦 Detected Orders")

    final_collapsed = collapse(raw_timeline)
    segments = segment_orders(final_collapsed)

    order_results = []
    for idx, seg in enumerate([s for s in segments if s], start=1):
        seg_events = [e["event"] for e in seg]
        drink, confidence = predict_drink(seg_events)
        start_t = seg[0]["time_sec"]
        end_t   = seg[-1]["time_sec"]
        start_fmt = f"{start_t // 60:02d}:{start_t % 60:02d}"
        end_fmt   = f"{end_t   // 60:02d}:{end_t   % 60:02d}"

        order_results.append({
            "order": idx,
            "time_range": f"{start_fmt} → {end_fmt}",
            "drink": drink,
            "confidence": confidence,
            "events": seg_events,
            "timeline": seg,
        })

    # Summary cards
    cols = st.columns(min(len(order_results), 3))
    for col, order in zip(cols, order_results):
        with col:
            color = "#2ecc71" if order["confidence"] == "High" else "#f39c12" if order["confidence"] == "Medium" else "#e74c3c"
            meta = DRINK_METADATA.get(order["drink"], {})
            icon = meta.get("icon", "☕")
            category = meta.get("category", "—")
            temp = meta.get("temperature", "—")
            shots = meta.get("shots", "—")
            milk = meta.get("milk", "—")
            cup_ml = meta.get("cup_size_ml", "—")
            desc = meta.get("description", "")
            st.markdown(
                f"""
                <div style="border:2px solid {color};border-radius:14px;padding:18px;background:#0e1117;margin-bottom:8px">
                  <div style="font-size:32px;margin-bottom:4px">{icon}</div>
                  <div style="font-size:11px;color:#888;text-transform:uppercase;letter-spacing:1px">{category}</div>
                  <div style="font-size:22px;font-weight:700;color:{color};margin:4px 0">Order #{order['order']} — {order['drink']}</div>
                  <div style="font-size:12px;color:#aaa;margin-bottom:10px">{desc}</div>
                  <table style="width:100%;font-size:12px;color:#ccc;border-collapse:collapse">
                    <tr><td style="padding:2px 6px 2px 0;color:#888">Confidence</td><td><b style="color:{color}">{order['confidence']}</b></td></tr>
                    <tr><td style="padding:2px 6px 2px 0;color:#888">Temperature</td><td>{temp}</td></tr>
                    <tr><td style="padding:2px 6px 2px 0;color:#888">Shots</td><td>{shots}</td></tr>
                    <tr><td style="padding:2px 6px 2px 0;color:#888">Milk</td><td>{milk}</td></tr>
                    <tr><td style="padding:2px 6px 2px 0;color:#888">Cup size</td><td>{cup_ml} ml</td></tr>
                    <tr><td style="padding:2px 6px 2px 0;color:#888">Time span</td><td>{order['time_range']}</td></tr>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("")

    st.divider()

    # Per-order detail tables
    for order in order_results:
        with st.expander(f"Order #{order['order']} — {order['drink']} detail", expanded=True):
            col_tl, col_ev = st.columns(2)

            with col_tl:
                st.markdown("**Timeline**")
                for entry in order["timeline"]:
                    t = entry["time_sec"]
                    mm, ss = divmod(t, 60)
                    lbl = entry["event"].replace("_", " ").title()
                    st.markdown(f"- `{mm:02d}:{ss:02d}` — {lbl}")

            with col_ev:
                st.markdown("**Events detected**")
                for ev in order["events"]:
                    st.markdown(f"- {ev.replace('_', ' ').title()}")

    # ── Full timeline + download ──────────────────────────────────────────────
    st.divider()
    st.markdown("### Full timeline")
    if final_collapsed:
        for entry in final_collapsed:
            t = entry["time_sec"]
            mm, ss = divmod(t, 60)
            lbl = entry["event"].replace("_", " ").title()
            st.markdown(f"- `{mm:02d}:{ss:02d}` — {lbl}")
    else:
        st.info("No events detected in the entire video.")

    # Save & download
    full_result = {
        "video": uploaded_file.name,
        "provider": selected_provider,
        "total_frames_analyzed": n_frames,
        "orders": [
            {
                "order_id": o["order"],
                "predicted_drink": o["drink"],
                "confidence": o["confidence"],
                "time_range": o["time_range"],
                "events": o["events"],
                "timeline": o["timeline"],
            }
            for o in order_results
        ],
        "full_timeline": final_collapsed,
    }

    stem = Path(uploaded_file.name).stem
    result_path = RESULTS_DIR / f"{stem}_result.json"
    result_path.write_text(json.dumps(full_result, indent=2))

    st.download_button(
        label="⬇ Download full result JSON",
        data=json.dumps(full_result, indent=2),
        file_name=result_path.name,
        mime="application/json",
    )
    st.caption(f"Saved to `{result_path}`")

    # Frame gallery
    st.divider()
    frame_paths = sorted(FRAMES_DIR.glob("frame_*.jpg"))
    if frame_paths:
        st.markdown(f"### Extracted frames ({len(frame_paths)} total)")
        show = frame_paths[:: max(1, len(frame_paths) // 10)][:10]
        gcols = st.columns(len(show))
        for col, fp in zip(gcols, show):
            idx = int(fp.stem.split("_")[1])
            t_sec = frames[idx]["time_sec"] if idx < len(frames) else 0
            mm, ss = divmod(t_sec, 60)
            col.image(str(fp), caption=f"{mm:02d}:{ss:02d}", use_container_width=True)
