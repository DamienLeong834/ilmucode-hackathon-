"""Shared settings for the TuAI Watch desktop edition.

Stored under %APPDATA%, never committed. Threshold defaults match the web
edition (10 min day / 15 min night); multi-camera config lives in a
`cameras` list with automatic migration from the old single `source` block.
"""
from __future__ import annotations

import json
import os

SETTINGS_PATH = os.path.join(
    os.environ.get("APPDATA", os.path.expanduser("~")), "TuAI Watch", "settings.json"
)

DEFAULTS: dict = {
    # --- cameras (multi-camera, web parity) ---------------------------------
    # Each entry becomes its own grid tile with its own engine, AI and alerts.
    # Migration: an old `source` block becomes cameras[0] on load().
    "cameras": [
        {"name": "Camera 1", "kind": "webcam", "rtsp_url": "", "webcam_index": 0},
    ],
    # Tapo control (siren/spotlight): Camera Account credentials + host parsed
    # from the RTSP URL automatically
    "tapo_control": {"username": "", "password": ""},
    # --- monitoring thresholds (web defaults) --------------------------------
    "monitor": {
        "still_seconds": 600.0,      # 10 min day (web default)
        "night_seconds": 900.0,      # 15 min night (web default)
        "rest_hours": [22, 7],
        "motion_threshold": 0.006,
        "center_threshold": 0.020,
        "max_gap_seconds": 5.0,
    },
    # --- consciousness test --------------------------------------------------
    "test": {
        "enabled": True,
        "duration_s": 12.0,          # how long we watch for a reaction
        "use_siren": True,
        "use_spotlight": True,
        "use_local_beep": True,      # PC fallback when the camera API is absent
    },
    # --- notifications --------------------------------------------------------
    "telegram": {
        "bot_token": "",             # from @BotFather
        "chat_ids": [],              # family member chat/group ids
    },
    "notify_cooldown_s": 300.0,      # minimum seconds between family alerts
    "save_dir": "",                  # snapshots/clips; defaults to ./tuai_media
    # AI scene watcher (VLM): TuAI (ilmu-vision-v1.3) first, Gemini fallback.
    "ilmu_key": "",                  # from console.ilmu.ai
    "gemini_key": "",                # from aistudio.google.com (optional)
    "scene_interval_s": 60.0,        # idle VLM cadence; 8s when lying/testing (web parity)
}


def load() -> dict:
    """Deep-merge stored settings over DEFAULTS, with legacy migration:
    a single `source` block (pre-multi-camera) becomes cameras[0];
    rest_zones / distress_* / save_dir keys are dropped (web parity)."""
    cfg = json.loads(json.dumps(DEFAULTS))
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
            if k == "source":
                if isinstance(v, dict):
                    cfg["cameras"] = [{
                        "name": "Camera 1",
                        "kind": v.get("kind", "webcam"),
                        "rtsp_url": v.get("rtsp_url", ""),
                        "webcam_index": v.get("webcam_index", 0),
                    }]
                continue
            if k in ("rest_zones", "distress_hold_s", "distress_confidence", "save_dir"):
                continue
            if k == "monitor" and isinstance(v, dict):
                v = {mk: mv for mk, mv in v.items() if mk != "rest_zones"}
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    except Exception:
        pass
    return cfg


def save(cfg: dict) -> None:
    try:
        os.makedirs(os.path.dirname(SETTINGS_PATH), exist_ok=True)
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except Exception:
        pass
