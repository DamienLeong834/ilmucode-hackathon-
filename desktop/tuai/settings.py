"""Shared settings for the TuAI Watch (grandma guardian).

Stored next to the FaceSense demo settings, under %APPDATA%, never committed.
"""
from __future__ import annotations

import json
import os

SETTINGS_PATH = os.path.join(
    os.environ.get("APPDATA", os.path.expanduser("~")), "TuAI Watch", "settings.json"
)

DEFAULTS: dict = {
    # --- video source -------------------------------------------------------
    # kind: "rtsp" (Tapo/network camera) or "webcam" (device camera index)
    "source": {"kind": "webcam", "rtsp_url": "", "webcam_index": 0},
    # Tapo control (siren/spotlight): Camera Account credentials + host parsed
    # from the RTSP URL automatically
    "tapo_control": {"username": "", "password": ""},
    # --- monitoring thresholds ----------------------------------------------
    # Stillness thresholds are short here (seconds, not minutes) because the
    # TuAI Watch watches one room continuously; the FaceSense demo uses 30 min.
    "monitor": {
        "still_seconds": 60.0,       # still outside a rest zone -> suspicion
        "night_seconds": 30.0,       # after 22:00 the reaction time shortens
        "rest_hours": [22, 7],
        "motion_threshold": 0.006,
        "center_threshold": 0.020,
        "max_gap_seconds": 5.0,
        "rest_zones": [],            # [{name,x,y,w,h}] normalised rectangles
    },
    # Distress (PAIN/ANGRY/UNCOMFORTABLE) must hold this long before suspicion.
    "distress_hold_s": 5.0,
    "distress_confidence": 0.55,
    # --- consciousness test --------------------------------------------------
    "test": {
        "enabled": True,
        "duration_s": 12.0,          # how long we watch for a reaction
        # Fraction of baseline movement that counts as a reaction. Grandma
        # reacting (sitting up, turning, grimacing) clears the alert.
        "reaction_motion": 0.010,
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
    "scene_interval_s": 60.0,        # idle VLM check interval; tightens to 2s on suspicion
}


def load() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            user = json.load(f)
        for k, v in user.items():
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
